"""Prepare, fit, and report the two centralized comparison protocols."""

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import warnings

from flwr.common import ndarrays_to_parameters
from imblearn.over_sampling import SMOTE
import mlflow
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from run_centralized import (
    C, CONFIGURATIONS, EXPERIMENT_NAME, MAX_SYNTHETIC_BYTES, REFERENCE_CLIENT_COUNTS,
    REFERENCE_IDENTITIES, SEED, TOL, ZERO_PARAMETER_SHA256, atomic_json,
    convergence_status, environment_versions, source_fingerprints, stage_tracking_evidence,
    verify_mlflow_stage,
)
from .evaluation import evaluate_binary
from .experiment import child_run_path, parameter_digest
from .preprocessing import FEATURE_NAMES
from .utils import membership_digest, prepare_partitioned_data


@dataclass(frozen=True)
class TrainingData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    metadata: dict


def ordered_digest(*arrays):
    digest = hashlib.sha256(b"centralized-ordered-arrays-v1\0")
    for value in arrays:
        array = np.asarray(value)
        canonical = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        header = json.dumps(
            [list(canonical.shape), canonical.dtype.str], separators=(",", ":"),
        ).encode("ascii")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(memoryview(canonical).cast("B"))
    return digest.hexdigest()


def class_counts(labels):
    return np.bincount(labels, minlength=2).tolist()


def prepare_data(snapshot, *, synthetic_fixture=False):
    if synthetic_fixture and snapshot.stat().st_size > MAX_SYNTHETIC_BYTES:
        raise ValueError("Synthetic fixture exceeds its size limit")
    frame, plan, preprocessor, identities = prepare_partitioned_data(
        snapshot, 2, seed=SEED, with_metadata=True,
    )
    if tuple(frame.columns) != (*FEATURE_NAMES, "Class"):
        raise ValueError("Dataset must have the ordered reference schema")
    labels = frame["Class"].to_numpy(dtype=np.int64)
    training = np.sort(np.concatenate([part.train for part in plan.clients]))
    validation = np.sort(np.concatenate([part.validation for part in plan.clients]))
    assigned = np.concatenate((training, validation, plan.final_test, plan.excluded_duplicates))
    if not np.array_equal(np.sort(assigned), np.arange(len(frame))):
        raise ValueError("Partition membership is incomplete or overlapping")
    identities.update(training_membership_sha256=membership_digest(training),
                      final_test_membership_sha256=membership_digest(plan.final_test))
    training_counts = class_counts(labels[training])
    validation_counts = class_counts(labels[validation])
    client_counts = [class_counts(labels[part.train]) for part in plan.clients]
    if not synthetic_fixture:
        for key, expected in REFERENCE_IDENTITIES.items():
            if identities[key] != expected:
                raise ValueError(f"Reference identity mismatch: {key}")
        if (len(frame) != 284807 or len(plan.excluded_duplicates) != 1081
                or training_counts != [181282, 302] or validation_counts != [45320, 76]
                or class_counts(labels[plan.final_test]) != [56651, 95]
                or client_counts != [REFERENCE_CLIENT_COUNTS] * 2
                or [class_counts(labels[part.validation]) for part in plan.clients] != [[22660, 38]] * 2):
            raise ValueError("Reference partition counts differ from the approved protocol")
    features = frame.drop(columns="Class")
    X_validation = preprocessor.transform(features.iloc[validation])
    total = 2 * sum(max(counts) for counts in client_counts)
    X_pool = np.empty((total, len(FEATURE_NAMES)), dtype=np.float64)
    y_pool = np.empty(total, dtype=np.int64)
    client_metadata = []
    offset = 0
    for client_id, (part, counts) in enumerate(zip(plan.clients, client_counts, strict=True)):
        X_train = preprocessor.transform(features.iloc[part.train])
        y_train = labels[part.train]
        transformed_sha256 = ordered_digest(X_train, y_train)
        balanced_X, balanced_y = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
        expected = [max(counts)] * 2
        if class_counts(balanced_y) != expected:
            raise ValueError(f"Unexpected balanced counts for client {client_id}")
        end = offset + sum(expected)
        X_pool[offset:end] = balanced_X
        y_pool[offset:end] = balanced_y
        client_metadata.append({
            "client_id": client_id,
            "original_counts": counts, "post_smote_counts": expected,
            "ordered_training_ids_sha256": ordered_digest(part.train.astype("<i8", copy=False)),
            "transformed_training_sha256": transformed_sha256,
            "post_smote_sha256": ordered_digest(balanced_X, balanced_y),
        })
        offset = end
        del X_train, y_train, balanced_X, balanced_y
    return TrainingData(X_pool, y_pool, X_validation, labels[validation], {
        **identities, "original_training_counts": training_counts, "validation_counts": validation_counts,
        "reserved_final_test_size": len(plan.final_test), "clients": client_metadata,
        "pooled_training_counts": class_counts(y_pool), "pooled_training_sha256": ordered_digest(X_pool, y_pool),
    })


def new_model(n_features):
    model = LogisticRegression(
        solver="lbfgs", C=C, l1_ratio=0.0, fit_intercept=True, dual=False,
        class_weight=None, tol=TOL, warm_start=True,
    )
    model.classes_ = np.array([0, 1])
    model.n_features_in_ = n_features
    model.coef_ = np.zeros((1, n_features), dtype=np.float64)
    model.intercept_ = np.zeros(1, dtype=np.float64)
    return model


def model_digest(model):
    return parameter_digest(ndarrays_to_parameters([model.coef_, model.intercept_]))


def objective_gradient(X, y, coef, intercept, *, C=C):
    """Mean logistic objective and full gradient for unit sample weights."""
    if not (np.isfinite(coef).all() and np.isfinite(intercept)):
        raise FloatingPointError("Non-finite fitted parameters")
    loss = 0.0
    gradient = np.zeros(X.shape[1] + 1, dtype=np.float64)
    strength = 1 / (C * len(y))
    with np.errstate(over="raise", invalid="raise"):
        for start in range(0, len(y), 8192):
            rows = slice(start, start + 8192)
            positives = y[rows] == 1
            logits = X[rows] @ coef + intercept
            if not np.isfinite(logits).all():
                raise FloatingPointError("Non-finite training logits")
            loss += np.logaddexp(0, np.where(positives, -logits, logits)).sum() / len(y)
            residual = np.where(positives, -expit(-logits), expit(logits)) / len(y)
            gradient[:-1] += X[rows].T @ residual
            gradient[-1] += residual.sum()
        loss += strength * np.dot(coef, coef) / 2
        gradient[:-1] += strength * coef
    if not np.isfinite(loss) or not np.isfinite(gradient).all():
        raise FloatingPointError("Non-finite training objective or gradient")
    return float(loss), gradient


class NumericalFailure(RuntimeError):
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(f"Invalid optimizer result at stage {diagnostics['stage']}")


def optimize(model, data, configuration, stage, max_iter):
    model.coef_, model.intercept_ = model.coef_.copy(), model.intercept_.copy()
    started_from = model_digest(model)
    model.set_params(max_iter=max_iter)
    start = time.perf_counter()
    failure = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model.fit(data.X_train, data.y_train)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
            failure = error
    finite = bool(np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all())
    messages = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    diagnostic = {
        "stage": stage, "max_iter": max_iter, "start_parameter_sha256": started_from,
        "fit_elapsed_seconds": time.perf_counter() - start, "parameters_finite": finite,
        "n_iter": int(model.n_iter_[0]) if failure is None else None,
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
    }
    try:
        if failure is not None:
            raise failure
        if any(issubclass(w.category, RuntimeWarning) for w in caught):
            raise FloatingPointError("Numerical runtime warning during optimization")
        objective, gradient = objective_gradient(
            data.X_train, data.y_train, model.coef_[0], model.intercept_[0],
        )
        grad_inf = float(np.max(np.abs(gradient)))
        state = convergence_status(configuration, diagnostic["n_iter"], max_iter, grad_inf, messages)
        diagnostic.update(training_objective=objective, gradient_inf_norm=grad_inf)
        if state == "numerical_failure":
            raise FloatingPointError("L-BFGS did not return a usable termination")
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
        diagnostic.update(convergence_status="numerical_failure", failure_reason=str(error))
        raise NumericalFailure(diagnostic) from error
    diagnostic.update(convergence_status=state, end_parameter_sha256=model_digest(model))
    return diagnostic


def validate(model, data):
    probabilities = np.asarray(model.predict_proba(data.X_validation))
    if (not np.array_equal(model.classes_, [0, 1])
            or probabilities.shape != (len(data.y_validation), 2)
            or probabilities.dtype.kind not in "iuf"
            or not np.isfinite(probabilities).all()
            or not ((0 <= probabilities) & (probabilities <= 1)).all()
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Invalid validation probabilities or binary class order")
    loss, metrics = evaluate_binary(data.y_validation, probabilities[:, 1])
    tp, fp = metrics["true_positives"], metrics["false_positives"]
    metrics.update(log_loss=loss, global_average_precision=metrics.pop("average_precision", None),
                   global_average_precision_defined=metrics.pop("average_precision_defined"),
                   false_alerts_per_true_fraud=fp / tp if tp else None,
                   false_alerts_per_true_fraud_defined=bool(tp))
    return metrics


def log_stage(db_path, protocol, stage):
    numeric, tags = stage_tracking_evidence(protocol, stage)
    with mlflow.start_run(run_name=f"Stage_{stage['stage']}") as run:
        run_id = run.info.run_id
        mlflow.log_metrics(numeric, step=stage["stage"], synchronous=True)
        for key, value in tags.items():
            mlflow.set_tag(key, value, synchronous=True)
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        verify_mlflow_stage(db, run_id, protocol, stage)


def run_worker(configuration, revision, *, synthetic_fixture=False):
    caps = CONFIGURATIONS.get(configuration)
    if caps is None:
        raise ValueError(f"Unknown configuration: {configuration}")
    run_dir = child_run_path(Path.cwd())
    if any(p.exists() or p.is_symlink() for p in (
        run_dir / "tracking.sqlite", run_dir / "stages.json", run_dir / "artifacts", run_dir / "failure.json",
    )):
        raise FileExistsError("Worker requires fresh evidence destinations")
    db_path = run_dir / "tracking.sqlite"
    with threadpool_limits(limits=1):
        start, cpu_start = time.perf_counter(), time.process_time()
        data = prepare_data(run_dir / "input.csv", synthetic_fixture=synthetic_fixture)
        model = new_model(data.X_train.shape[1])
        initial = model_digest(model)
        if not synthetic_fixture and initial != ZERO_PARAMETER_SHA256:
            raise ValueError("Reference zero-initialization digest mismatch")
        protocol = {
            "schema_version": 1, "configuration": configuration, "git_revision": revision,
            "input_kind": "synthetic_fixture" if synthetic_fixture else "reference",
            "partition_seed": SEED, "smote_random_state": SEED, "smote_neighbors": 5,
            "training_policy": "two_client_partition_local_smote_pool",
            "estimator": {**model.get_params(), "max_iter": list(caps)},
            "sample_weight_sum": len(data.y_train), "l2_strength": 1 / (C * len(data.y_train)),
            "initial_parameter_sha256": initial, "compute_threads": 1,
            "source_sha256": source_fingerprints(), "environment": environment_versions(),
            "data": data.metadata, "preparation_elapsed_seconds": time.perf_counter() - start,
        }
        mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
        e = mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(run_dir / "artifacts").as_uri())
        mlflow.set_experiment(experiment_id=e)
        stages = []
        for stage, cap in enumerate(caps, start=1):
            try:
                result = optimize(model, data, configuration, stage, cap)
            except NumericalFailure as error:
                atomic_json(run_dir / "failure.json", error.diagnostics)
                raise
            expected_start = stages[-1]["end_parameter_sha256"] if stages else initial
            if result["start_parameter_sha256"] != expected_start:
                raise RuntimeError("Optimizer stage did not start from the required parameters")
            eval_start = time.perf_counter()
            result["validation"] = validate(model, data)
            result["validation_elapsed_seconds"] = time.perf_counter() - eval_start
            result["worker_cpu_seconds"] = time.process_time() - cpu_start
            log_stage(db_path, protocol, result)
            stages.append(result)
            atomic_json(run_dir / "stages.json", {"protocol": protocol, "stages": stages})
            print(f"Published {configuration} stage {stage} of {len(caps)}", flush=True)
