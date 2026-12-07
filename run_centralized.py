"""Launch one isolated worker for a Phase 3D-A reference configuration."""

import argparse
from contextlib import closing
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import sysconfig
import tempfile
import time

from src.experiment import PROJECT_ROOT, external_run_path


CONFIGURATIONS = {"restart-matched": (1, 1), "convergence-oriented": (500,)}
REFERENCE_DATASET_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
REFERENCE_IDENTITIES = {
    "dataset_sha256": REFERENCE_DATASET_SHA256,
    "training_membership_sha256": "959ba88c32ff05a93b11705c4607309a28ead7efe4c802efe47f8c16ea6751f2",
    "global_validation_membership_sha256": "b9c6dbc2cb0fe595e8e70cc2425c9362bfebbd83630407da674096358278fd2c",
    "final_test_membership_sha256": "a6402af3d145a8f2f746566208db1d3ca0f850224474ea6d53ac04f5751e9b80",
    "preprocessing_sha256": "85de5a26c3a89b4d0c8ef9f23148d7862001aec120976a559a3d70dc94187ec5",
}
REFERENCE_CLIENT_COUNTS = [90641, 151]
ZERO_PARAMETER_SHA256 = "43e1fb25241290f5407c907a7d8d631f3f9344814baaf0192b7285732c60bf97"
C = 0.5
TOL = 1e-4
SEED = 42
EXPERIMENT_NAME = "Centralized_Logistic_Regression"
MAX_SYNTHETIC_BYTES = 1_000_000
WORKER_TIMEOUT = 600


def convergence_status(configuration, n_iter, max_iter, gradient_inf, messages):
    if not math.isfinite(gradient_inf) or not 0 <= n_iter <= max_iter:
        return "numerical_failure"
    if not messages:
        return "verified_convergence" if gradient_inf <= TOL else "stationarity_unverified"

    # scikit-learn puts the actual SciPy reason on the second warning line.
    reasons = set()
    for message in messages:
        header, _, body = message.partition("\n")
        reason = body.split("\n", 1)[0].strip()
        if (reason == "ABNORMAL:" or reason.startswith("ERROR:")
                or reason == "WARNING: ROUNDING ERRORS PREVENT PROGRESS"):
            return "numerical_failure"
        match = re.fullmatch(r"lbfgs failed to converge after (\d+) iteration\(s\) \(status=(\d+)\):", header)
        if match and (int(match[1]), int(match[2])) == (n_iter, 1):
            reasons.add(reason)
        else:
            reasons.add(None)
    if reasons == {"STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"} and n_iter == max_iter:
        return "limited_iteration_termination" if configuration == "restart-matched" else "iteration_limit"
    if reasons == {"STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT"} and n_iter < max_iter:
        return "evaluation_limit"
    return "stationarity_unverified"


def stage_tracking_evidence(protocol, stage):
    numeric = {
        key: float(value) for key, value in {**stage, **stage["validation"]}.items()
        if isinstance(value, (float, int, bool))
    }
    tags = {
        "protocol_json": json.dumps(protocol, sort_keys=True, allow_nan=False),
        "stage_json": json.dumps(stage, sort_keys=True, allow_nan=False),
    }
    return numeric, tags


def verify_mlflow_stage(db, run_id, protocol, stage):
    numeric, tags = stage_tracking_evidence(protocol, stage)
    rows = db.execute("SELECT key, value, step, is_nan FROM metrics WHERE run_uuid=?", (run_id,)).fetchall()
    stored = dict(db.execute("SELECT key, value FROM tags WHERE run_uuid=?", (run_id,)))
    state = db.execute("SELECT status, lifecycle_stage FROM runs WHERE run_uuid=?", (run_id,)).fetchone()
    expected = {(key, value, stage["stage"], 0) for key, value in numeric.items()}
    if (state != ("FINISHED", "active") or len(rows) != len(expected) or set(rows) != expected
            or any(stored.get(key) != value for key, value in tags.items())):
        raise RuntimeError(f"Required MLflow evidence differs from stage {stage['stage']}")


def source_fingerprints():
    return {
        name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
        for name in ("run_centralized.py", "run_simulation.py", "src/centralized.py", "src/utils.py",
                     "src/preprocessing.py", "src/evaluation.py", "src/experiment.py", "requirements.lock")
    }


def environment_versions():
    packages = ("flwr", "imbalanced-learn", "mlflow", "numpy", "pandas", "scikit-learn", "scipy")
    return {"python": sys.version.split()[0], **{package: version(package) for package in packages}}


def require(condition, description):
    if not condition:
        raise ValueError(f"Invalid completion evidence: {description}")


def unique_json_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def nonnegative_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def binary_counts(values, minimum):
    return (isinstance(values, list) and len(values) == 2
            and all(type(value) is int and value >= minimum for value in values))


def verify_data_evidence(data, snapshot_hash, synthetic_fixture):
    require(all(is_digest(data[key]) for key in REFERENCE_IDENTITIES), "data identities")
    require(data["dataset_sha256"] == snapshot_hash, "snapshot identity")
    validation_ids = data["client_validation_sha256"]
    require(isinstance(validation_ids, list) and len(validation_ids) == 2
            and all(is_digest(value) for value in validation_ids)
            and validation_ids[0] != validation_ids[1], "client validation identities")
    context = {"dataset": snapshot_hash, "preprocessing": data["preprocessing_sha256"],
               "validation": data["global_validation_membership_sha256"], "seed": SEED, "num_clients": 2}
    context_hash = hashlib.sha256(json.dumps(context, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(data["validation_context_sha256"] == context_hash, "validation context identity")

    clients = data["clients"]
    require(isinstance(clients, list) and len(clients) == 2, "expected two training clients")
    for client_id, client in enumerate(clients):
        counts = client["original_counts"]
        require(type(client["client_id"]) is int and client["client_id"] == client_id
                and binary_counts(counts, 6), "client training counts or order")
        balanced = client["post_smote_counts"]
        require(binary_counts(balanced, 6) and balanced == [max(counts)] * 2, "post-SMOTE counts")
        require(all(is_digest(client[key]) for key in ("ordered_training_ids_sha256",
                    "transformed_training_sha256", "post_smote_sha256")), "client training fingerprints")
    for total, per_client in (("original_training_counts", "original_counts"),
                              ("pooled_training_counts", "post_smote_counts")):
        require(binary_counts(data[total], 12)
                and data[total] == [sum(pair) for pair in zip(*(c[per_client] for c in clients))], total)
    require(is_digest(data["pooled_training_sha256"]), "pooled training fingerprint")
    require(binary_counts(data["validation_counts"], 2) and type(data["reserved_final_test_size"]) is int
            and data["reserved_final_test_size"] >= 2, "validation or reserved partition counts")
    if not synthetic_fixture:
        require(all(data[key] == value for key, value in REFERENCE_IDENTITIES.items()), "reference identities")
        require(all(client["original_counts"] == REFERENCE_CLIENT_COUNTS for client in clients)
                and data["validation_counts"] == [45320, 76] and data["reserved_final_test_size"] == 56746,
                "reference partition counts")


def verify_validation_evidence(metrics, counts):
    from src.evaluation import COUNT_KEYS, confusion_metrics

    tp, fp, tn, fn = (metrics[key] for key in COUNT_KEYS)
    expected = confusion_metrics(tp, fp, tn, fn)
    require([tn + fp, tp + fn] == counts, "validation confusion counts versus class support")
    expected.update(global_average_precision_defined=bool(tp + fn),
                    false_alerts_per_true_fraud_defined=bool(tp),
                    false_alerts_per_true_fraud=fp / tp if tp else None)
    require(metrics.keys() == expected.keys() | {"log_loss", "global_average_precision"}, "validation metric fields")
    require(all(type(metrics[key]) is type(value) and metrics[key] == value for key, value in expected.items()),
            "derived validation metrics or support flags")
    ap = metrics["global_average_precision"]
    require((nonnegative_number(ap) and ap <= 1) if tp + fn else ap is None, "Average Precision support or value")
    require(nonnegative_number(metrics["log_loss"]), "validation log loss")


def verify_stage_evidence(stage, configuration, number, cap, expected_start, counts):
    for key, expected in (("stage", number), ("max_iter", cap)):
        require(type(stage[key]) is int and stage[key] == expected, key)
    n_iter = stage["n_iter"]
    require(type(n_iter) is int and 0 <= n_iter <= cap, "actual iteration count")
    require(stage["parameters_finite"] is True and stage["start_parameter_sha256"] == expected_start
            and is_digest(stage["end_parameter_sha256"]), "parameter fingerprints, continuity or finiteness")
    for key in ("training_objective", "gradient_inf_norm", "fit_elapsed_seconds", "validation_elapsed_seconds",
                "worker_cpu_seconds"):
        require(nonnegative_number(stage[key]), key)
    warnings = stage["warnings"]
    require(isinstance(warnings, list) and all(isinstance(warning["category"], str)
            and isinstance(warning["message"], str) for warning in warnings), "warning records")
    messages = [warning["message"] for warning in warnings if warning["category"] == "ConvergenceWarning"]
    status = convergence_status(configuration, n_iter, cap, stage["gradient_inf_norm"], messages)
    require(status != "numerical_failure" and stage["convergence_status"] == status
            and not any(warning["category"] == "RuntimeWarning" for warning in warnings), "optimization status")
    verify_validation_evidence(stage["validation"], counts)


def verify_completion(run_dir, status, snapshot_hash):
    try:
        require(not (run_dir / "failure.json").exists(), "worker reported a failure")
        report = json.loads((run_dir / "stages.json").read_text(encoding="utf-8"),
                            object_pairs_hook=unique_json_object)
        # Reject non-finite JSON values, including overflow during decoding.
        json.dumps(report, allow_nan=False)
        protocol, stages = report["protocol"], report["stages"]
        configuration = status["configuration"]
        caps = CONFIGURATIONS[configuration]
        estimator = {"solver": "lbfgs", "C": C, "l1_ratio": 0.0, "fit_intercept": True, "dual": False,
                     "class_weight": None, "tol": TOL, "warm_start": True, "max_iter": list(caps),
                     "penalty": "deprecated", "intercept_scaling": 1, "random_state": None,
                     "verbose": 0, "n_jobs": None}
        expected = {**status, "schema_version": 1, "estimator": estimator, "partition_seed": SEED,
                    "smote_random_state": SEED, "smote_neighbors": 5, "compute_threads": 1,
                    "training_policy": "two_client_partition_local_smote_pool",
                    "initial_parameter_sha256": ZERO_PARAMETER_SHA256,
                    "source_sha256": source_fingerprints(), "environment": environment_versions()}
        for key, value in expected.items():
            require(json.dumps(protocol[key], sort_keys=True) == json.dumps(value, sort_keys=True), key)
        data = protocol["data"]
        verify_data_evidence(data, snapshot_hash, status["input_kind"] == "synthetic_fixture")
        weight_sum = sum(data["pooled_training_counts"])
        require(type(protocol["sample_weight_sum"]) is int and protocol["sample_weight_sum"] == weight_sum
                and protocol["l2_strength"] == 1 / (C * weight_sum)
                and nonnegative_number(protocol["preparation_elapsed_seconds"]), "objective or preparation metadata")

        require(isinstance(stages, list) and len(stages) == len(caps), "stage count")
        start_digest = ZERO_PARAMETER_SHA256
        for number, (stage, cap) in enumerate(zip(stages, caps), 1):
            verify_stage_evidence(stage, configuration, number, cap, start_digest, data["validation_counts"])
            start_digest = stage["end_parameter_sha256"]

        db_path = run_dir / "tracking.sqlite"
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite integrity check")
            experiment = db.execute("SELECT experiment_id, lifecycle_stage, artifact_location FROM experiments "
                                    "WHERE name=?", (EXPERIMENT_NAME,)).fetchone()
            require(experiment is not None and experiment[1:] == ("active", (run_dir / "artifacts").as_uri()),
                    "MLflow experiment identity or artifact location")
            runs = db.execute("SELECT name, run_uuid FROM runs WHERE experiment_id=?", (experiment[0],)).fetchall()
            required_names = {f"Stage_{stage['stage']}" for stage in stages}
            require(len(runs) == len(stages) and {name for name, _ in runs} == required_names,
                    "missing, extra or duplicate MLflow stage records")
            run_ids = dict(runs)
            for stage in stages:
                verify_mlflow_stage(db, run_ids[f"Stage_{stage['stage']}"], protocol, stage)
    except (KeyError, TypeError, OverflowError, sqlite3.Error) as error:
        raise ValueError(f"Invalid completion evidence: {error}") from error
    return report


def atomic_json(path, result):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def snapshot_input(source, destination, *, synthetic_fixture):
    if not source.is_file():
        raise ValueError("Expected a regular input CSV file")
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as incoming, destination.open("xb") as snapshot:
        for block in iter(lambda: incoming.read(1024 * 1024), b""):
            size += len(block)
            if synthetic_fixture and size > MAX_SYNTHETIC_BYTES:
                raise ValueError("Synthetic fixture exceeds its size limit")
            digest.update(block)
            snapshot.write(block)
        snapshot_hash = digest.hexdigest()
        if not synthetic_fixture and snapshot_hash != REFERENCE_DATASET_SHA256:
            raise ValueError("Reference dataset SHA-256 differs from the approved input")
    return snapshot_hash


def isolated_worker(run_dir, configuration, revision, synthetic_fixture, timeout):
    # Use the shared environment policy. The launcher imports its dependencies
    # after snapshotting and does not parse the CSV or instantiate a model.
    from run_simulation import child_environment

    bootstrap = (
        "import site, sys; site.addsitedir(sys.argv.pop(1)); "
        "sys.path.insert(0, sys.argv.pop(1)); "
        "from src.centralized import run_worker; "
        "run_worker(sys.argv[1], sys.argv[2], synthetic_fixture=sys.argv[3] == 'fixture')"
    )
    command = [
        sys._base_executable, "-I", "-S", "-B", "-u", "-X", "utf8", "-c", bootstrap,
        sysconfig.get_path("purelib"), str(PROJECT_ROOT), configuration, revision,
        "fixture" if synthetic_fixture else "reference",
    ]
    with (run_dir / "worker.log").open("xb") as log:
        subprocess.run(
            command, cwd=run_dir, env=child_environment(run_dir), stdout=log,
            stderr=subprocess.STDOUT, check=True, timeout=timeout,
        )


def launch(dataset, run_dir, configuration, *, timeout=WORKER_TIMEOUT, synthetic_fixture=False):
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Unknown configuration: {configuration}")
    if not 0 < timeout <= WORKER_TIMEOUT or not math.isfinite(timeout):
        raise ValueError("Worker timeout must be positive and at most 600 seconds")
    requested = Path(run_dir)
    if requested.exists() or requested.is_symlink() or requested.is_junction():
        raise FileExistsError(f"Run directory must be fresh: {requested}")
    run_dir = external_run_path(requested)
    if not run_dir.parent.is_dir():
        raise ValueError("Run directory parent must already exist")
    dataset = Path(dataset).resolve(strict=True)
    if synthetic_fixture and dataset.stat().st_size > MAX_SYNTHETIC_BYTES:
        raise ValueError("Synthetic fixture exceeds its size limit")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True,
    ).strip()
    run_dir.mkdir(mode=0o700)
    status_path = run_dir / "status.json"
    status = {"configuration": configuration, "git_revision": revision,
              "input_kind": "synthetic_fixture" if synthetic_fixture else "reference"}
    start = time.monotonic()
    try:
        atomic_json(status_path, {**status, "state": "running"})
        pending = run_dir / ".input.tmp"
        try:
            snapshot_hash = snapshot_input(dataset, pending, synthetic_fixture=synthetic_fixture)
            os.replace(pending, run_dir / "input.csv")
        finally:
            pending.unlink(missing_ok=True)
        for name in ("tmp", "cache", "profile"):
            (run_dir / name).mkdir()
        isolated_worker(run_dir, configuration, revision, synthetic_fixture, timeout)
        report = verify_completion(run_dir, status, snapshot_hash)
        duration = time.monotonic() - start
        atomic_json(status_path, {**status, "state": "complete", "elapsed_seconds": duration,
                                  "completed_stages": len(report["stages"])})
    except BaseException as error:
        try:
            atomic_json(status_path, {**status, "state": "failed", "error_type": type(error).__name__})
        except OSError as status_error:
            error.add_note(f"Failure status could not be persisted: {status_error}")
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--configuration", choices=CONFIGURATIONS, required=True)
    parser.add_argument("--timeout", type=float, default=WORKER_TIMEOUT)
    args = parser.parse_args()
    try:
        report = launch(args.dataset, args.run_dir, args.configuration, timeout=args.timeout)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Centralized run failed: {error}\n")
    print(f"Completed {args.configuration}: {len(report['stages'])} published stages.")


if __name__ == "__main__":
    main()
