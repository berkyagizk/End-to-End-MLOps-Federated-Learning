import contextlib
from copy import deepcopy
import hashlib
from io import StringIO
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, confusion_matrix, log_loss
from sklearn.utils.optimize import _check_optimize_result
from threadpoolctl import threadpool_limits

import run_centralized as launcher
from src import centralized as central
from src.client import FraudClient
from src.preprocessing import FEATURE_NAMES, FeaturePreprocessor
from src.utils import load_client_data, membership_digest, prepare_partitioned_data


def solver_warning(reason, n_iter, *, status=1, cap=500):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        _check_optimize_result("lbfgs", OptimizeResult(nit=n_iter, status=status, message=reason), max_iter=cap)
    return str(caught[0].message)


class CentralizedTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="centralized-tests-"))).resolve()
        self.fixture = self.root / "fixture.csv"
        rng = np.random.default_rng(373)
        labels = np.repeat([0, 1], [64, 32])
        features = rng.normal(size=(len(labels), len(FEATURE_NAMES)))
        features[:, :3] += labels[:, None] * 0.6
        self.frame = pd.DataFrame(features, columns=FEATURE_NAMES)
        self.frame["Class"] = labels
        self.frame.to_csv(self.fixture, index=False)
        self.enterContext(threadpool_limits(limits=1))

    def prepare(self):
        return central.prepare_data(self.fixture, synthetic_fixture=True)

    def test_memberships_and_transform_boundaries(self):
        _, plan, _, _ = prepare_partitioned_data(self.fixture, 2, with_metadata=True)
        training = np.sort(np.concatenate([part.train for part in plan.clients]))
        validation = np.sort(np.concatenate([part.validation for part in plan.clients]))
        reserved = set(plan.final_test)
        self.assertFalse(set(training) & (set(validation) | reserved))
        self.assertFalse(set(validation) & reserved)
        fit_rows, transformed_rows = [], []
        fit_impl, transform_impl = FeaturePreprocessor.fit, FeaturePreprocessor.transform

        def fit(training_features):
            fit_rows.extend(training_features.index)
            return fit_impl(training_features)

        def transform(obj, features):
            transformed_rows.append(features.index.tolist())
            self.assertFalse(reserved & set(features.index))
            return transform_impl(obj, features)

        with patch.object(FeaturePreprocessor, "fit", side_effect=fit), \
                patch.object(FeaturePreprocessor, "transform", autospec=True, side_effect=transform):
            data = self.prepare()
        self.assertEqual(fit_rows, training.tolist())
        self.assertEqual(transformed_rows, [validation.tolist(), *(part.train.tolist() for part in plan.clients)])
        self.assertEqual(data.metadata["training_membership_sha256"], membership_digest(training))
        self.assertEqual(data.metadata["global_validation_membership_sha256"], membership_digest(validation))
        self.assertEqual(data.metadata["final_test_membership_sha256"], membership_digest(plan.final_test))
        model = central.new_model(data.X_train.shape[1])
        with patch.object(model, "fit", wraps=model.fit) as fit_model:
            central.optimize(model, data, "restart-matched", 1, 1)
            self.assertIs(fit_model.call_args.args[0], data.X_train)
            self.assertIs(fit_model.call_args.args[1], data.y_train)
        with patch.object(model, "predict_proba", wraps=model.predict_proba) as predict:
            central.validate(model, data)
            self.assertIs(predict.call_args.args[0], data.X_validation)

    def test_pool_matches_actual_fraud_client_fit_input_in_order(self):
        data = self.prepare()
        _, plan, _, _ = prepare_partitioned_data(self.fixture, 2, with_metadata=True)
        blocks = []
        for client_id in range(2):
            arrays = load_client_data(self.fixture, 2, client_id)
            client = FraudClient(client_id, *arrays)
            with patch.object(client.model, "fit") as fit, contextlib.redirect_stdout(StringIO()):
                client.fit(client.get_parameters({}), {})
                blocks.append(fit.call_args.args)
            X, y = blocks[-1]
            meta = data.metadata["clients"][client_id]
            self.assertEqual(meta["post_smote_sha256"], central.ordered_digest(X, y))
            self.assertEqual(meta["ordered_training_ids_sha256"], central.ordered_digest(plan.clients[client_id].train))
            self.assertEqual(meta["transformed_training_sha256"], central.ordered_digest(*arrays[:2]))
        np.testing.assert_array_equal(data.X_train, np.concatenate([block[0] for block in blocks]))
        np.testing.assert_array_equal(data.y_train, np.concatenate([block[1] for block in blocks]))
        self.assertEqual(data.metadata["pooled_training_counts"], np.bincount(data.y_train).tolist())

    def test_fresh_smote_instances_and_repeatable_pool(self):
        original = central.SMOTE
        instances = []
        def build(*args, **kwargs):
            self.assertEqual(kwargs, {"random_state": 42})
            instance = original(*args, **kwargs)
            instances.append(instance)
            return instance
        with patch.object(central, "SMOTE", side_effect=build):
            first, second = self.prepare(), self.prepare()
        self.assertEqual(len({id(instance) for instance in instances}), 4)
        self.assertEqual(first.metadata, second.metadata)
        np.testing.assert_array_equal(first.X_train, second.X_train)

    def test_ordered_digest_canonical_endianness_shapes_and_order(self):
        array = np.arange(10, dtype="<i8").reshape(5, 2)
        value = central.ordered_digest(array)
        self.assertEqual(value, central.ordered_digest(array.astype(">i8")))
        self.assertEqual(value, central.ordered_digest(np.asfortranarray(array)))
        for other in (array[::-1], array.ravel(), array.astype(np.float64)):
            self.assertNotEqual(value, central.ordered_digest(other))

    def test_reference_enforcement_precedes_resampling(self):
        with patch.object(central, "SMOTE") as smote:
            with self.assertRaisesRegex(ValueError, r"Reference identity mismatch: dataset"):
                central.prepare_data(self.fixture)
            prepared = self.prepare_metadata_without_smote()
            with patch.dict(central.REFERENCE_IDENTITIES, prepared, clear=True):
                with self.assertRaisesRegex(ValueError, r"Reference partition counts"):
                    central.prepare_data(self.fixture)
            smote.assert_not_called()

    def prepare_metadata_without_smote(self):
        _, plan, _, meta = prepare_partitioned_data(self.fixture, 2, with_metadata=True)
        return {key: meta[key] for key in ("dataset_sha256", "preprocessing_sha256",
                                           "global_validation_membership_sha256")} | {
            "training_membership_sha256": membership_digest(np.concatenate([p.train for p in plan.clients])),
            "final_test_membership_sha256": membership_digest(plan.final_test),
        }

    def test_balanced_logistic_objective_gradient_with_independent_reference(self):
        data = self.prepare()
        X, y = data.X_train, data.y_train
        w, b = np.linspace(-0.55, 0.66, X.shape[1]), 0.26

        def independent(theta):
            p = expit(X @ theta[:-1] + theta[-1])
            return log_loss(y, p, labels=[0, 1]) + np.sum(theta[:-1] ** 2) / (2 * central.C * len(y))

        value, grad = central.objective_gradient(X, y, w, b)
        theta = np.r_[w, b]
        unit = np.eye(len(theta)) * 1e-5
        reference = [(independent(theta + e) - independent(theta - e)) / 2e-5 for e in unit]
        self.assertAlmostEqual(value, independent(theta), places=13)
        np.testing.assert_allclose(grad, reference, rtol=1e-7, atol=1e-9)
        _, other_grad = central.objective_gradient(X, y, w, b, C=1)
        self.assertEqual(grad[-1], other_grad[-1])
        np.testing.assert_allclose(grad[:-1] - other_grad[:-1], w / len(y))
        extreme, extreme_grad = central.objective_gradient(
            np.array([[1.0], [-1.0]]), np.array([1, 0]), np.array([1000.0]), 0.0,
        )
        self.assertTrue(np.isfinite(extreme) and np.isfinite(extreme_grad).all())

    def test_equal_and_unequal_client_objective_weighting(self):
        X = np.array([[1.0], [3.0], [-2.0], [-1.0]])
        y = np.array([0, 1, 0, 1])
        w, b = np.array([0.71]), 0.32
        j0, g0 = central.objective_gradient(X[:2], y[:2], w, b, C=1)
        j1, g1 = central.objective_gradient(X[2:], y[2:], w, b, C=1)
        jp, gp = central.objective_gradient(X, y, w, b)
        self.assertAlmostEqual(jp, (j0 + j1) / 2)
        np.testing.assert_allclose(gp, (g0 + g1) / 2)
        different, _ = central.objective_gradient(X, y, w, b, C=1)
        self.assertNotAlmostEqual(different, jp)
        self.assertNotAlmostEqual(gp[-1], (g0[-1] + 3 * g1[-1]) / 4)

    def test_actual_optimizer_starts_and_one_iteration_scipy_parity(self):
        data = self.prepare()
        X, y = data.X_train, data.y_train
        model = central.new_model(X.shape[1])
        zero = central.model_digest(model)
        self.assertEqual(zero, central.ZERO_PARAMETER_SHA256)
        theta = np.zeros(X.shape[1] + 1)
        starts = []
        pool_digest = central.ordered_digest(X, y)
        self.assertEqual(pool_digest, data.metadata["pooled_training_sha256"])

        def optimizer(fun, x0, *args, **kwargs):
            starts.append(x0.copy())
            self.assertEqual(kwargs["options"]["maxiter"], 1 if len(starts) <= 2 else 500)
            self.assertIs(kwargs["args"][0], X)
            np.testing.assert_array_equal(kwargs["args"][1], y)
            self.assertEqual(central.ordered_digest(X, y), pool_digest)
            return minimize(fun, x0, *args, **kwargs)

        def reference(theta):
            linear = X @ theta[:-1] + theta[-1]
            weights = theta[:-1]
            obj = np.mean(np.logaddexp(0, linear) - y * linear) + (weights @ weights) / len(y)
            error = (expit(linear) - y) / len(y)
            return obj, np.r_[X.T @ error + 2 * weights / len(y), error.sum()]

        with patch("sklearn.linear_model._logistic.optimize.minimize", side_effect=optimizer):
            for stage in (1, 2):
                info = central.optimize(model, data, "restart-matched", stage, 1)
                self.assertEqual(central.ordered_digest(X, y), pool_digest)
                np.testing.assert_allclose(starts[-1], theta, atol=2e-14, rtol=1e-12)
                theta = minimize(reference, theta, method="L-BFGS-B", jac=True,
                                 options={"maxiter": 1, "maxls": 50, "gtol": 1e-4,
                                          "ftol": 64 * np.finfo(float).eps}).x
                np.testing.assert_allclose(np.r_[model.coef_.ravel(), model.intercept_],
                                           theta, atol=2e-14, rtol=1e-12)
                self.assertEqual(info["n_iter"], 1)
                self.assertEqual(info["convergence_status"], "limited_iteration_termination")
                self.assertEqual(info["start_parameter_sha256"], zero if stage == 1 else last)
                last = info["end_parameter_sha256"]
            independent = central.new_model(X.shape[1])
            final = central.optimize(independent, data, "convergence-oriented", 1, 500)
        np.testing.assert_array_equal(starts[-1], np.zeros(X.shape[1] + 1))
        self.assertEqual(final["start_parameter_sha256"], zero)
        self.assertEqual(len(starts), 3)

    def test_convergence_states_require_gradient_and_warning_evidence(self):
        status = central.convergence_status
        config = "convergence-oriented"
        self.assertEqual(status(config, 8, 500, 1e-4, []), "verified_convergence")
        self.assertEqual(status(config, 8, 500, 1.01e-4, []), "stationarity_unverified")
        cap = "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"
        self.assertEqual(status(config, 500, 500, 1e-7, [solver_warning(cap, 500)]), "iteration_limit")
        self.assertEqual(status(config, 6, 500, 1e-7, [solver_warning("ABNORMAL: ", 6, status=2)]),
                         "numerical_failure")
        self.assertEqual(status("restart-matched", 1, 1, 0.1, [solver_warning(cap, 1, cap=1)]),
                         "limited_iteration_termination")

    def test_full_solver_warnings_separate_evaluation_limit_and_unverified_results(self):
        status = central.convergence_status
        cap = "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"
        evaluation = "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT"
        full = solver_warning(evaluation, 37)
        self.assertIn("37 iteration(s) (status=1)", full)
        self.assertIn(evaluation, full)
        self.assertEqual(status("convergence-oriented", 37, 500, 0.1, [full]), "evaluation_limit")
        for n_iter, messages in ((37, [solver_warning(cap, 37)]), (500, [solver_warning(cap, 37)]),
                                 (500, [solver_warning(evaluation, 500)]),
                                 (37, [solver_warning("STOP: UNKNOWN REASON", 37)]), (500, [])):
            with self.subTest(n_iter=n_iter, messages=messages):
                self.assertEqual(status("convergence-oriented", n_iter, 500, 0.1, messages),
                                 "stationarity_unverified")
        self.assertEqual(status("convergence-oriented", 37, 500, np.inf, []), "numerical_failure")

    def test_nonfinite_parameters_and_abnormal_solver_termination(self):
        data = self.prepare()
        for bad_param, reason in ((True, None), (False, "ABNORMAL: "),
                                  (False, "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT")):
            model = central.new_model(data.X_train.shape[1])
            n_iter = 500 if reason and reason.startswith("STOP:") else 1
            model.n_iter_ = np.array([n_iter])
            message = solver_warning(reason, n_iter, status=2 if n_iter == 1 else 1) if reason else None

            def fit(*_):
                if bad_param:
                    model.coef_[0, 0] = np.inf
                if message:
                    warnings.warn(message, ConvergenceWarning)

            with patch.object(model, "fit", side_effect=fit):
                if bad_param or reason.startswith("ABNORMAL:"):
                    with self.assertRaises(central.NumericalFailure) as error:
                        central.optimize(model, data, "convergence-oriented", 1, 500)
                    diagnostic = error.exception.diagnostics
                    self.assertEqual(diagnostic["parameters_finite"], not bad_param)
                    self.assertEqual(diagnostic["convergence_status"], "numerical_failure")
                else:
                    result = central.optimize(model, data, "convergence-oriented", 1, 500)
                    self.assertEqual(result["convergence_status"], "iteration_limit")
                    self.assertTrue(central.validate(model, data)["global_average_precision_defined"])

    def test_validation_ap_confusion_ties_and_undefined_false_alerts(self):
        data = central.TrainingData(None, None, np.empty((4, 1)), np.array([0, 1, 0, 1]), {})
        model = central.new_model(1)
        for values in ([0.5, 0.5, 0.8, 0.9], [0.5] * 4):
            p = np.array(values)
            with patch.object(model, "predict_proba", return_value=np.c_[1 - p, p]):
                result = central.validate(model, data)
            tn, fp, fn, tp = confusion_matrix(data.y_validation, p > 0.5, labels=[0, 1]).ravel()
            for name, count in zip(("true_negatives", "false_positives", "false_negatives", "true_positives"),
                                   (tn, fp, fn, tp)):
                self.assertEqual(result[name], count)
            self.assertEqual(result["global_average_precision"], average_precision_score(data.y_validation, p))
            self.assertEqual(result["log_loss"], log_loss(data.y_validation, p))
            self.assertEqual(result["false_alerts_per_true_fraud_defined"], bool(tp))
            self.assertEqual(result["false_alerts_per_true_fraud"], fp / tp if tp else None)

    def test_average_precision_matches_hand_calculation_with_ties(self):
        labels = np.array([1, 1, 0, 1, 0])
        p = np.array([0.9, 0.6, 0.6, 0.5, 0.1])
        data = central.TrainingData(None, None, np.empty((5, 1)), labels, {})
        model = central.new_model(1)
        with patch.object(model, "predict_proba", return_value=np.c_[1 - p, p]):
            result = central.validate(model, data)
        # The three positive thresholds each gain 1/3 recall at precision 1, 2/3, and 3/4.
        self.assertAlmostEqual(result["global_average_precision"], 29 / 36)
        self.assertEqual((result["true_positives"], result["false_positives"], result["false_negatives"]),
                         (2, 1, 1))

    def test_invalid_probabilities_and_classes(self):
        data = self.prepare()
        model = central.new_model(data.X_train.shape[1])
        n = len(data.y_validation)
        for bad in (np.full((n, 2), .45), np.full((n, 2), np.nan), np.ones(n),
                    np.tile([1.2, -.2], (n, 1))):
            with patch.object(model, "predict_proba", return_value=bad):
                with self.assertRaisesRegex(ValueError, "Invalid validation"):
                    central.validate(model, data)
        model.classes_ = np.array([1, 0])
        with self.assertRaisesRegex(ValueError, "Invalid validation"):
            central.validate(model, data)

    def test_launcher_rejects_invalid_configuration_and_paths(self):
        with self.assertRaisesRegex(ValueError, "Unknown configuration"):
            launcher.launch(self.fixture, self.root / "unused", "third")
        with self.assertRaisesRegex(ValueError, "timeout"):
            launcher.launch(self.fixture, self.root / "unused", "restart-matched", timeout=float("inf"))
        with self.assertRaisesRegex(FileExistsError, "fresh"):
            launcher.launch(self.fixture, self.root, "restart-matched")
        with self.assertRaisesRegex(ValueError, "outside"):
            launcher.launch(self.fixture, launcher.PROJECT_ROOT / "unused-central", "restart-matched")
        with self.assertRaisesRegex(ValueError, "parent"):
            launcher.launch(self.fixture, self.root / "missing" / "run", "restart-matched")

    def test_unapproved_reference_input_rejected_before_worker(self):
        with patch("run_centralized.subprocess.check_output", return_value="checkpoint\n"), \
                patch.object(launcher, "isolated_worker") as worker:
            out = self.root / "reference-guard"
            with self.assertRaisesRegex(ValueError, "Reference dataset SHA-256"):
                launcher.launch(self.fixture, out, "restart-matched")
        worker.assert_not_called()
        self.assertFalse((out / "input.csv").exists())
        self.assertFalse((out / ".input.tmp").exists())
        self.assertEqual(json.loads((out / "status.json").read_text())["state"], "failed")

    def test_worker_error_timeout_and_incomplete_evidence_fail(self):
        for i, outcome in enumerate((subprocess.TimeoutExpired("worker", 1),
                                      subprocess.CalledProcessError(2, "worker"), None)):
            out = self.root / f"failure-{i}"
            with patch.object(launcher, "isolated_worker", side_effect=outcome):
                with self.assertRaises((subprocess.SubprocessError, FileNotFoundError)):
                    launcher.launch(self.fixture, out, "restart-matched", synthetic_fixture=True)
            self.assertEqual(json.loads((out / "status.json").read_text())["state"], "failed")

    def test_zero_exit_with_empty_sqlite_fails_despite_complete_json(self):
        genuine = self.root / "genuine"
        launcher.launch(self.fixture, genuine, "restart-matched", synthetic_fixture=True, timeout=120)

        def incomplete(run_dir, *_):
            (run_dir / "stages.json").write_bytes((genuine / "stages.json").read_bytes())
            with contextlib.closing(sqlite3.connect(run_dir / "tracking.sqlite")) as db:
                db.execute("VACUUM")

        out = self.root / "empty-database"
        with patch.object(launcher, "isolated_worker", side_effect=incomplete):
            with self.assertRaisesRegex(ValueError, "no such table: experiments"):
                launcher.launch(self.fixture, out, "restart-matched", synthetic_fixture=True)
        self.assertEqual(json.loads((out / "status.json").read_text())["state"], "failed")
        self.check_corrupt_completion_evidence(genuine)

    def check_corrupt_completion_evidence(self, out):
        report_path = out / "stages.json"
        db_path = out / "tracking.sqlite"
        report_bytes, db_bytes = report_path.read_bytes(), db_path.read_bytes()
        report = json.loads(report_bytes)
        snapshot_hash = hashlib.sha256(self.fixture.read_bytes()).hexdigest()
        status = {key: report["protocol"][key] for key in ("configuration", "git_revision", "input_kind")}
        self.assertEqual(launcher.verify_completion(out, status, snapshot_hash), report)
        self.assertEqual(db_path.read_bytes(), db_bytes)
        for path, key, value, reason in (
            (("stages", 0, "validation"), "log_loss", None, "validation metric fields"),
            (("stages", 0, "validation"), "recall", -0.1, "derived validation metrics"),
            (("stages", 0), "end_parameter_sha256", None, "end_parameter_sha256"),
            (("stages", 0), "end_parameter_sha256", "not-a-digest", "parameter fingerprints"),
            (("stages", 1), "start_parameter_sha256", central.ZERO_PARAMETER_SHA256, "continuity"),
            (("stages", 0), "convergence_status", "numerical_failure", "optimization status"),
            (("stages", 0), "convergence_status", "unrecognized", "optimization status"),
            (("stages", 0), "n_iter", 99, "actual iteration count"),
            (("stages", 0), "stage", 2, "stage"),
            (("stages",), 1, None, "stage count"),
            (("protocol", "data"), "dataset_sha256", "a" * 64, "snapshot identity"),
            (("protocol", "data"), "pooled_training_counts", [100, 101], "pooled_training_counts"),
            (("protocol",), "initial_parameter_sha256", "a" * 64, "initial_parameter_sha256"),
            (("protocol",), "schema_version", 2, "schema_version"),
        ):
            with self.subTest(key=key, value=value):
                corrupt = deepcopy(report)
                node = corrupt
                for part in path:
                    node = node[part]
                if value is None:
                    del node[key]
                else:
                    node[key] = value
                launcher.atomic_json(report_path, corrupt)
                with self.assertRaisesRegex(ValueError, reason):
                    launcher.verify_completion(out, status, snapshot_hash)
        report_path.write_bytes(report_bytes)
        for query, reason in (
            ("UPDATE runs SET name='Stage_1' WHERE name='Stage_2'", "duplicate MLflow stage records"),
            ("UPDATE runs SET name='Wrong_Stage' WHERE name='Stage_2'", "missing, extra or duplicate"),
            ("UPDATE runs SET status='FAILED' WHERE name='Stage_2'", "MLflow evidence differs from stage 2"),
            ("DELETE FROM metrics WHERE key='accuracy'", "MLflow evidence differs from stage 1"),
            ("UPDATE metrics SET value=-1 WHERE key='accuracy'", "MLflow evidence differs from stage 1"),
            ("UPDATE tags SET value='{}' WHERE key='protocol_json'", "MLflow evidence differs from stage 1"),
        ):
            with self.subTest(query=query):
                with contextlib.closing(sqlite3.connect(db_path)) as db, db:
                    db.execute(query)
                with self.assertRaisesRegex((ValueError, RuntimeError), reason):
                    launcher.verify_completion(out, status, snapshot_hash)
                db_path.write_bytes(db_bytes)

    def test_failed_complete_status_write_preserves_verified_stage_without_success(self):
        out = self.root / "terminal-write-failure"
        original_replace = launcher.os.replace

        def fail_complete(src, dst):
            if dst.name == "status.json" and json.loads(Path(src).read_text())["state"] == "complete":
                raise OSError("final status replacement")
            original_replace(src, dst)

        actual_launch = launcher.launch
        argv = ["run_centralized.py", "--dataset", str(self.fixture), "--run-dir", str(out),
                "--configuration", "convergence-oriented", "--timeout", "120"]
        with patch("sys.argv", argv), patch.object(launcher, "os", wraps=launcher.os) as patched_os, \
                patch.object(launcher, "launch", side_effect=lambda *a, **kw: actual_launch(
                    *a, **kw, synthetic_fixture=True)), contextlib.redirect_stdout(StringIO()) as output, \
                contextlib.redirect_stderr(StringIO()) as errors:
            patched_os.replace.side_effect = fail_complete
            with self.assertRaises(SystemExit) as error:
                launcher.main()
        self.assertEqual(error.exception.code, 1)
        self.assertIn("final status replacement", errors.getvalue())
        self.assertEqual(output.getvalue(), "")
        status = json.loads((out / "status.json").read_text())
        self.assertEqual(status["state"], "failed")
        self.assertFalse(list(out.glob(".status.json.*.tmp")))
        identity = {key: status[key] for key in ("configuration", "git_revision", "input_kind")}
        evidence = launcher.verify_completion(out, identity, hashlib.sha256(self.fixture.read_bytes()).hexdigest())
        self.assertEqual(len(evidence["stages"]), 1)

    def test_storage_failure_can_leave_missing_or_running_status_but_always_raises(self):
        write = launcher.atomic_json
        for write_running in (False, True):
            out = self.root / f"unavailable-{write_running}"
            attempted = []

            def storage_error(path, payload):
                attempted.append(payload["state"])
                if write_running and payload["state"] == "running":
                    write(path, payload)
                else:
                    raise OSError("status storage unavailable")

            with patch.object(launcher, "atomic_json", side_effect=storage_error), \
                    patch.object(launcher, "isolated_worker", side_effect=OSError("worker crashed")) as worker:
                with self.assertRaisesRegex(OSError, "worker crashed|status storage unavailable") as error:
                    launcher.launch(self.fixture, out, "restart-matched", synthetic_fixture=True)
            self.assertEqual(attempted, ["running", "failed"])
            self.assertEqual(worker.call_count, int(write_running))
            self.assertIn("Failure status could not be persisted", error.exception.__notes__[0])
            status = out / "status.json"
            if write_running:
                self.assertEqual(json.loads(status.read_text())["state"], "running")
            else:
                self.assertFalse(status.exists())

    def test_required_mlflow_metrics_are_synchronous_and_failure_propagates(self):
        mock = MagicMock()
        mock.log_metrics.side_effect = RuntimeError("tracking unavailable")
        with patch.object(central, "mlflow", mock), self.assertRaisesRegex(RuntimeError, "tracking"):
            central.log_stage(self.root / "tracking.sqlite", {}, {"stage": 1, "validation": {"accuracy": 1.0}})
        mock.log_metrics.assert_called_once_with({"stage": 1.0, "accuracy": 1.0}, step=1, synchronous=True)

    def test_atomic_json_write_and_replace_failures_preserve_existing_report(self):
        path = self.root / "report.json"
        launcher.atomic_json(path, [1])
        for target in ("json.dump", "os.fsync", "os.replace"):
            with patch("run_centralized." + target, side_effect=OSError("injected failure")):
                with self.assertRaisesRegex(OSError, "injected"):
                    launcher.atomic_json(path, [1, 2])
            self.assertEqual(json.loads(path.read_text()), [1])
            self.assertFalse(list(self.root.glob(".report.json.*.tmp")))

    def test_later_stage_publication_failure_preserves_first_stage(self):
        (self.root / "input.csv").write_bytes(self.fixture.read_bytes())
        report_path = self.root / "stages.json"
        write = launcher.atomic_json
        def fail_second(path, payload):
            if len(payload["stages"]) == 2:
                with patch("run_centralized.os.replace", side_effect=OSError("second publication")):
                    write(path, payload)
            else:
                write(path, payload)
        with contextlib.chdir(self.root), patch.object(central, "mlflow"), \
                patch.object(central, "log_stage"), patch.object(central, "atomic_json", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "second publication"):
                central.run_worker("restart-matched", "revision", synthetic_fixture=True)
        evidence = json.loads(report_path.read_text())
        self.assertEqual([x["stage"] for x in evidence["stages"]], [1])

    def test_numerical_failure_skips_prediction_and_stage_publication(self):
        (self.root / "input.csv").write_bytes(self.fixture.read_bytes())
        failure = central.NumericalFailure({"stage": 1, "convergence_status": "numerical_failure"})
        with contextlib.chdir(self.root), patch.object(central, "mlflow"), \
                patch.object(central, "optimize", side_effect=failure), patch.object(central, "validate") as score:
            with self.assertRaises(central.NumericalFailure):
                central.run_worker("convergence-oriented", "revision", synthetic_fixture=True)
        score.assert_not_called()
        self.assertFalse((self.root / "stages.json").exists())
        self.assertEqual(json.loads((self.root / "failure.json").read_text())["convergence_status"],
                         "numerical_failure")

    def test_two_synthetic_workers_publish_verified_metrics_and_no_model(self):
        reports = []
        for config, caps in launcher.CONFIGURATIONS.items():
            out = self.root / config
            report = launcher.launch(self.fixture, out, config, synthetic_fixture=True, timeout=120)
            reports.append(report)
            status = json.loads((out / "status.json").read_text())
            self.assertEqual((status["state"], status["completed_stages"]), ("complete", len(caps)))
            self.assertEqual([stage["max_iter"] for stage in report["stages"]], list(caps))
            first = report["stages"][0]
            self.assertEqual(first["start_parameter_sha256"], central.ZERO_PARAMETER_SHA256)
            result = report["stages"][-1]
            if len(caps) == 2:
                self.assertEqual(first["end_parameter_sha256"], result["start_parameter_sha256"])
            else:
                self.assertEqual(result["convergence_status"], "verified_convergence")
            with contextlib.closing(sqlite3.connect((out / "tracking.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
                self.assertEqual(db.execute("PRAGMA quick_check").fetchone(), ("ok",))
                rows = db.execute("SELECT value FROM tags WHERE key='stage_json'").fetchall()
                self.assertEqual(sorted((json.loads(row[0]) for row in rows), key=lambda stage: stage["stage"]),
                                 report["stages"])
            actual = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
            self.assertTrue(actual.issubset({"input.csv", "status.json", "stages.json", "tracking.sqlite",
                                             "worker.log", "profile/.flwr/source"}), actual)
            print(f"Synthetic {config}: {status['elapsed_seconds']:.3f}s elapsed, "
                  f"{result['worker_cpu_seconds']:.3f}s worker CPU through validation, "
                  f"iterations {[stage['n_iter'] for stage in report['stages']]}, "
                  f"{result['convergence_status']}")
        self.assertEqual(reports[0]["protocol"]["data"]["pooled_training_sha256"],
                         reports[1]["protocol"]["data"]["pooled_training_sha256"])


if __name__ == "__main__":
    unittest.main()
