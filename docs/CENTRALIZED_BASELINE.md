# Phase 3D-A centralized Logistic Regression protocol

This phase compares two centralized optimization schedules on the objective induced by the two-client federated reference. Reference-data centralized experiments have not been executed. The implementation was exercised on synthetic data. Runtime and resource use for the reference-data 500-iteration configuration are unmeasured.

## Controlled input and training policy

Use the Phase 0 environment and the verified reference dataset. The partition builder reconstructs the two-client seed-42 plan. The worker checks the dataset, global memberships, preprocessing identity, and expected counts before resampling. A mismatch fails the run. The public launcher enforces the reference CSV hash. Tests can call a separate fixture-only launcher path with small synthetic CSVs. The public command offers only the reference path. [Environment](ENVIRONMENT.md) · [Dataset](DATASET.md) · [Partition policy](DATA_PARTITIONING.md)

| Split | Total | Legitimate | Fraud |
| --- | ---: | ---: | ---: |
| Original training | 181,584 | 181,282 | 302 |
| Validation | 45,396 | 45,320 | 76 |
| Reserved final test | 56,746 | 56,651 | 95 |

| Identity | Required SHA-256 |
| --- | --- |
| Dataset | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| Global original training membership | `959ba88c32ff05a93b11705c4607309a28ead7efe4c802efe47f8c16ea6751f2` |
| Global validation membership | `b9c6dbc2cb0fe595e8e70cc2425c9362bfebbd83630407da674096358278fd2c` |
| Reserved final-test membership | `a6402af3d145a8f2f746566208db1d3ca0f850224474ea6d53ac04f5751e9b80` |
| Shared preprocessing | `85de5a26c3a89b4d0c8ef9f23148d7862001aec120976a559a3d70dc94187ec5` |
| Initial zero parameters | `43e1fb25241290f5407c907a7d8d631f3f9344814baaf0192b7285732c60bf97` |

Fit the shared transformer once on the sorted original global training row IDs. Transform each client's original training data in the order emitted by the partition builder. Apply a fresh `SMOTE(random_state=42)` to each transformed client training set, using the same default `sampling_strategy="auto"` and five neighbors as the federated client. Each client starts with 90,792 rows, including 151 frauds, and produces 181,282 balanced rows. Fill a preallocated pooled matrix sequentially in client-ID order. The pool contains 362,564 rows with 181,282 per class. Reuse the exact pool across both limited fits.

Keeping each client's minority neighbors and seed reset reproduces the preparation path used in the two-client reference. Global SMOTE would allow cross-client minority neighbors, changing the synthetic examples. The synthetic parity test captures the actual federated client's estimator inputs and checks the ordered arrays against the centralized pool. Historical Phase 3C resampled-array digests were unavailable, so that evidence supports current code-path parity. Validation uses sorted global validation row IDs and the frozen training transformer. The partition builder and the count checks can read labels for stratification and integrity. The reserved final-test split is kept out of transformed model inputs, scoring, calibration, and model or threshold selection. [Shared preprocessing](PREPROCESSING.md) · [Two-client reference](REFERENCE_EVALUATION.md)

## Effective objective and optimizer schedules

Let $z_i=x_i^\top w+b$ and $\ell_i=\log(1+\exp z_i)-y_i z_i$. With effective weights $s_i$ summing to $S$, the locked L-BFGS implementation minimizes

$$
J(w,b)=\frac{\sum_i s_i\ell_i}{S}+\frac{\|w\|_2^2}{2 C S}.
$$

The intercept is unpenalized. Here all $s_i=1$, so $S$ is the count after SMOTE. A federated client at `C=1` has $S=181{,}282$. The two original client counts and the two balanced counts are equal. The federated original-count weights are each $1/2$, and the pooled mean loss is the same weighted mean of the two local mean losses. Setting pooled `C=0.5` gives the same coefficient $1/(C S)=1/181{,}282$ on 362,564 rows. Using `C=1` in the pool halves the L2 coefficient relative to mean loss. Unequal original and balanced count shares would require explicitly checking row weighting as well as the penalty. [Original-count FedAvg](AGGREGATION.md) · [Local optimizer](LOCAL_TRAINING.md) · [Locked scikit-learn solver source](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/linear_model/_logistic.py)

| Configuration | Optimizer schedule | Validation schedule |
| --- | --- | --- |
| `restart-matched` | Two fresh warm-started L-BFGS invocations with `max_iter=1` each. Stage 2 starts from an exact copy of stage 1 coefficients and intercept. | After both fits |
| `convergence-oriented` | Independently initialize from zero and make a single warm-started call with `max_iter=500`. | Once after the terminal finite fit |

Both configurations explicitly initialize float64 coefficient and intercept arrays to zero and use binary classes `[0, 1]`, effective L2 (`l1_ratio=0.0`), `C=0.5`, `fit_intercept=True`, `dual=False`, `class_weight=None`, unit sample weights, and `tol=1e-4`. The pinned estimator passes `gtol=1e-4`, `maxls=50`, and `ftol=64 * float64_epsilon` to L-BFGS-B. Warm start carries parameters between limited fits and the new optimizer invocation starts with fresh history. An individual pooled line search on the shared objective and the average of separate local optimizer updates can follow different trajectories. Iteration limits do not equate gradient evaluations, function evaluations, CPU work, or elapsed time.

Each valid stage records `n_iter_`, its finite-parameter check, warning categories and messages, the stable logistic objective, and the infinity norm of the analytic regularized gradient, including the intercept component.

| Status | Interpretation |
| --- | --- |
| `verified_convergence` | Parameters and objective are finite, no optimizer convergence warning or numerical failure was observed, and the full gradient infinity norm is at most `1e-4`. |
| `limited_iteration_termination` | L-BFGS reported the iteration cap, and the recorded iteration count equals the restart-matched stage's one-iteration budget. |
| `iteration_limit` | L-BFGS reported the iteration cap, and the recorded iteration count equals the convergence-oriented budget. |
| `evaluation_limit` | L-BFGS reported its function and gradient evaluation limit while the iteration count was below the cap. |
| `stationarity_unverified` | The finite result lacks sufficient stationarity evidence or has an unfamiliar or inconsistent termination reason. |
| `numerical_failure` | Non-finite parameters, logits, objective, or gradient, a numerical runtime failure, or an abnormal solver convergence warning. This stage fails before validation. |

Each finite status can publish validation evidence. The solver reason comes from the SciPy termination line in scikit-learn's warning. Warning absence alone is insufficient to verify convergence. A numerical failure records diagnostics when possible and leaves the run failed, even when a previous stage completed. Every fit has a fixed budget and there are no automatic retries.

## Validation and comparable endpoints

Evaluate class 1 probabilities over the full 45,396-row validation population. The worker checks class order, probability shape, finiteness, bounds, and per-row sums. Fraud is predicted only when `P(fraud) > 0.5`. Equal scores at the threshold predict legitimate. Existing binary metric definitions supply log loss, accuracy, TP, FP, TN, FN, fraud precision, recall, F1, specificity, balanced accuracy, and support flags. Exact global Average Precision uses the full score ranking with the non-interpolated definition. The report records FP/TP with an explicit undefined flag and JSON null for zero true positives. [Metric definitions](EVALUATION_METRICS.md)

There are three scheduled reference-data validation evaluations total. Terminal AP is the primary metric. Log loss and fixed-threshold results are secondary. The limited first stage describes the trajectory. Compare the two limited stages with the corresponding two-client federated rounds, the terminal results across the two centralized configurations, and the five-client reference as context. The constant-score AP reference is `76 / 45,396 ≈ 0.00167416`. The all-legitimate accuracy reference is `45,320 / 45,396 ≈ 99.832584%`. [Federated comparison](MULTI_CLIENT_COMPARISON.md)

Use the predeclared schedules and report every scheduled outcome or failure. The comparisons share one dataset, one seed, and a previously inspected validation set with only 76 fraud cases. They support descriptive comparisons. An optimized training objective gives an empirical baseline with no upper-bound or generalization guarantee. Threshold, calibration, and hyperparameter work are separate. The final-test observations remain unscored.

## Fingerprints and evidence

Membership fingerprints use the existing digest of sorted little-endian int64 row IDs. Ordered array fingerprints use SHA-256 with the prefix `centralized-ordered-arrays-v1` followed by a zero byte. For each array in argument order, hash an eight-byte big-endian header length, then a compact ASCII JSON array `[shape, dtype]`, then the canonical little-endian array bytes in C row-major order. The data digest arguments are ordered features followed by labels. Ordered training ID digests use int64. The report includes each client's ordered row-ID, transformed input, and balanced array digests plus the full pooled digest. Both reference configurations are expected to reproduce the same pooled digest under the locked runtime.

Parameter digests use the existing Flower encoding and digest helper on coefficient then intercept arrays. Record the initial digest and start/end digests for each stage. Finished configuration reports allow comparison across the two independent zero starts and verification of limited stage continuity. The report also captures the Git revision, source and lockfile hashes, dependency versions, fitted feature schema identities, class counts, effective regularization, and timings.

## Isolated execution and future reproduction

Run the selected command from the checkout root **only after separate reference-experiment approval**. Use a fresh external directory on a local drive. The following commands are separate launches.

```powershell
$runA = Join-Path ([IO.Path]::GetTempPath()) 'phase-3d-a-restart-matched'
$runB = Join-Path ([IO.Path]::GetTempPath()) 'phase-3d-a-convergence-oriented'

& .\.venv-phase0\Scripts\python.exe -B -X utf8 .\run_centralized.py `
    --dataset .\data\creditcard.csv --run-dir $runA --configuration restart-matched --timeout 600

& .\.venv-phase0\Scripts\python.exe -B -X utf8 .\run_centralized.py `
    --dataset .\data\creditcard.csv --run-dir $runB --configuration convergence-oriented --timeout 600
```

The coordinating launcher checks the output path with the existing external-run policy and exclusively creates the directory. It streams the verified input snapshot into that directory and invokes one base-interpreter worker under the simulation's isolated environment settings. The worker limits numerical thread pools to one and parses the snapshot for preparation once. The implemented 600-second deadline covers the direct worker. Snapshot preparation, launcher imports, evidence verification and other parent activity are outside that deadline. A nonzero or timed-out worker fails the launch.

For a future authorized reference launch, apply a separate provisional preflight with a fresh, bounded 12-second observation. Require at least 6 GiB available physical RAM, 7 GiB Windows commit headroom, and 2 GiB free disk, with no material competing workload or sustained paging. The external run and evidence directories must both be fresh. These are proposed launch gates. Actual centralized resource requirements remain unmeasured.

The external Windows Job Object watchdog should enforce 660 seconds per run and sample the process tree every 0.5 seconds, including the launcher itself. Track wall and CPU time, working set, private commit, paging, and progress. Stop the experiment tree if available RAM or commit headroom reaches 1 GiB in one sample or stays below 2.5 GiB for 10 seconds. Also stop for paging above 128 pages-in/s for 30 seconds when progress stalls and the job averages under 0.15 CPU-seconds per second. Preserve partial evidence on interruption. The launcher commands do not apply these external controls.

The run directory holds `input.csv`, `worker.log`, `tracking.sqlite`, `stages.json`, and `status.json`, with isolated runtime temporary, profile, cache, and artifact destinations. `failure.json` can contain aggregate numerical diagnostics. The retained input snapshot is the only intended observation-level file. Model serialization and inference export are absent from this protocol.

Each stage writes synchronous MLflow metrics and tags to the run-local SQLite database. The worker reads back the finished run, metrics and tags before publishing the completed stage prefix. JSON publication writes a unique same-directory temporary file, flushes and synchronizes it, closes it, and atomically replaces the report. A later write failure preserves the last valid prefix. SQLite and JSON publication are separate operations.

Before publishing `status.json` with `state="complete"`, the launcher checks the report schema, protocol identities and counts, stage schedule, parameter digest chain, optimizer diagnostics, and validation metric consistency. It also reads the experiment database in read-only mode, runs SQLite's integrity check, and compares the exact numeric metrics, steps and required tags for every finished stage with the JSON evidence. This verifies consistency of persisted evidence without fitting or scoring again. Successful execution can include an optimizer result whose stationarity remains unverified.

If verification or final status publication fails, the launcher propagates the error and attempts to publish `failed`. Storage failures can also prevent that update. After exit, a missing status or a status still marked `running` indicates an incomplete run, even when individual stages already have valid evidence. [Simulation isolation](SIMULATION.md)
