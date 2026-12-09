# Phase 3D-A centralized reference results

Configuration A and Configuration B attempt 2 passed end-to-end acceptance. Configuration B attempt 1 reached verified convergence and saved a valid validation stage, then failed final status publication. Both B attempts are retained. All 56,746 reserved final-test observations remain unscored.

## Design and matched objective

The first question was how objective-matched centralized optimization compares with two-client federated optimization at the same restart and iteration cap. The second was what changes when the pooled objective is optimized further from an independent zero start.

| Configuration | Training schedule | Scheduled validation |
| --- | --- | --- |
| A, `restart-matched` | Two fresh warm-started L-BFGS invocations with `max_iter=1` each. Stage 2 copies Stage 1 parameters. | After each fit |
| B, `convergence-oriented` | Independent float64 zero start and one L-BFGS invocation with `max_iter=500`. | Once at the terminal finite solution |

Both use partition seed 42, independent partition-local SMOTE instances seeded 42, client-ID-ordered pooling, preprocessing fitted on original global training data, unit row weights, effective coefficient-only L2, an unpenalized intercept, `C=0.5`, and `tol=1e-4`. Fraud is class 1 and predicted only at `P(fraud) > 0.5`. Ties predict legitimate. [Centralized protocol](CENTRALIZED_BASELINE.md)

Each federated client has 90,792 original rows and receives weight 1/2. Both balanced local sets have 181,282 rows, so the equally weighted local mean losses equal the pooled mean loss over 362,564 rows. The locked L-BFGS objective multiplies the half squared coefficient norm by `1/(C*S)`, where `S` is the sum of row weights. Local `C=1` gives `1/181282`. Pooled `C=0.5` gives `1/(0.5*362564)`, the same coefficient. A pooled gradient and line search can yield different updates from averaging two local steps. Identical caps also permit different numbers of function and gradient evaluations. B supplies an empirical convergence-oriented reference on the shared objective. [Original-count FedAvg](AGGREGATION.md) · [Objective derivation](CENTRALIZED_BASELINE.md#effective-objective-and-optimizer-schedules)

## Environment, data, and fingerprints

The centralized checkpoint was `9fb0c53a9ecfe5d9edfc490a0ed26b586267fb62`. All 97 applicable lock pins matched on 64-bit Windows CPython 3.12.10. Key packages were NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3, scikit-learn 1.8.0, imbalanced-learn 0.14.1, Flower 1.25.0, and MLflow 3.7.0. Each centralized numerical worker used one compute thread. The federated checkpoints were `4be14fa62c268d96118ead3048d22cbd44f4d888` for 2C and `0b206309f1b2a78ef00bd3673786c049842bc7b4` for 5C. [Environment lock](ENVIRONMENT.md) · [Federated checkpoints](MULTI_CLIENT_COMPARISON.md#2-environment-and-source-checkpoint)

| Membership | Total | Legitimate | Fraud |
| --- | ---: | ---: | ---: |
| Original global training | 181,584 | 181,282 | 302 |
| Original training per client | 90,792 | 90,641 | 151 |
| Balanced training per client | 181,282 | 90,641 | 90,641 |
| Pooled balanced training | 362,564 | 181,282 | 181,282 |
| Validation | 45,396 | 45,320 | 76 |
| Reserved final test | 56,746 | 56,651 | 95 |

The final-test row and class counts come from the partition check. The reserved observations were excluded from model inputs, prediction, scoring, calibration, and selection. The reference CSV is 150,828,752 bytes. [Dataset](DATASET.md) · [Partition policy](DATA_PARTITIONING.md)

| Identity | SHA-256 |
| --- | --- |
| Reference CSV | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| Original training membership | `959ba88c32ff05a93b11705c4607309a28ead7efe4c802efe47f8c16ea6751f2` |
| Validation membership | `b9c6dbc2cb0fe595e8e70cc2425c9362bfebbd83630407da674096358278fd2c` |
| Final-test membership | `a6402af3d145a8f2f746566208db1d3ca0f850224474ea6d53ac04f5751e9b80` |
| Train-only preprocessing | `85de5a26c3a89b4d0c8ef9f23148d7862001aec120976a559a3d70dc94187ec5` |
| Pooled training features and labels | `7ac96d2dc4fc28c78ab25680be27f8d3240182c4e36ce399e1ad15c37c226da4` |

| Ordered identity | Client 0 SHA-256 | Client 1 SHA-256 |
| --- | --- | --- |
| Original training row IDs | `322ab1b9f7d8463b21ef27bb60ab9d80e39868700053b92138b99f9167af06e7` | `03d06f94e880513fa8c0a1784ed9a2b55f40f8651575dadbabdd24c39907b5cc` |
| Transformed training inputs | `d27ba26e9bd44424f74bfa7c10541af32f2f79488f4fbf6cea0ce0dcc32b57e0` | `7880f4363e98f1d39370e868ac551bf0d27db4e29172b9650e7c35b3a4e1f9cd` |
| Post-SMOTE features and labels | `f234fc4cba88a03960afefc86fe847b897e6952198c5e0ee75d45d706ff0d615` | `ffff20fbfc569fe3bc49d0fb9b4418fe0bf3d42b12d4ee8eb2d100413ea9aab4` |

The complete centralized data metadata agreed across A and both B attempts. Cross-run parity was verified from retained evidence after execution. The historical Phase 3C resampled arrays lack retained digests, so their byte-for-byte equality with the centralized inputs is unverified. [Fingerprint conventions](CENTRALIZED_BASELINE.md#fingerprints-and-evidence)

## Execution, publication, and reproducibility

| Execution | Numerical result | End-to-end status |
| --- | --- | --- |
| A | Two valid one-iteration stages | Accepted |
| B attempt 1 (B1) | Verified convergence and valid terminal validation | Failed final status publication |
| B attempt 2 (B2) | Verified convergence with exact scientific reproduction of B1 | Accepted |

B1's worker exited 0. The launcher completed independent evidence verification, then `os.replace` returned WinError 5 during final status replacement. The launcher published `failed` and exited 1. No resource stop or timeout fired, and the job emptied. Concurrent live status-file observation is a plausible source of contention. The conflicting handle and original cause remain unverified.

The corrected external watchdog for B2 observed file metadata during execution and opened JSON only after the owned job was empty. SQLite verification also followed execution. A targeted dummy probe completed 12 atomic replacements of an existing status file under active observation and verified the terminal JSON after exit. Job assignment before resume, child-exit collection, nonzero-exit detection, and owned-job deadline cleanup passed the harmless probes.

Phase 3D-A scheduled three validations. B1 evaluated before publication failed, and its technical repeat added one evaluation, bringing the actual total to four. No scientific configuration changed after B1. Both B attempts used the same previously inspected validation population. B2 is the accepted terminal comparator because it passed completion. No result was selected for higher performance.

### Optimizer diagnostics

| Stage | Iterations / cap | Training objective | Full gradient infinity norm | Termination | Optimizer warning |
| --- | --- | --- | --- | --- | --- |
| A1 | 1 / 1 | 0.39900573003416645 | 0.20747736139487613 | `limited_iteration_termination` | `ConvergenceWarning`, status 1, iteration limit |
| A2 | 1 / 1 | 0.2428183970283911 | 0.09584548609232979 | `limited_iteration_termination` | `ConvergenceWarning`, status 1, iteration limit |
| B1 | 46 / 500 | 0.14797934162714724 | 6.707682484533337e-05 | `verified_convergence` | None |
| B2 | 46 / 500 | 0.14797934162714724 | 6.707682484533337e-05 | `verified_convergence` | None |

The norm includes the intercept. All parameters and diagnostics were finite. Both A warnings reported `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`. B had no optimizer warning and its full norm met `1e-4`, satisfying the verified convergence criterion. Its objective was 0.09483905540124386 lower and its gradient norm was 0.09577840926748445663 lower than A2, by subtraction of the reported decimals. The historical federated evidence has no comparable objective or gradient diagnostics.

| Parameter identity | SHA-256 |
| --- | --- |
| Independent A1, B1, and B2 initial zeros | `43e1fb25241290f5407c907a7d8d631f3f9344814baaf0192b7285732c60bf97` |
| A1 end and A2 start | `a5aff2a10be78858b3d1bb63ebe57c0282a771c2f01e1659febfa75346c5890d` |
| A2 end | `97d4bc49fe1391ebc5d8d67a7d42dd0bcdaa080acbad117f1195b3124da9fa78` |
| B1 and B2 end | `0e545ed5c02f7ae44801bec8c7fb9850ac9dea0b9a5e09db863d05f6536ec05d` |

B1 and B2 matched exactly in initial and terminal digests, iteration count, warnings, classification, objective, gradient norm, confusion counts, all validation metrics, and support flags. Absolute and relative tolerances of `1e-12` were also applied. Scientific differences were zero in these repeated executions under the locked setup. Timings differed.

## Validation results

Each stage evaluated all 45,396 validation observations. AP is exact global non-interpolated Average Precision. `FP per TP` is false alerts per true fraud alert. The table retains saved metric precision. [Metric definitions](EVALUATION_METRICS.md)

| Metric | A stage 1 | A stage 2 | B1, failed overall | B2, accepted |
| --- | --- | --- | --- | --- |
| AP | 0.6889629552893978 | 0.7561834888017144 | 0.7635200759116249 | 0.7635200759116249 |
| Log loss | 0.7039988541758525 | 0.3507510237100743 | 0.13177183787403937 | 0.13177183787403937 |
| Accuracy | 0.6738258877434136 | 0.9654374834787206 | 0.9687417393602961 | 0.9687417393602961 |
| Precision | 0.004973452516970227 | 0.04286589099816289 | 0.0484196368527236 | 0.0484196368527236 |
| Recall | 0.9736842105263158 | 0.9210526315789473 | 0.9473684210526315 | 0.9473684210526315 |
| F1 | 0.00989635573386827 | 0.08191925102399064 | 0.09213051823416507 | 0.09213051823416507 |
| Specificity | 0.6733230361871139 | 0.9655119152691968 | 0.9687775816416593 | 0.9687775816416593 |
| Balanced accuracy | 0.8235036233567148 | 0.943282273424072 | 0.9580730013471455 | 0.9580730013471455 |
| FP per TP | 200.06756756756758 | 22.32857142857143 | 19.65277777777778 | 19.65277777777778 |
| TP / FP / TN / FN | 74 / 14805 / 30515 / 2 | 70 / 1563 / 43757 / 6 | 72 / 1415 / 43905 / 4 | 72 / 1415 / 43905 / 4 |

All required precision, recall, F1, specificity, balanced accuracy, AP, and FP/TP support flags were true. Independent arithmetic on the confusion counts reproduced the derived metrics. Retained AP and log loss were checked against persisted metrics without additional inference. Read-only SQLite integrity returned `ok` for all five runs. Every centralized stage matched one finished MLflow record in required numeric metrics, steps, and JSON tags. The required federated round metrics and tags agreed with their reports.

## Comparisons

The terminal comparison uses A stage 2 and accepted B2. The retained 2C and 5C first rounds had AP of 0.6889721591437376 and 0.6895103413800645. Their TP / FP / TN / FN counts were 74 / 14,796 / 30,524 / 2 and 74 / 14,901 / 30,419 / 2. [Two-client results](REFERENCE_EVALUATION.md#validation-results) · [Full federated results](MULTI_CLIENT_COMPARISON.md#6-complete-two-client-and-five-client-validation-results)

| Metric | Federated 2C round 2 | Federated 5C round 2 | Central A stage 2 | Central B2 |
| --- | --- | --- | --- | --- |
| AP | 0.7562923128758857 | 0.7560153410890018 | 0.7561834888017144 | 0.7635200759116249 |
| Log loss | 0.35234734416007996 | 0.35899581709026984 | 0.3507510237100743 | 0.13177183787403937 |
| Accuracy | 0.9652832848709137 | 0.9618248303815314 | 0.9654374834787206 | 0.9687417393602961 |
| Precision | 0.042682926829268296 | 0.038953811908736785 | 0.04286589099816289 | 0.0484196368527236 |
| Recall | 0.9210526315789473 | 0.9210526315789473 | 0.9210526315789473 | 0.9473684210526315 |
| F1 | 0.08158508158508158 | 0.07474639615589963 | 0.08191925102399064 | 0.09213051823416507 |
| Specificity | 0.9653574580759047 | 0.9618932038834952 | 0.9655119152691968 | 0.9687775816416593 |
| Balanced accuracy | 0.9432050448274261 | 0.9414729177312213 | 0.943282273424072 | 0.9580730013471455 |
| FP per TP | 22.428571428571427 | 24.67142857142857 | 22.32857142857143 | 19.65277777777778 |
| TP / FP / TN / FN | 70 / 1570 / 43750 / 6 | 70 / 1727 / 43593 / 6 | 70 / 1563 / 43757 / 6 | 72 / 1415 / 43905 / 4 |

Each contrast subtracts the second endpoint from the first. `F2.1` and `F2.2` denote the two-client rounds and `F5.2` denotes five-client round 2. The sign shows direction and the digits show the absolute difference in the stated unit. Rate differences are in percentage points (pp). Differences use the saved decimal values.

| Metric | A1 − F2.1 | A2 − F2.2 | A2 − A1 | B2 − A2 | B2 − F2.2 | B2 − F5.2 | B2 − B1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AP (pp) | −0.00092038543398 | −0.01088240741713 | +6.72205335123166 | +0.73365871099105 | +0.72277630357392 | +0.75047348226231 | 0 |
| Log loss | −0.0000600313984883 | −0.00159632045000566 | −0.3532478304657782 | −0.21897918583603493 | −0.22057550628604059 | −0.22722397921623047 | 0 |
| Accuracy (pp) | −0.01982553528945 | +0.01541986078069 | +29.1611595735307 | +0.33042558815755 | +0.34584544893824 | +0.69169089787647 | 0 |
| Precision (pp) | −0.0003010159559699 | +0.0182964168894594 | +3.7892438481192663 | +0.555374585456071 | +0.5736710023455304 | +0.9465824943986815 | 0 |
| Recall (pp) | 0 | 0 | −5.26315789473685 | +2.63157894736842 | +2.63157894736842 | +2.63157894736842 | 0 |
| F1 (pp) | −0.0005959266800806 | +0.033416943890906 | +7.202289529012237 | +1.021126721017443 | +1.054543664908349 | +1.738412207826544 | 0 |
| Specificity (pp) | −0.01985878199471 | +0.01544571932921 | +29.21888790820829 | +0.32656663724625 | +0.34201235657546 | +0.68843777581641 | 0 |
| Balanced accuracy (pp) | −0.00992939099735 | +0.00772285966459 | +11.97786500673572 | +1.47907279230735 | +1.48679565197194 | +1.66000836159242 | 0 |
| FP per TP | +0.12162162162164 | −0.099999999999997 | −177.73899613899615 | −2.67579365079365 | −2.775793650793647 | −5.01865079365079 | 0 |
| TP / FP / TN / FN | 0 / +9 / −9 / 0 | 0 / −7 / +7 / 0 | −4 / −13242 / +13242 / +4 | +2 / −148 / +148 / −2 | +2 / −155 / +155 / −2 | +2 / −312 / +312 / −2 | 0 / 0 / 0 / 0 |

The all-legitimate accuracy reference is `45320 / 45396 = 0.9983258436866684`. Constant-score AP is `76 / 45396 = 0.001674156313331571`. From A1 to A2, AP rose while false positives fell by 13,242 and true positives fell by four. B2 gains two true positives and removes 148 false positives relative to A2. Aggregate counts cannot identify which individual transactions were detected. B's lower training objective coincided with higher AP and lower log loss here. Convergence alone gives no guarantee of improved validation results. B2 still produced 1,415 false alerts, roughly 19.65 per true fraud alert.

## Runtime and resource observations

| Run | Wall (s) | Job CPU (s) | Working-set peak (GiB) | Private-commit peak (GiB) | Runtime RAM / commit minima (GiB) | Runtime paging peak (pages in/s) | Samples |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 117.125 | 38.171875 | 0.585 | 0.583 | 5.007 / 7.356 | 70238.36 | 235 |
| B1 | 44.859 | 29.296875 | 0.614 | 0.657 | 5.829 / 7.048 | 8736.19 | 90 |
| B2 | 39.469 | 36.234375 | 0.577 | 0.576 | 5.685 / 8.340 | 8268.22 | 79 |
| Federated 2C | 31.907 | 36.890625 | 1.198 | 1.890 | 5.885 / 6.364 | 631.39 | 63 |
| Federated 5C | 54.484 | 82.6875 | 2.412 | 3.156 | 5.897 / 6.485 | 7683.80 | 109 |

| Run | Observation (s) | Available RAM (GiB) | Commit headroom (GiB) | Free disk (GiB) | Paging peak (pages in/s) |
| --- | --- | --- | --- | --- | --- |
| A | 12.500 | 7.355 | 10.280 | 166.912 | 78835.98 |
| B1 | 12.500 | 6.002 | 7.169 | 166.599 | 2353.90 |
| B2 | 12.500 | 6.056 | 8.956 | 166.213 | 2568.89 |
| Federated 2C | 12.187 | 6.883 | 8.190 | 122.414 | 47.31 |
| Federated 5C | 12.320 | 7.993 | 9.602 | 126.657 | 3.00 |

The launch table gives minima over retained samples for A, B1, B2, and 5C. The 2C RAM, commit, and disk values are from the retained launch snapshot. B1 passed its RAM gate by about 2.4 MiB and B2 by 57.13 MiB. Paging during the launch windows was transient. No resource stop fired and every job emptied. A and B2 each recorded six exits of 0. B1 recorded four exits of 0, including the numerical worker, and two exits of 1 from the launcher and its interpreter. The 2C and 5C records reported six and nine exits of 0, respectively.

| Run | Snapshot observed (s) | Worker or server milestone (s) | Stage or round evidence observed (s) | Terminal observation (s) |
| --- | ---: | --- | --- | --- |
| A | 1.032 | Worker start 35.532 | Both stages at 114.000 | Complete status observed 117.016 |
| B1 | 1.031 | Worker start 10.359 | Stage at 42.015 | Failed status observed 44.859 |
| B2 | 0.531 | Worker start 7.469 | Stage-file metadata at 37.000 | Complete JSON verified after empty job at 39.469 |
| Federated 2C | 6.625 | Server ready and clients launched 19.938 | Rounds at 29.750 and 30.813 | Flower loop finished 30.813 |
| Federated 5C | 6.515 | Server ready and clients launched 36.515 | Rounds at 53.515 and 54.015 | Flower loop finished 54.015 |

| Stage | Preparation (s) | Fit (s) | Validation (s) | Worker CPU through validation (s) |
| --- | --- | --- | --- | --- |
| A1 | 4.108128 | 0.072672 | 0.032384 | 7.90625 |
| A2 | Shared with A1 | 0.067952 | 0.031054 | 8.53125 |
| B1 | 3.900599 | 1.568643 | 0.033456 | 8.796875 |
| B2 | 3.696543 | 1.485177 | 0.029035 | 8.15625 |

The milestone times include sampled observations and recorded process events. A's two stages were first seen in the same sample. B2's verified JSON time follows job exit. These observations do not isolate a reporting duration or the exact replacement time. The timing table uses direct centralized worker measurements, with CPU cumulative through validation. Resource peaks are process-tree samples that include the parent. Shared pages can be counted more than once in combined working set, and brief allocations can fall between samples. Pages in/s includes file-backed reads as well as pagefile reads. Host conditions and monitoring implementations differed. The runtime comparison is descriptive and the cause of A's longer elapsed time is unverified. [Retained federated resource measurements](MULTI_CLIENT_COMPARISON.md#9-resource-consumption-and-execution-timelines)

## Reproduction and retained evidence

Use the locked Phase 0 environment from the checkout root at the approved centralized checkpoint. Each destination must be fresh, on a local drive, and outside the checkout, with an existing parent. Choose a different external parent if the system temporary directory is inside the checkout. The commands are launcher payload examples for separate supervised runs.

```powershell
$parent = [IO.Path]::GetTempPath()
$runA = Join-Path $parent 'phase-3d-a-restart-matched-s42-example'
$runB = Join-Path $parent 'phase-3d-a-convergence-oriented-s42-example'

& .\.venv-phase0\Scripts\python.exe -B -X utf8 .\run_centralized.py --dataset .\data\creditcard.csv --run-dir $runA --configuration restart-matched --timeout 600
& .\.venv-phase0\Scripts\python.exe -B -X utf8 .\run_centralized.py --dataset .\data\creditcard.csv --run-dir $runB --configuration convergence-oriented --timeout 600
```

The launcher owns its run directory and enforces a 600-second direct-worker timeout. The supervisor owns a separate fresh external evidence directory. The Windows Job Object watchdog assigns the suspended launcher before resume, enforces 660 seconds for the tree, and samples about every 0.5 seconds. Require at least 12 seconds of fresh observation with 6 GiB available RAM, 7 GiB commit headroom, and 2 GiB free disk throughout, with no material competing workload or sustained paging. Stop only the owned job for RAM or commit headroom below 2.5 GiB for 10 continuous seconds, either at or below 1 GiB in any sample, or paging above 128 pages in/s for 30 seconds combined with stalled progress and job CPU below 0.15 CPU-seconds per second. Also stop on watchdog expiration or monitoring failure that prevents enforcement. Preserve partial evidence and require separate approval for any repeat. [Protocol and isolation](CENTRALIZED_BASELINE.md#isolated-execution-and-future-reproduction)

| Run name in protected local archive | Evidence identifiers |
| --- | --- |
| `phase-3d-a-reference-restart-matched-s42` | `stages.json`, `status.json`, `tracking.sqlite`, sibling `-evidence` directory |
| `phase-3d-a-reference-convergence-oriented-s42` | `stages.json`, failed `status.json`, `tracking.sqlite`, sibling `-evidence/launcher.log` |
| `phase-3d-a-reference-convergence-oriented-s42-attempt02` | `stages.json`, complete `status.json`, `tracking.sqlite`, sibling `-evidence/verification.json` |
| `phase-3c-c-reference-2c2r-s42` and `phase-3c-d-reference-5c2r-s42` | `rounds.json`, `tracking.sqlite`, sibling `-evidence/execution.json` files |

The centralized evidence directories retain execution records, resource samples, and inventories. B2's corrected `watchdog.py` has SHA-256 `d5b4161fae9efec84be89b9dc977210ee593a2dcff118ec3404378b2a606d136`. The `supervisor-correction.diff` hash is `7b8baeb3be9e5dbbe7cc6d1dcac6d51ca9a76670bec74c79fa38ae0ac3fdea03`. The historical watchdog, databases, logs, raw datasets, and observation-level records remain local and are excluded from this repository report. The isolated input snapshot was the sole observation-level output of each centralized run.

## Limits

The evidence comes from one dataset, partition seed, machine, and reused validation set with 76 frauds. Results support descriptive comparisons under this simulation. They do not establish statistical equivalence, general superiority, institutional privacy, network performance, calibrated probabilities, or production readiness. Threshold optimization and calibration were outside this phase. Final-test evaluation remains prohibited until a later model and threshold freeze. Ten-client execution remains deferred. [Validation limitations](REFERENCE_EVALUATION.md#interpretation) · [Ten-client decision](MULTI_CLIENT_COMPARISON.md#11-ten-client-resource-assessment-and-no-go-decision)
