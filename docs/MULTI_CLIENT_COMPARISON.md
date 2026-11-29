# Phase 3C-D multi-client comparison

## 1. Objective and controlled experimental design

The two-client Phase 3C-C reference and five-client Phase 3C-D run compare federated training at a fixed two-round budget. Both used partition seed 42, the same reference CSV, the same zero initialization, warm-started L-BFGS with one local iteration per round, training-only SMOTE, and FedAvg weighted by original training counts. Shared preprocessing used the global training split. Fraud predictions used `P(fraud) > 0.5`, so a score of exactly 0.5 was classified as legitimate. Each round evaluated exact global Average Precision (AP) centrally over the full validation split and published its completed JSON record atomically. Client count was the only deliberately changed experimental setting. [Two-client reference](REFERENCE_EVALUATION.md) · [Evaluation definitions](EVALUATION_METRICS.md)

## 2. Environment and source checkpoint

Both runs used the locked Phase 0 environment on the same Windows laptop. The environment uses 64-bit CPython 3.12.10, Flower 1.25.0, MLflow 3.7.0, scikit-learn 1.8.0, imbalanced-learn 0.14.1, pandas 2.3.3, NumPy 2.3.5, and SciPy 1.16.3. The two-client source checkpoint was `4be14fa62c268d96118ead3048d22cbd44f4d888`. The five-client run used `0b206309f1b2a78ef00bd3673786c049842bc7b4` on `codex/phase-3c-b-global-ap`. Only the two-client reference report changed between those commits. [Locked environment](ENVIRONMENT.md)

## 3. Dataset and partition invariants

The 150,828,752-byte reference CSV contains 284,807 rows. The partition policy excluded 1,081 duplicates, leaving 283,726 eligible observations. Source-row membership was checked directly across the 2-, 5-, and 10-client plans. Global training, validation, and reserved final-test membership stayed identical. Client assignments and validation contexts vary with client count. [Dataset](DATASET.md) · [Partitioning](DATA_PARTITIONING.md) · [Train-only preprocessing](PREPROCESSING.md)

| Split | Observations | Fraud observations |
| --- | ---: | ---: |
| Global training | 181,584 | 302 |
| Global validation | 45,396 | 76 |
| Reserved final test | 56,746 | 95 |

The fraud counts describe partition composition. No model predictions, threshold selection, or performance scoring have been performed on the reserved final-test observations.

| Identity | SHA-256 |
| --- | --- |
| Dataset | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| Global training membership | `959ba88c32ff05a93b11705c4607309a28ead7efe4c802efe47f8c16ea6751f2` |
| Global validation membership | `b9c6dbc2cb0fe595e8e70cc2425c9362bfebbd83630407da674096358278fd2c` |
| Reserved final-test membership | `a6402af3d145a8f2f746566208db1d3ca0f850224474ea6d53ac04f5751e9b80` |
| Shared train-only preprocessing | `85de5a26c3a89b4d0c8ef9f23148d7862001aec120976a559a3d70dc94187ec5` |
| Two-client validation context | `01717851c2ca2722f418109499aa94638e6e3241b4034319376154274450dd37` |
| Five-client validation context | `d98478fa39a910ba21021bd1adf134b148373a050b80d8becf80f11d2bef084a` |
| Ten-client validation context | `b639ea75afa738c05a989b95ef6a654916b9e81867ba7ede98332ee3b64f8f73` |
| Initial zero parameters | `43e1fb25241290f5407c907a7d8d631f3f9344814baaf0192b7285732c60bf97` |

## 4. Client-level training and validation distributions

Counts are per client and applied in both rounds. Training fraud counts come from the verified partition. Original training, post-SMOTE training, and validation counts agree with the run records.

| Client count | Client IDs | Original train | Train fraud | Post-SMOTE train | Validation | Validation fraud |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 0, 1 | 90,792 | 151 | 181,282 | 22,698 | 38 |
| 5 | 0, 1 | 36,318 | 61 | 72,514 | 9,079 | 15 |
| 5 | 2, 3 | 36,316 | 60 | 72,512 | 9,079 | 15 |
| 5 | 4 | 36,316 | 60 | 72,512 | 9,080 | 16 |

## 5. Original-count FedAvg weights and SMOTE policy

The server weights each update by the client’s original training count divided by 181,584. The two-client weights are `90,792 / 181,584 = 0.5` each. In the five-client run, clients 0 and 1 each have weight `36,318 / 181,584 ≈ 0.20000660851176316`. Clients 2–4 each have weight `36,316 / 181,584 ≈ 0.19999559432549124`.

SMOTE uses seed 42 and the default five nearest neighbors within each client’s training subset. It balances the fraud class to the local legitimate count before the single L-BFGS iteration. The total post-SMOTE count is 362,564 in either completed configuration. The smaller local partitions change the candidate neighbors and synthetic observations, which changes the local optimization problem. [Aggregation policy](AGGREGATION.md) · [Local training](LOCAL_TRAINING.md)

## 6. Complete two-client and five-client validation results

The table preserves the precision of the retained JSON and MLflow values. Each round evaluated 45,396 observations, including 76 frauds.

| Metric | Two clients R1 | Two clients R2 | Five clients R1 | Five clients R2 |
| --- | ---: | ---: | ---: | ---: |
| Fit participation | 2/2 | 2/2 | 5/5 | 5/5 |
| Validation participation | 2/2 | 2/2 | 5/5 | 5/5 |
| Log loss | 0.7040588855743408 | 0.35234734416007996 | 0.7023789446838039 | 0.35899581709026984 |
| Accuracy | 0.6740241430963081 | 0.9652832848709137 | 0.6717111639792052 | 0.9618248303815314 |
| Fraud precision | 0.004976462676529926 | 0.042682926829268296 | 0.004941569282136894 | 0.038953811908736785 |
| Fraud recall | 0.9736842105263158 | 0.9210526315789473 | 0.9736842105263158 | 0.9210526315789473 |
| Fraud F1 | 0.009902315000669076 | 0.08158508158508158 | 0.00983323367218125 | 0.07474639615589963 |
| Specificity | 0.673521624007061 | 0.9653574580759047 | 0.6712047661076788 | 0.9618932038834952 |
| Balanced accuracy | 0.8236029172666883 | 0.9432050448274261 | 0.8224444883169972 | 0.9414729177312213 |
| Exact global AP | 0.6889721591437376 | 0.7562923128758857 | 0.6895103413800645 | 0.7560153410890018 |

Every metric support flag was true. The centralized evaluator confirmed that the pooled client confusion counts matched its counts exactly. In each run the Round 1 aggregate fingerprint matched the fingerprint sent at the start of Round 2. Both runs atomically published two completed rounds. Read-only SQLite checks found two `FINISHED` MLflow records per run, with 25 numeric metrics and seven evaluation tags matching JSON per two-client round and 31 numeric metrics and seven evaluation tags matching per five-client round. [Simulation outputs](SIMULATION.md)

## 7. Confusion matrices and metric comparisons

False alerts per true fraud alert are FP divided by TP.

| Clients | Round | TP | FP | TN | FN | False alerts per true fraud alert |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 74 | 14,796 | 30,524 | 2 | 199.945946 |
| 2 | 2 | 70 | 1,570 | 43,750 | 6 | 22.428571 |
| 5 | 1 | 74 | 14,901 | 30,419 | 2 | 201.364865 |
| 5 | 2 | 70 | 1,727 | 43,593 | 6 | 24.671429 |

Deltas are five clients minus two clients for the same round. The first column for each round gives the difference in the metric’s original units. Percentage points (pp) apply to scores expressed on a 0–1 scale.

| Metric | R1 difference | R1 pp | R2 difference | R2 pp |
| --- | ---: | ---: | ---: | ---: |
| Log loss | −0.001679940891 | — | +0.006648472930 | — |
| Accuracy | −0.002312979117 | −0.231298 | −0.003458454489 | −0.345845 |
| Fraud precision | −0.000034893394 | −0.003489 | −0.003729114921 | −0.372911 |
| Fraud recall | 0 | 0 | 0 | 0 |
| Fraud F1 | −0.000069081328 | −0.006908 | −0.006838685429 | −0.683869 |
| Specificity | −0.002316857899 | −0.231686 | −0.003464254192 | −0.346425 |
| Balanced accuracy | −0.001158428950 | −0.115843 | −0.001732127096 | −0.173213 |
| Exact global AP | +0.000538182236 | +0.053818 | −0.000276971787 | −0.027697 |

Five clients produced 105 additional false positives in Round 1 and 157 in Round 2, with equal reductions in true negatives. True-positive and false-negative counts were unchanged within each round. Round 2 recall was identical at 70 of 76. The aggregate counts cannot establish whether the same individual fraud observations were detected. Round 2 produced about 24.67 false alerts per true fraud alert with five clients and 22.43 with two clients.

## 8. Client-specific validation AP

Each value is the round’s **global model** evaluated on one client’s assigned validation subset. These values describe different local validation populations. No independently trained local model is evaluated in this table. Exact global AP ranks scores over the full validation population. An average of client AP cannot recover that ranking.

| Clients | Client ID | Round 1 AP | Round 2 AP |
| ---: | ---: | ---: | ---: |
| 2 | 0 | 0.6590479660708343 | 0.7461699807600183 |
| 2 | 1 | 0.7305606235692321 | 0.7822723966082294 |
| 5 | 0 | 0.7262975304578811 | 0.7714877242180024 |
| 5 | 1 | 0.5483731045814407 | 0.6458716397243869 |
| 5 | 2 | 0.7349675388416363 | 0.7903354917817079 |
| 5 | 3 | 0.7451397503430269 | 0.8405505621183588 |
| 5 | 4 | 0.7610281568921273 | 0.7922781568921274 |

## 9. Resource consumption and execution timelines

Milestone times are elapsed seconds from launch. Memory peaks come from process-tree samples at roughly 0.5-second intervals. Working set measures resident pages and can count shared pages multiple times when summed. Private commit measures a separate limit. Sampled peaks can miss short-lived allocations.

| Measurement | Two clients | Five clients |
| --- | ---: | ---: |
| Wall time | 31.91 s | 54.48 s |
| Process-tree CPU time | 36.89 CPU-s | 82.69 CPU-s |
| Flower round loop | 2.14 s | 1.69 s |
| Peak combined working set | 1,227 MiB | 2,470 MiB |
| Peak private commit | 1,935 MiB | 3,232 MiB |
| Snapshot complete | 6.63 s | 6.52 s |
| Server ready | 19.94 s | 36.52 s |
| Round 1 entered | 28.63 s | 52.02 s |
| Minimum host available RAM | 5.88 GiB | 5.90 GiB |
| Minimum Windows commit headroom | 6.36 GiB | 6.49 GiB |

At five-client server readiness, the launcher still held about 150 MiB working set and 851 MiB private commit. The ready server held about 251 MiB and 239 MiB, respectively. The two-client samples showed nearly the same fixed costs. At 47.52 s in the five-client run, all five client preparations overlapped near their memory peaks. Each held about 409–415 MiB working set and 426–432 MiB private commit in that sample. Both two-client preparations also approached their peaks in the same sample.

The readiness gap was 16.58 s before any additional client processes were active. Readiness to Round 1 then took 8.69 s with two clients and 15.50 s with five. The sampled evidence cannot separate the effects of import and parsing activity, CPU contention, and other host variation on the wall-time difference.

The five-client launch observation recorded at least 7.99 GiB available RAM and 9.60 GiB commit headroom. During execution, the peak of 7,684 pages-in/s occurred at 8.02 s, **before any client was launched**. The longest sampled stretch above 128 pages-in/s spanned 12 s. Pages-in/s includes reads for hard faults backed by files such as executables and mapped data as well as the pagefile. The counter alone cannot establish pagefile thrashing.

All six observed two-client job processes and all nine five-client job processes exited with code zero. Both jobs were empty after completion.

## 10. Ten-client technical feasibility

The existing partition and preprocessing functions verified this configuration without starting Flower, performing SMOTE resampling, training, or producing predictions. The ten-client plan uses the common checkpoint settings and the identities in section 3. Every client exceeds the six-row minority minimum for SMOTE. Post-SMOTE counts and weights are expectations derived from the verified counts.

| Client IDs | Original train | Train fraud | Expected post-SMOTE | Validation | Validation fraud | Expected FedAvg weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0, 1 | 18,160 | 31 | 36,258 | 4,539 | 7 | 0.10000881134901754 |
| 2, 3 | 18,158 | 30 | 36,256 | 4,539 | 7 | 0.09999779716274562 |
| 4, 5, 6, 7, 8, 9 | 18,158 | 30 | 36,256 | 4,540 | 8 | 0.09999779716274562 |

The unchanged architecture would perform **12 full-CSV preparations**. The launcher validates and snapshots the input, the server prepares its validation context before readiness, and ten clients independently read and prepare the full CSV. The ten client preparations can overlap. Smaller local arrays reduce fit-time allocations per client. Full parsing, dependency imports, and allocator retention remain relevant during startup. Supported numerical libraries are limited to one compute thread per child. The Python and gRPC runtimes have their own threads. [Launcher and isolation](SIMULATION.md)

## 11. Ten-client resource assessment and NO-GO decision

The 12.11-second feasibility observation on the 15.73 GiB Windows host found no sustained paging or competing experiment process. The observed minima fell below the proposed launch margins.

| Host capacity | Observed minimum | Proposed launch minimum |
| --- | ---: | ---: |
| Available physical RAM | 8.04 GiB | 10 GiB |
| Windows commit headroom | 9.48 GiB | 11 GiB |

| Ten-client planning scenario | Combined working set, unmeasured | Private commit, unmeasured |
| --- | ---: | ---: |
| Ordinary overlap | 4.3–5.1 GiB | 5.1–6.1 GiB |
| Adverse overlap | 6–7 GiB | 7–8 GiB |

The ranges extrapolate fixed launcher and server costs plus concurrent client startup allocations. The adverse case allows larger overlapping parse and conversion peaks. The ranges are estimates and can miss larger peaks. Ten-client wall time, RPC time, and model metrics are unmeasured. The proposed thresholds retain room above the sustained-memory stop condition. The existing 600 s launcher deadline, 30 s per-RPC timeout, 660 s external watchdog, and 0.5 s sampling remain the reference policies.

**Technically validated partition configuration; experiment execution deferred due to conservative resource safety requirements.**

## 12. Potential future scalability improvements

| Proposal | Benefit and limitations | Isolation, reproducibility, and comparability |
| --- | --- | --- |
| Higher-memory Windows environment | Provides more RAM and commit headroom with the current launcher. Host CPU, storage, and paging behavior may differ. | Pin the environment and verify dataset, partition, preprocessing, and initialization fingerprints. Keep the same isolated output policy. |
| Bounded or staggered client preparation | Can reduce concurrent parser allocations. Adds coordination and can extend startup and registration. | Verify preparation completion, participation, ordered partitions, timeout behavior, and cleanup of partial runs. The changed startup schedule affects resource comparisons. |
| One-time preprocessing with isolated client partitions | Avoids repeated full-CSV preparation. Adds materialized data and associated I/O. | Fit only on the verified training membership. Keep each client’s arrays inside its isolated experiment scope, exclude the final test, and verify row ordering, fingerprints, and numerical parity. |
| Short-lived launcher preparation helper | Could release launcher preparation allocations after snapshot creation. Full-CSV preparation in each client would still occur. | Verify exclusive snapshot creation, its hash, child lifecycle, and failure cleanup. Measure launcher memory savings under the same monitoring policy. |

These are proposals. Comparable resource measurements under materially changed execution conditions require repeating the two- and five-client reference configurations under those same conditions.

## 13. Reproduction instructions

From the root of a separate checkout at the intended checkpoint, use the Phase 0 environment and validated reference CSV. Use `4be14fa62c268d96118ead3048d22cbd44f4d888` for the original two-client source or `0b206309f1b2a78ef00bd3673786c049842bc7b4` for the five-client source. Run the setup and the launcher block for the chosen configuration in the same PowerShell session. Each invocation requires its own fresh external run directory and sibling evidence directory. The system temporary directory is suitable when it is outside the checkout. [Environment setup](ENVIRONMENT.md) · [Input verification](DATASET.md) · [Isolated output layout](SIMULATION.md)

Check these approved thresholds immediately before launching the selected configuration.

| Configuration | Available physical RAM | Windows commit headroom |
| --- | ---: | ---: |
| Two-client reference | At least 5 GiB | At least 6 GiB |
| Five-client reference | At least 7 GiB | At least 8 GiB |

Both require at least 2 GiB free disk space on the output volume, a free localhost port (24088 in these commands), and no material competing workload.

```powershell
$expected = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'
if ((Get-FileHash -LiteralPath .\data\creditcard.csv -Algorithm SHA256).Hash -ne $expected) {
    throw 'Reference CSV SHA-256 does not match'
}
$root = (Resolve-Path -LiteralPath '.').Path
$outputRoot = (Resolve-Path -LiteralPath ([System.IO.Path]::GetTempPath())).Path
$rootPrefix = $root.TrimEnd('\') + '\'
$outputPrefix = $outputRoot.TrimEnd('\') + '\'
if ($outputPrefix.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose an existing output parent outside the checkout'
}
function Get-FreshReferenceRunDirectory {
    param([string]$Name)

    $runDir = Join-Path $outputRoot $Name
    foreach ($dir in @($runDir, "$runDir-evidence")) {
        if (Test-Path -LiteralPath $dir) {
            throw "Choose fresh run and evidence directory names for $Name"
        }
    }
    return $runDir
}
```

**Two-client launcher command**

```powershell
$run2 = Get-FreshReferenceRunDirectory 'fl-reference-2c2r-s42'
& .\.venv-phase0\Scripts\python.exe -B -X utf8 .\run_simulation.py `
    --dataset .\data\creditcard.csv --run-dir $run2 `
    --num-clients 2 --rounds 2 --seed 42 --port 24088 --timeout 600
if ($LASTEXITCODE -ne 0) { throw 'Two-client run failed. Preserve its evidence.' }
```

**Five-client launcher command**

```powershell
$run5 = Get-FreshReferenceRunDirectory 'fl-reference-5c2r-s42'
& .\.venv-phase0\Scripts\python.exe -B -X utf8 .\run_simulation.py `
    --dataset .\data\creditcard.csv --run-dir $run5 `
    --num-clients 5 --rounds 2 --seed 42 --port 24088 --timeout 600
if ($LASTEXITCODE -ne 0) { throw 'Five-client run failed. Preserve its evidence.' }
```

The commands invoke the launcher with its 600-second deadline. The external monitoring wrapper separately applies the 660-second Windows Job Object watchdog and collects 0.5-second samples in the selected sibling evidence directory. Preserve partial outputs and monitoring evidence on failure. Verify participation, parameter continuity, centralized and pooled confusion counts, two completed JSON rounds, and exact MLflow agreement. Elapsed time and memory depend on the host state.

## 14. Scientific limitations and conclusions

This comparison covers one dataset, one partition seed, one machine, and two communication rounds. Changing client count changes local partition sizes, SMOTE neighborhoods, and the local optimization problem. The observations establish neither statistical equivalence nor a general client-count effect. The simulation measures local execution and centralized validation on one machine. It does not measure institutional network performance or establish institutional privacy.

Both runs reached similar exact global AP in Round 2 on the common validation set. At the fixed threshold, the five-client run produced 157 additional false positives with equal recall. The false-alert burden remained substantial in both runs. All 56,746 reserved final-test observations remain unscored. No threshold optimization, calibration, or additional hyperparameter tuning was performed.
