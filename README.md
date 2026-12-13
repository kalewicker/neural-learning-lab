# Neural Learning Lab

Can a learner use knowledge from earlier tasks to reduce the cost of acquiring new capabilities? The Developmental Neural Learner project starts with exact symbolic inference in a finite transformation laboratory. Neural learning and cumulative transfer are planned.

[Latest development results](reports/e01-vectors-v1.md) · [Vector protocol](docs/e01-vectors-v1.md)

[Plan v0.2](developmental_neural_learner_implementation_plan_v0.2.md) · [Smoke protocol](docs/smoke-v1.md) · [First report](reports/smoke-v1.md)

The E00 reference implementation is a Python standard-library CPU reference. Tested with Python 3.12.13 on macOS. The smoke timer uses POSIX signals. From this directory use a fresh output path for every run.

```sh
export PYTHONPATH=src
python3 -m unittest discover -s tests -v
python3 -m dnl smoke runs/example
python3 tests/audit_smoke.py runs/example
cat runs/example/report.md
```

The trusted parent holds hidden tables, charges distinct queries and scores all 512 inputs. A fresh learner subprocess per task and policy receives a policy, independent shuffle seed, control tokens and replies. It sends a prediction, hypothesis counts, lookup counter and actions. Process separation guards against accidental coupling only. Keep manifests and traces private. The controller never supplies scores. A singleton permits carrying the prediction forward because the exact deterministic posterior cannot change.

The public reference tier includes constants, variables and one level of scalar operators per output. It deduplicates by behavior and factors the uniform prior over 86³ possible packed behaviors. The independent audit rebuilds the tables, compatible sets and scores from recorded actions. It also reconstructs the random order, entropy optimum using integer products, and selection and filtering reads. These reads exclude catalogue construction and do not measure total compute. Compare a second fresh run with `diff -r` for deterministic replay.

The first run and replay are in runs/smoke-v1 and runs/replay-v1. Both passed byte comparison. The eight tasks are development fixtures. No locked bank exists. The original plan had SHA-256 `77eca049a38b32a536e2df1778db35d1a9708ac258472cabccaeca88bfe95675`.

## E00 reference checks

[Protocol](docs/e00-v2.md) · [Results](reports/e00-v2.md)

Run the smoke command above. Resume an interrupted run with `python3 -m dnl resume runs/example` under the identical source and platform. Use one controller per directory. A committed SQLite event stores each deterministic lookup and its charge together before transmission. Resume recomputes learner state from the beginning, checking each event against the committed prefix and replaying stored replies without new world queries. A response record indicates commitment. The subsequent snapshot confirms processing. An incomplete prefix can end between them. Failure before the journal is initialized cannot be resumed.

The reference protocol passed 14 unit and integration tests and independent audit of all 16 trajectories. A forced controller kill after 49 committed events in runs/e00-v2-interrupted produced the expected broken worker pipe. After resume, all four exports matched runs/e00-v2 byte for byte. A separate injected interruption before delivery verified no duplicate dispatch. Recovery recomputation costs extra physical work. The wall limit applies per invocation. No hard RSS cap, aggregate restart-time budget or external-world exactly-once guarantee is implemented.

## E01 development census

[Protocol](docs/e01-census-v1.md) · [Results](reports/e01-census-v1.md)

```sh
export PYTHONPATH=src
python3 experiments/census.py runs/census-example
python3 tests/audit_census.py runs/census-example
```

The independent ordered-pair enumeration verified all 3,971 scalar behaviors, their depth strata, first singleton times and compatible counts. Under one fixed order, only 2 of 86 shallow behaviors were unique after five inputs against the expanded catalogue. Of the 3,885 depth-two additions, 1,346 were unique. Depth alone is a poor basis for matching these groups under this order.

## E01 vector development panel

[Protocol](docs/e01-vectors-v1.md) · [Results](reports/e01-vectors-v1.md)

```sh
export PYTHONPATH=src
python3 experiments/vectors.py runs/vectors-example
python3 tests/audit_vectors.py runs/vectors-example
cat runs/vectors-example/report.md
```

The 80 vectors share 16 passive input orders. All 1,280 profiles reached unique identification by 32 inputs in the full depth-two reference class. After five inputs, 15.6% of shallow scalar behaviors and 42.1% of the deeper ones were uniquely identified on average. Shallow behaviors had the smaller proportion in every order. Match difficulty by observed ambiguity alongside expression depth.

M combines rotation and addition using XOR. N uses subtraction instead. The 16 familiar and 16 withheld tasks share paired background coordinates. Neither group shares any scalar output behavior with the source. Their passive costs differed by 0.086 queries on average. This descriptive comparison cannot establish statistical equivalence or transfer. Motif opportunities are supplied by the generator.

The audit independently reconstructs the catalogue, primitive costs, split membership, distances and query profiles. The scripts generate local development data. Raw runs are excluded from Git. No locked bank has been generated.

Next, E02 should compare exact information gain and random acquisition on paired development tasks with a separate scoring-work ledger. Bounded inference, learning and transfer remain future work.
