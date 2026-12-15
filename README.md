# Neural Learning Lab

Can a learner use knowledge from earlier tasks to reduce the cost of acquiring new capabilities? The Developmental Neural Learner project starts with exact symbolic inference in a finite transformation laboratory. E03 adds task-local neural prediction and query selection. E05 tests one stage of library discovery. E06 tests neural ranking of candidate expressions with and without that library. Sustained accumulation remains untested.

[Latest development results](reports/e07-v1.md) · [E07 protocol](docs/e07-v1.md)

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

## E02 exact acquisition

[Protocol](docs/e02-v1.md) · [Audited results and curves](reports/e02-v1.md)

With the full behavioral catalogue, maximum-entropy queries reduced mean time to first exact prediction from 7.194 to 4.638 observations. At five queries, 78 of 80 active trajectories and 354 of 1,280 random trajectories had exact predictions. All trajectories eventually identified the behavior. The comparison measures acquisition on this development panel under the supplied grammar.

The uncached active algorithm used 510.7 times as many candidate reads through identification. A post-run inspection found that all 80 active trajectories opened with input index 101, or (1, 4, 5). Recomputing this same choice consumed 6,099,456 reads per task, 87.5% of mean selection reads. A shared first choice could reduce this cost. E02 charged it every time.

To reproduce, generate and audit the E01 vector panel above, then run from the same checkout with fresh output paths.

```sh
export PYTHONPATH=src
python3 experiments/e02.py smoke runs/vectors-example runs/smoke-e02
python3 tests/audit_e02.py runs/vectors-example runs/smoke-e02
# Proceed only after the 16-trajectory smoke audit passes.
python3 experiments/e02.py panel runs/vectors-example runs/panel-e02
python3 tests/audit_e02.py runs/vectors-example runs/panel-e02
python3 experiments/report_e02.py runs/panel-e02
```

A separate isolated Python worker receives a public catalogue, a policy seed and charged responses. The controller stores local events and results. The independent checker verifies the policy choices, work counters, predictions and endpoints. Timings vary by machine. This development harness does not resume partial runs.

## E03 bounded inference

[Protocol](docs/e03-v1.md) · [Audited results](reports/e03-v1.md) · [Acquisition curves](reports/e03-curves.csv)

Reproduce E01 vectors and E02 above first. E03 uses Python 3.12 and a pinned NumPy environment. Each invocation needs a fresh output directory. The audit reconstructs symbolic posteriors and checks actions independently. Neural replay uses the same model implementation. The private traces require several hundred MB locally.

```sh
export PYTHONPATH=src
python3 -m venv .venv-e03
.venv-e03/bin/python -m pip install -r requirements-e03.txt
.venv-e03/bin/python -m unittest discover -s tests
.venv-e03/bin/python experiments/e03.py smoke runs/vectors-example runs/smoke-e03
.venv-e03/bin/python tests/audit_e03.py runs/vectors-example runs/smoke-e03
# Proceed after the smoke and E02 audits pass.
.venv-e03/bin/python experiments/e03.py panel runs/vectors-example runs/panel-e03
.venv-e03/bin/python tests/audit_e03.py runs/vectors-example runs/panel-e03
.venv-e03/bin/python experiments/report_e03.py runs/panel-e03 runs/panel-e02 runs/panel-e03
```

The panel uses a precomputed public catalogue. K caps the number of retained hypotheses per coordinate. The search cursor can still reach all 3,971 candidates except under the separate 2,048-entry prefix intervention. Tables, candidate order and temporary scoring buffers are outside K. The study does not establish an end-to-end memory bound or measure program enumeration costs.

Active symbolic selection at K=128 reduced mean first-exact cost from 7.090 to 4.605 queries, with all 400 paired cases solved. At K=8 it used 4.730 queries. All five seed blocks showed savings at both bounds. K=8 used about 86,533 total candidate reads per active trajectory versus 524,237 at K=128, but took more worker CPU time. Frequent small refill operations are a possible cost to profile. Both eventually scanned all 11,913 coordinate candidates to certify identification.

With the 2,048-entry prefix, both policies solved only the 51 reachable cases. All 349 other cases exhausted a coordinate. The cold-start neural acquisition policy took 10.857 capped queries with symbolic prediction. Hybrid selection took 4.617, close to symbolic alone. Neither direct MLP baseline attained exact agreement. These results apply to the small online ensemble and supplied catalogue, with no prior experience, tuning or locked evaluation.

## E04 supplied abstractions

[Protocol](docs/e04-v1.md) · [Results](reports/e04-v1.md) · [All strata](reports/e04-strata.csv) · [Curves](reports/e04-curves.csv)

The isolated worker searches executable scalar expressions in increasing encoded size. Supplied macros receive shorter encodings. Calls still pay for every expanded expression node evaluated. The independent checker builds full semantic tables offline, then uses first mismatches to reconstruct candidate ranks, evaluations and call counts. E04 uses fixed input streams so differences reflect search order and resource limits.

Generate the E01 vector panel first. Use the pinned NumPy environment from E03 for auditing and the standard Python 3.12 interpreter for the experiment. Choose fresh output directories.

```sh
export PYTHONPATH=src
python3 experiments/e04.py smoke runs/vectors-example runs/smoke-e04
.venv-e03/bin/python tests/audit_e04.py runs/vectors-example runs/smoke-e04
# Continue only after all 64 smoke paths pass.
python3 experiments/e04.py panel runs/vectors-example runs/panel-e04
.venv-e03/bin/python tests/audit_e04.py runs/vectors-example runs/panel-e04
python3 experiments/report_e04.py runs/panel-e04 runs/panel-e04
```

E04 passed its pooled development gate. On 160 M-bearing cases, the supplied M definition reduced mean observations to first exact agreement from 6.425 to 5.9625 and expanded node visits from 220,248 to 190,335. Both approaches solved all 160. The cost effect changed direction by context. M increased work by 7.2% on familiar instances and saved 25.9% when an outer rotation wrapped the motif. None of the search limits bound, so the doubled primitive allowance added no information about performance under scarcity.

Giving the expanded primitive trees the same priority reproduced M's predictions and node counts exactly. The advantage here comes from which expressions the search tries first. E05 should test whether the learner can discover that priority from training evidence, including whether gains survive the cost of mining and the extra search branches on unrelated tasks. No macro was learned in E04.

## E05 discovery from inferred programs

[Protocol](docs/e05-v1.md) · [Results](reports/e05-v1.md) · [Proposal records](reports/e05-proposals.csv) · [All strata](reports/e05-strata.csv) · [Curves](reports/e05-curves.csv)

The training subprocess receives fixed 32-response tapes. Search advances in input order. A miner replaces the leaves of six-node, three-leaf fragments with positional arguments, ranks them by compression, verifies each supporting rewrite and evaluates the leading candidate on separate cached training tasks. The learner receives no task labels, hidden programs, oracle library or private scores. The template class, grammar, mining rule and search priority are engineered. The controller creates evaluation forks in a separate process after training.

Generate the E01 vector panel first. The experiment uses standard Python 3.12 and the checker uses NumPy from the E03 environment. Choose fresh output directories.

```sh
export PYTHONPATH=src
python3 experiments/e05.py smoke runs/vectors-example runs/smoke-e05
.venv-e03/bin/python tests/audit_e05.py runs/vectors-example runs/smoke-e05
# Continue only after all 216 smoke assignments pass.
python3 experiments/e05.py panel runs/vectors-example runs/panel-e05
.venv-e03/bin/python tests/audit_e05.py runs/vectors-example runs/panel-e05
python3 experiments/report_e05.py runs/panel-e05 runs/panel-e05
```

E05 passed the selective-transfer development gate. Across all five input orders the M-trained learner recovered `xor(rotl1(a), add(b,c))` from inferred fragments on 16 tasks. It used the definition on all 160 familiar and wrapped M cases. First exact predictions required 5.9625 observations on average versus 6.425 without the entry. Both arms consumed fixed 32-response evaluation streams. The diverse curriculum's top proposal compressed the inferred training programs, but selection rejected it in every order.

The gain was conditional. On 32 related tasks, search saved about 957,000 expanded visits per order before the costs of learning. After verification and internal replay the margin was about 90,000 visits. Charging the original training searches erased the margin. On the 64-task mixed battery, the M library increased search work even before training costs. This single-stage result motivates E06's factorial test of whether a learned search guide can prioritize useful entries without imposing their full branching cost on unrelated problems. Compare against inexpensive frequency and context baselines.

## E06 search guidance

[Protocol](docs/e06-v1.md) · [Factorial comparison](reports/e06-v1.md) · [Strata and costs](reports/e06-strata.csv) · [Accuracy curves](reports/e06-curves.csv)

First generate E01 vectors and run and audit the full E05 panel. Use the pinned NumPy environment from E03. E06 uses the M curriculum’s inferred programs, the accepted library where enabled and public synthetic practice. It trains no model on evaluation targets. Each arm receives the same first three observations per task and order. The guide then ranks the remaining untried expressions once, leaving the current solution in place. All fixed streams run before the closed-loop evaluation.

```sh
export PYTHONPATH=src
.venv-e03/bin/python experiments/e06.py smoke runs/vectors-example runs/panel-e05 runs/smoke-e06
.venv-e03/bin/python tests/audit_e06.py runs/vectors-example runs/panel-e05 runs/smoke-e06
# After all 160 smoke paths pass, use a fresh panel directory.
.venv-e03/bin/python experiments/e06.py panel runs/vectors-example runs/panel-e05 runs/panel-e06
.venv-e03/bin/python tests/audit_e06.py runs/vectors-example runs/panel-e05 runs/panel-e06
.venv-e03/bin/python experiments/report_e06.py runs/panel-e06 runs/panel-e05 runs/panel-e06
```

Use the same interpreter and numerical backend to verify exact ranking digests. Worker CPU includes recording the guide's ranking digest. The audit rebuilds semantic tables and production counts independently and replays neural fitting using the original implementation. The tests include numerical gradient checks. The search ledger charges expanded expressions and probe evaluations. CPU and setup costs are reported separately. No held-out confirmation is implied by this repeatedly used development panel.

E06 failed its replay gate. With the library, neural ranking used 9.3% fewer expanded visits to first exact agreement than size ordering, but mean queries increased from 6.06875 to 6.10625. The global frequency control used fewer visits than the neural guide. Shuffling teacher programs across evidence sets retained most of the savings. The experiment offers little evidence that the neural guide used task-specific evidence effectively.

Library interference on N fell from about 54,421 extra visits with size ordering to 39,087 with neural ranking. The library's benefit on M also fell, from about 29,912 visits saved to 6,055. This pattern also appeared with shuffled targets. Adaptive inputs did not reverse the comparison. Full-stream worker CPU rose with guidance, including reordering and instrumentation. Treat these timings as implementation-specific.

For E07, retain the simpler size-ordered solver as the reference. The next question is whether one discovered abstraction helps the learner discover another that transfers to a third family. The E06 result provides no basis for making neural guidance a prerequisite.

## E07 two generations of discovery

[Protocol](docs/e07-v1.md) · [Results](reports/e07-v1.md) · [Induction records](reports/e07-induction.csv) · [Transfer forks](reports/e07-forks.csv) · [Curves](reports/e07-curves.csv) · [Compression diagnosis](reports/e07-compression.csv)

Use the audited E05 panel and E01 vectors. The solver uses the standard library, and the checker uses the E03 NumPy environment. Only library entries persist. The solver can always search for primitive reconstructions. The intervention removes a stored shortcut. It leaves the underlying function expressible.

```sh
export PYTHONPATH=src
python3 experiments/e07.py smoke runs/vectors-example runs/panel-e05 runs/smoke-e07
.venv-e03/bin/python tests/audit_e07.py runs/vectors-example runs/panel-e05 runs/smoke-e07
# Continue only after all 400 smoke assignments pass.
python3 experiments/e07.py panel runs/vectors-example runs/panel-e05 runs/panel-e07
.venv-e03/bin/python tests/audit_e07.py runs/vectors-example runs/panel-e05 runs/panel-e07
.venv-e03/bin/python tests/diagnose_e07.py runs/panel-e07 runs/panel-e07/e07-compression.csv
python3 experiments/report_e07.py runs/panel-e07 runs/panel-e07
```

E07 failed the causal chain gate. With four observations per mining task the M1 group accepted M2 in 0/5 orders and the deprived group in 2/5. With 32 observations both accepted it in 5/5. M2 helped on the third family, but access to M1 did not increase discovery. A post hoc reconstruction showed that M1 shortened the provisional solutions used to score compression. The learner then needed five examples to justify storing M2, versus three from primitives. This is a limitation of the current selection rule in a bounded grammar. A follow-up should separately register a comparison of compression-based nomination and validation on actual downstream search costs, retaining E07 as a failed result.

## E07b consolidation policies

[Registration](docs/e07b-v1.md) · [Results](reports/e07b-v1.md) · [Decisions](reports/e07b-decisions.csv) · [Transfer forks](reports/e07b-forks.csv)

Use the same E05 checkpoints and audited E07 output as above. The checker compares historical orders with E07 and independently reconstructs the new orders. Keep the original directories intact.

```sh
export PYTHONPATH=src
python3 experiments/e07b.py smoke runs/vectors-example runs/panel-e05 runs/smoke-e07b
.venv-e03/bin/python tests/audit_e07b.py runs/vectors-example runs/panel-e05 runs/panel-e07 runs/smoke-e07b
# Continue only after all 1,200 smoke assignments pass.
python3 experiments/e07b.py panel runs/vectors-example runs/panel-e05 runs/panel-e07b
.venv-e03/bin/python tests/audit_e07b.py runs/vectors-example runs/panel-e05 runs/panel-e07 runs/panel-e07b
python3 experiments/report_e07b.py runs/panel-e07b runs/panel-e07b
```

Both new rules passed the registered comparison within the M1 group. On ten fresh input orders, M2 discovery rose from 2/10 to 6/10. All four gains came from orders with exactly four supporting tasks. Expanding M1 before scoring changes the gain on those examples from −1 to +7. Mean native C queries fell from 5.325 to 4.550 with all 160 final answers exact. Primitive scoring reached the same transfer outcomes as utility with seven candidate trials versus 18 in the access group.

**The E07 causal gate still failed.** Under primitive scoring the deprived and empty-library groups both discovered M2 on orders 7200, 7202 and 7209. Access added 7201, 7204 and 7208. The diverse control had zero discoveries. This supports facilitation on these problems while leaving a working route through primitive reconstruction. The ten orders share task families and checkpoints.

The next useful test is a separately registered comparison on fresh development families with primitive scoring fixed. Measure how often M1 changes which tasks supply correct early M2 examples, and whether the effect survives matched sham libraries across families. Keep the original zero-discovery criterion for any claim of necessity.

## E07c cross-family development pilot

[Registration](docs/e07c-v1.md) · [Results](reports/e07c-v1.md) · [Learning decisions](reports/e07c-decisions.csv) · [Transfer forks](reports/e07c-forks.csv)

E07c varies the parent function across five families and fixes primitive-relative scoring. Each family starts with an empty library. Only an accepted six-node parent with the right behavior qualifies for the access intervention. Each comparison keeps all five input orders, including failed acquisition. The learner receives only the library and observed examples.

```sh
export PYTHONPATH=src
python3 experiments/e07c.py smoke runs/vectors-example runs/smoke-e07c
.venv-e03/bin/python tests/audit_e07c.py runs/vectors-example runs/smoke-e07c
# Continue only after all 200 smoke assignments pass.
python3 experiments/e07c.py panel runs/vectors-example runs/panel-e07c
.venv-e03/bin/python tests/audit_e07c.py runs/vectors-example runs/panel-e07c
python3 experiments/report_e07c.py runs/panel-e07c runs/panel-e07c
```

**E07c failed both registered thresholds.** Two of five families showed recurring facilitation (four required). Only `xr?x??` passed all seven E07 checks. In that family access yielded two M2 discoveries versus zero with the sham. Native transfer took 5.225 versus 6.0625 queries. The other facilitation success, `x?sr??`, also produced an M2 discovery with an empty library.

The learner solved all 400 initial mining tasks, yet stored the intended parent in only 15/25 blocks. In `srx???` and `srs???`, the intended function appeared in just three and two of 16 final mining programs respectively per order. The nominated definitions increased selection work in all ten blocks and were rejected. Both paired libraries therefore started empty. In `a?ra??` access improved transfer but discovery tied at 4/5.

A useful next diagnostic would compare the learned checkpoint with a supplied correct parent and a matched sham on every family. This would separate failures to acquire M1 from failures to exploit it. A supplied parent cannot establish a learned chain.

## E07d supplied-parent diagnosis

[Registration](docs/e07d-v1.md) · [Results](reports/e07d-v1.md) · [Learning decisions](reports/e07d-decisions.csv) · [Transfer forks](reports/e07d-forks.csv)

Repeat the E07c panel with learned, supplied, sham and empty B libraries. Restore the same learned A state for every C comparison, including when it was empty. The two families without a learned checkpoint in E07c are the primary diagnostic cases. The other three check whether supplying the original syntax changes outcomes when a learned equivalent exists.

```sh
export PYTHONPATH=src
python3 experiments/e07d.py smoke runs/vectors-example runs/smoke-e07d
.venv-e03/bin/python tests/audit_e07d.py runs/vectors-example runs/panel-e07c runs/smoke-e07d
# Continue only after all 320 smoke assignments pass.
python3 experiments/e07d.py panel runs/vectors-example runs/panel-e07d
.venv-e03/bin/python tests/audit_e07d.py runs/vectors-example runs/panel-e07c runs/panel-e07d
python3 experiments/report_e07d.py runs/panel-e07d runs/panel-e07d
.venv-e03/bin/python tests/diagnose_e07d.py runs/vectors-example runs/panel-e07d runs/panel-e07d/e07d-aliases.csv
```

**Neither primary family passed.** Supplying M1 left discovery at 3/5 orders in each family, matching the empty learned checkpoint. In `srx???` mean native transfer cost stayed at 4.4875 queries. In `srs???` it fell from 4.9875 to 4.5750, but the learner gained one discovery and lost another. None of the six supplied-arm M2 discoveries used M1 on any supporting task.

A [post hoc rank check](reports/e07d-aliases.csv) found a structural limitation in both primary comparisons. Their parents have the form x − y, so negation yields y − x. A six-node primitive with reversed operands ties the encoded size of the negated library call. The primitive comes first for every one of 144 bindings per family. Any evidence consistent with that call also fits the earlier primitive. All six discoveries stored this alternative. The other three parents had no equivalent primitive core in this grammar.

This result leaves the E07c failures intact. It rules out fixing these cases solely by supplying the intended parent under the same search order. A useful next comparison would vary tie order on matched development tasks and measure both actual parent use and downstream benefit. More calls alone would show a change in representation.

## E07e equal-cost search order

[Registration](docs/e07e-v1.md) · [Results](reports/e07e-v1.md) · [Decisions](reports/e07e-decisions.csv) · [Transfer forks](reports/e07e-forks.csv)

Use the audited E07d panel. Both subtraction families had empty learned checkpoints. During B only, compare the original search order, swaps of equivalent bound programs and priority for equal-cost calls to the initial library slot. Reuse the original order in C.

```sh
export PYTHONPATH=src
python3 experiments/e07e.py smoke runs/vectors-example runs/smoke-e07e
.venv-e03/bin/python tests/audit_e07e.py runs/vectors-example runs/panel-e07d runs/smoke-e07e
# Continue only after all 720 smoke assignments pass.
python3 experiments/e07e.py panel runs/vectors-example runs/panel-e07e
.venv-e03/bin/python tests/audit_e07e.py runs/vectors-example runs/panel-e07d runs/panel-e07e
python3 experiments/report_e07e.py runs/panel-e07e runs/panel-e07e
```

**Priority and swap each passed in both families.** With a supplied parent, M2 discovery went from 3/5 to 5/5 orders in each family. Mean native C queries fell from 4.4875 to 4.0875 in `srx???` and from 4.5750 to 4.2125 in `srs???`. Both interventions also beat the empty controls. The sham reduced discovery in `srs???`, so the sham contrast alone would overstate the benefit.

A post hoc comparison found that swap preserved every prediction throughout all 160 paired supplied mining tasks. It changed which general expression the learner extracted from those predictions. Priority yielded 46 more correct M2 support tasks than swap, with identical discovery counts and mean C queries. Setup for swap includes full truth tables and is outside the search ledger.

The parents were supplied on two previously examined families. The next question is whether the learner can recover useful parent definitions from A when several expressions fit the same examples. A separate experiment could retain multiple equivalent explanations per task during consolidation and test them on other bindings before repeating the chain with learned parents.

## E07f learning from equivalent explanations

[Registration](docs/e07f-v1.md) · [Results](reports/e07f-v1.md) · [A acquisition](reports/e07f-acquisition.csv) · [B decisions](reports/e07f-decisions.csv) · [Transfer forks](reports/e07f-forks.csv)

Start with the same empty library and provisional answers. The single method counts only the selected program. The multiple method counts each six-node expression that can produce the same answers across all inputs with a legal binding. Each method tests one proposal on eight separate tasks. Whatever it accepts enters B without target filtering. Only the B addition enters C.

```sh
export PYTHONPATH=src
python3 experiments/e07f.py smoke runs/vectors-example runs/smoke-e07f
.venv-e03/bin/python tests/audit_e07f.py runs/vectors-example runs/panel-e07c runs/panel-e07e runs/smoke-e07f
# Continue only after all 400 smoke assignments pass.
python3 experiments/e07f.py panel runs/vectors-example runs/panel-e07f
.venv-e03/bin/python tests/audit_e07f.py runs/vectors-example runs/panel-e07c runs/panel-e07e runs/panel-e07f
python3 experiments/report_e07f.py runs/panel-e07f runs/panel-e07f
```

**Both selected families passed the facilitation gate.** The intended parent received 16 votes in each block under multiple explanations. Acquisition rose from 0/10 to 10/10 and M2 discovery from 6/10 to 10/10. All ten learned-arm B decisions and all 50 transfer summaries matched their supplied-parent counterparts. Mean native C queries fell from 4.7375 to 4.1500 with 160/160 final successes in both arms. Empty controls also discovered M2 in 6/10, so necessity remains unestablished.

Counting the one-time index, the multiple method cost 53,208,385 expanded visits across A, B and native C compared with 30,072,408 for single. The five orders per family reuse problems selected after earlier failures. A useful next test would freeze the learner and vary both the parent functions and how consistently each parent recurs across tasks, including unrelated tasks to measure spurious consolidation.

## E07g recurrence across fresh families

[Registration](docs/e07g-v1.md) · [Results](reports/e07g-v1.md) · [Parent acquisition](reports/e07g-acquisition.csv) · [B decisions](reports/e07g-decisions.csv) · [C forks](reports/e07g-forks.csv)

The E07f workers stay fixed. Five new parent families each use five paired input orders. In A the intended parent generates 24, 12 or zero examples across the mining and selection splits. Distractors have distinct generating functions and cannot match a binding of the intended parent. B and C stay fixed across levels, including when an earlier discovery fails.

```sh
export PYTHONPATH=src
python3 experiments/e07g.py smoke runs/vectors-example runs/smoke-e07g
.venv-e03/bin/python tests/audit_e07g.py runs/vectors-example runs/smoke-e07g
# Continue only after all 600 smoke assignments pass.
python3 experiments/e07g.py panel runs/vectors-example runs/panel-e07g
.venv-e03/bin/python tests/audit_e07g.py runs/vectors-example runs/panel-e07g
python3 experiments/report_e07g.py runs/panel-e07g runs/panel-e07g
```

**Acquisition and specificity passed. The registered generalization comparison failed.** Multiple explanations recovered the correct parent and used it to discover M2 in 25/25 orders at full recurrence and 25/25 at half. At zero, selection rejected all five proposals, leaving 0/25 stored entries. With the same five families repeated across orders, these counts do not measure population rates.

Only `ras???` improved on every required comparison at either positive level, below the four-family threshold. In the other four families both methods stored exactly the same definition on every order. At full recurrence, mean native transfer queries were 3.7925 for multiple, 4.1050 for single and 5.1525 for empty. All three reached 400/400 final exact solutions. Half recurrence changed mining and selection together, so the result cannot isolate their individual effects.

The next useful test is whether a cheap measure of disagreement among initial solutions can predict when to pay for alternative explanations. Compare a frozen selective rule with always using single or multiple, charging index construction and recording lost discoveries as well as saved work.

## E07h selective consolidation

[Registration](docs/e07h-v1.md) · [Results](reports/e07h-v1.md) · [Paired blocks](reports/e07h-blocks.csv) · [A](reports/e07h-acquisition.csv) · [B](reports/e07h-decisions.csv) · [C](reports/e07h-forks.csv)

On the E07g families, compare single, multiple and selective acquisition under fresh orders and four nested levels of recurrence. The selector counts how many distinct mining tasks chose each expression before consulting the alternative index or trying a proposal. It uses the single method when the leading expression appears on at most two tasks or on at least eight with more than twice the runner-up's support. Otherwise it searches alternatives. Only the chosen branch runs in the isolated selector process.

```sh
export PYTHONPATH=src
python3 experiments/e07h.py smoke runs/vectors-example runs/smoke-e07h
.venv-e03/bin/python tests/audit_e07h.py runs/vectors-example runs/smoke-e07h
# Continue only after all 480 smoke assignments pass.
python3 experiments/e07h.py panel runs/vectors-example runs/panel-e07h
.venv-e03/bin/python tests/audit_e07h.py runs/vectors-example runs/panel-e07h
python3 experiments/report_e07h.py runs/panel-e07h runs/panel-e07h
```

**E07h failed its registered comparison.** Selective skipped 33/100 alternative searches and lowered A visits by 2.6% relative to always multiple. With one cached index per method, total expanded visits increased by 9.9% (447.4 million versus 407.0 million). Rebuilding the index separately for each block reversed that cost ordering. These are computational counts on development tasks.

Full and half recurrence retained every linked discovery made by multiple. At quarter recurrence selective retained 9/14. All five losses came from blocks with a leader and runner-up tied at two tasks each. The same signal occurred in ten unrelated blocks. Agreement counts alone cannot separate those cases. A useful next test would screen for equivalent explanations using a small subset of public inputs, then verify surviving matches on all 512 before voting. Keep always multiple as the reference and count both screening and verification work.

## E07i exact matching with an eight-input screen

[Registration](docs/e07i-v1.md) · [Results](reports/e07i-v1.md) · [Block ledger](reports/e07i-blocks.csv)

E07i replays E07h’s always-multiple method with a smaller initial index. Each candidate is indexed by eight public outputs. All candidates sharing a key remain eligible until their remaining 504 outputs are checked. The first exact binding per syntax earns a vote. The worker caches the additional outputs only for candidates whose keys were requested.

Use the original audited E07h smoke and panel directories as separate references. The comparison checks every vote and acquisition trace, including rejected trials. It reruns discovery and transfer on the same development tasks.

```sh
export PYTHONPATH=src
python3 experiments/e07i.py smoke runs/vectors-example runs/smoke-e07i
.venv-e03/bin/python tests/audit_e07i.py runs/vectors-example runs/smoke-e07h runs/smoke-e07i
# Continue only after all 160 smoke assignments pass.
python3 experiments/e07i.py panel runs/vectors-example runs/panel-e07i
.venv-e03/bin/python tests/audit_e07i.py runs/vectors-example runs/panel-e07h runs/panel-e07i
python3 experiments/report_e07i.py runs/panel-e07i runs/panel-e07i
```

**E07i passed.** With one index shared across 100 blocks, the worker completed 1,861 of 12,960 candidate tables. Exact checks rejected 583 false matches and preserved every vote and all 62 linked discoveries. Index construction and completion fell from 39.81 million to 6.25 million expanded node visits. Total visits across acquisition, discovery and native transfer fell 8.25%. Rebuilding the index per block would increase the relative savings to 88.85%. Neither figure estimates wall-clock speed.

The E07 series supports using screened multiple explanations as the reference for a sustained-transfer pilot. The next question is whether cumulative reuse across blocks pays back acquisition costs while retaining earlier capabilities. The repeated development panel leaves confirmation and the original necessity failures open.

## E08 sustained transfer and deployment pilot

[Protocol](docs/e08-v1.md) · [Smoke correction](docs/e08-v2.md) · [Results](reports/e08-v2.md) · [Checkpoints](reports/e08-checkpoints.csv) · [Training](reports/e08-training.csv) · [Stream](reports/e08-stream.csv) · [Cost curves](reports/e08-resources.svg)

The E07i learner acquires each block independently. It appends accepted definitions to a persistent library for adaptation. Six checkpoints compare the same primary, retention and reversal tasks across eight arms. A separate deployment ledger charges for training, index construction and adaptation over 128 tasks, excluding probes.

The first smoke audit caught an incorrect frequency lookup for wrapped expressions. That attempt stopped before the panel. The new registration corrects the control and keeps the original comparisons and thresholds.

```sh
export PYTHONPATH=src
python3 experiments/e08.py smoke runs/vectors-example runs/smoke-e08-v2
.venv-e03/bin/python tests/audit_e08.py runs/vectors-example runs/smoke-e08-v2
# Continue only after 6 training blocks, 192 probes and 32 deployments pass.
python3 experiments/e08.py panel runs/vectors-example runs/panel-e08-v2
.venv-e03/bin/python tests/audit_e08.py runs/vectors-example runs/panel-e08-v2
python3 experiments/report_e08.py runs/panel-e08-v2 runs/panel-e08-v2
```

**E08 v2 failed the sustained-transfer gate.** The learned arm acquired the intended function in all 80 training blocks. Mean queries to first exact prediction on the common tasks moved from 6.0625 to 6.0500 at block four and 6.1125 at block 16. Only two of five orders improved late. Retrieval finished at 5.6750. Retention met its margin, but switching to untrained families cost 0.70 extra queries relative to fresh at the last checkpoint.

Over 128 deployments, learning reduced adaptation visits by 16.1%. Charging training brought total visits to 52.75 million per order versus 34.38 million fresh. No resource reached break-even. The protocol consumes the full observation tape even after exact prediction. With that policy and a fresh baseline with no persistent state, observations and retained bytes cannot favor the library when both arms complete their tapes.

The next useful diagnosis is to compare the full library with a budgeted shortlist chosen from task evidence, using retrieval and an oracle shortlist as controls. Charge selection work and test whether reducing unrelated candidates improves late query cost without sacrificing retention. The pilot does not justify opening locked confirmation.

## E08a single-entry transfer

[Registration](docs/e08a-v1.md) · [Results](reports/e08a-v1.md) · [Task ledger](reports/e08a-tasks.csv)

**E08a failed its gate.** After three observations, the selector keeps the definition with the most consistent bound expressions, breaking ties by age. At block 16 it picked the generating family in 17/80 primary probes. Mean queries fell from 6.0750 at block four to 5.8875 at block 16. Three of five orders improved. Retention passed. Retrieval still led at 5.6750, slightly ahead even of privileged family selection at 5.6875. The oracle knows the family, which need not give the earliest exact prediction.

At block 16 the shortlist required 22.14 million search visits plus 8.21 million screening visits on the 80 primary tasks. The full library needed 17.32 million. Eliminating screening cost alone would leave a search deficit. These are adaptation costs on repeated development tasks. All 720 new assignments consumed 32 responses each.

The next useful test is whether a learned library adds value **after** promoting retrieved bound programs. Hold retrieval order fixed and compare the remaining search with and without learned calls, charging both methods for retrieval. Keep confirmation closed.

Reproduce with the E01 public vectors and the checked-in E08 tables.

```sh
export PYTHONPATH=src
python3 experiments/e08a.py smoke runs/vectors-example runs/smoke-e08a-v1
.venv-e03/bin/python tests/audit_e08a.py runs/vectors-example runs/smoke-e08a-v1
# Continue only after all 24 smoke assignments pass replay.
python3 experiments/e08a.py panel runs/vectors-example runs/panel-e08a-v1
.venv-e03/bin/python tests/audit_e08a.py runs/vectors-example runs/panel-e08a-v1
python3 experiments/report_e08a.py runs/panel-e08a-v1 runs/panel-e08a-v1
```

## E08b learned calls after retrieval

[Registration](docs/e08b-v1.md) · [Results](reports/e08b-v1.md) · [Task ledger](reports/e08b-tasks.csv) · [Lookup ledger](reports/e08b-lookup.csv)

**E08b failed retention.** At block 16 the hybrid averaged 5.5375 queries on the 80 primary probes, ahead of retrieval (5.6750) and retrieval with fixed cores (5.6625). It saved 38.1% of retrieval's expanded adaptation visits. Lookup counts were identical. All three arms solved all 80 tasks. The hybrid beat retrieval in four orders, although only two orders improved within the hybrid from block 4 to 16. On unseen reversal families the hybrid needed 0.60 more queries than retrieval.

Retention rose from 5.85 to 6.25 queries, exceeding the permitted increase of 0.25. All 20 retention probes still finished correctly. An exploratory pairing found identical query counts for retrieval and hybrid on every retention probe at both checkpoints. The same three cases accounted for all eight extra queries. The next diagnostic should cross retrieval memories from blocks 4 and 16 with learned libraries from blocks 4 and 16 to isolate the effect of each on retention and primary savings. Confirmation remains closed.

Reproduce with the E01 public vectors and checked-in E08 tables.

```sh
export PYTHONPATH=src
python3 experiments/e08b.py smoke runs/vectors-example runs/smoke-e08b-v1
.venv-e03/bin/python tests/audit_e08b.py runs/vectors-example runs/smoke-e08b-v1
# Require 256 mining tasks and 24 probes to pass before the panel.
python3 experiments/e08b.py panel runs/vectors-example runs/panel-e08b-v1
.venv-e03/bin/python tests/audit_e08b.py runs/vectors-example runs/panel-e08b-v1
python3 experiments/report_e08b.py runs/panel-e08b-v1 runs/panel-e08b-v1
```

## E08c crossed retrieval and library checkpoints

[Registration](docs/e08c-v1.md) · [Results](reports/e08c-v1.md) · [Probe ledger](reports/e08c-probes.csv) · [Lookup ledger](reports/e08c-lookup.csv)

**Both registered decisions failed.** Expanding retrieval from four to 16 blocks raised retention cost by 0.40 queries with four learned definitions and 0.55 with 16. The strict attribution test required identical changes. Growing the library improved retention by 0.15 queries with early retrieval and had zero mean effect with late retrieval. Across eight slowdown comparisons on five distinct order and family pairs, every late retrieval prediction at the earlier exact endpoint used a newly promoted program that disagreed with the target on 128–448 of 512 inputs.

Freezing retrieval at four blocks with all 16 learned definitions preserved retention (5.70 queries, 20/20 exact). Primary probes required 5.8375 queries and 15.26 million visits, compared with 5.5375 and 11.41 million for the full hybrid. All 80 primary tasks finished correctly in every cell. The earlier E08b failure stands.

The next useful intervention would keep the full memory and limit how many retrieved programs can precede learned calls. Compare the resulting search order with unrestricted retrieval and frozen memory on the same tasks, charging lookup work and retaining the original retention margin. This is a development proposal. Confirmation remains closed.

Use the audited E08b panel directory above as the source for both runs.

```sh
export PYTHONPATH=src
python3 experiments/e08c.py smoke runs/vectors-example runs/panel-e08b-v1 runs/smoke-e08c-v1
.venv-e03/bin/python tests/audit_e08c.py runs/vectors-example runs/panel-e08b-v1 runs/smoke-e08c-v1
# Require 256 archived mining tasks and 16 new probes to pass before the panel.
python3 experiments/e08c.py panel runs/vectors-example runs/panel-e08b-v1 runs/panel-e08c-v1
.venv-e03/bin/python tests/audit_e08c.py runs/vectors-example runs/panel-e08b-v1 runs/panel-e08c-v1
python3 experiments/report_e08c.py runs/panel-e08c-v1 runs/panel-e08c-v1
```

## E08d bounded retrieval priority

[Registration](docs/e08d-v1.md) · [Results](reports/e08d-v1.md) · [Probes](reports/e08d-probes.csv) · [Lookup costs](reports/e08d-lookup.csv)

**Spaced priority failed the combined gate.** The worker retained all 16 blocks of memory and promoted 320 of 1,280 eligible programs at evenly spaced ranks. Deferred programs remained available in ordinary search. Retention averaged 6.00 queries against 5.85 early, within the 0.25 margin. One of the three tasks slowed by the full hybrid returned to its early cost. Two remained slower. Gains on two other tasks helped the average.

On primary tasks spaced priority used 5.925 queries and 16.10 million visits. The full hybrid used 5.5375 and 11.41 million. Spaced required more queries than retrieval alone in all five orders. Promoting the first 320 recovered all three retention regressions but required 6.1125 primary queries. This second policy was a diagnostic control. All 600 assignments finished correctly.

The two fixed policies expose a tradeoff on these development tasks. Before testing another cap, measure whether the observations available at decision time distinguish cases helped by retrieval from those hurt by it. Compare with a privileged per-task choice to quantify the remaining opportunity, and account for any extra search. Confirmation stays closed.

Use the audited E08b panel as the archive for both runs.

```sh
export PYTHONPATH=src
python3 experiments/e08d.py smoke runs/vectors-example runs/panel-e08b-v1 runs/smoke-e08d-v1
.venv-e03/bin/python tests/audit_e08d.py runs/vectors-example runs/panel-e08b-v1 runs/smoke-e08d-v1
# Continue only after replay verifies 256 mining tasks and 20 probes.
python3 experiments/e08d.py panel runs/vectors-example runs/panel-e08b-v1 runs/panel-e08d-v1
.venv-e03/bin/python tests/audit_e08d.py runs/vectors-example runs/panel-e08b-v1 runs/panel-e08d-v1
python3 experiments/report_e08d.py runs/panel-e08d-v1 runs/panel-e08d-v1
```

## E08e early evidence for retrieval priority

[Registration](docs/e08e-v1.md) · [Results](reports/e08e-v1.md) · [Decision ledger](reports/e08e-decisions.csv)

**Both tests failed.** After four responses the selector chose full priority when exactly one of the 960 additional programs matched the observed first coordinate. On the 22 primary probes where the delayed branches differed, the selector chose the lower query cost 12 times. It averaged 5.70 queries against 5.55 for delayed full. Retention averaged 6.15, above the 6.10 limit. Every chosen branch finished correctly.

Even fitting the best branch per exact match count across the 120 public probes tied always choosing delayed full on total queries. A privileged choice per task reached 5.475 primary queries. An exploratory calculation found that even taking the cheaper search on every primary task would exceed full by 334,093 visits after paying for the separate screen.

This closes the case for tuning this count rule on these tapes. The next useful test is whether disagreement among candidates already evaluated during search can guide a more informative next query. Compare with identical fixed tapes and charge all candidate reads and scoring work. This proposal leaves confirmation closed.

Use audited E08b and E08d panel directories as archives. The selector receives only four input and first-output pairs and the extra candidate ranks. The auditor reconstructs both archived search paths.

```sh
export PYTHONPATH=src
python3 experiments/e08e.py smoke runs/vectors-example runs/panel-e08b-v1 runs/panel-e08d-v1 runs/smoke-e08e-v1
.venv-e03/bin/python tests/audit_e08e.py runs/vectors-example runs/panel-e08b-v1 runs/panel-e08d-v1 runs/smoke-e08e-v1
# Continue only after 4 decisions and 8 branch traces pass.
python3 experiments/e08e.py panel runs/vectors-example runs/panel-e08b-v1 runs/panel-e08d-v1 runs/panel-e08e-v1
.venv-e03/bin/python tests/audit_e08e.py runs/vectors-example runs/panel-e08b-v1 runs/panel-e08d-v1 runs/panel-e08e-v1
python3 experiments/report_e08e.py runs/panel-e08e-v1 runs/panel-e08e-v1
```

## E08f one active query

[Registration](docs/e08f-v1.md) · [Results](reports/e08f-v1.md) · [Decisions](reports/e08f-decisions.csv) · [Searches](reports/e08f-searches.csv) · [Shared lookup](reports/e08f-lookup.csv)

**Both tests failed.** After three observations the hybrid checked up to 128 more candidates per output and chose the fourth input by pairwise disagreement. At block 16 active and fixed each averaged 5.5375 queries on 80 primary probes. Uniform choice averaged 5.4453 across the eight possible moves. Picking the best move in hindsight would have averaged 4.175. Active retention improved against fixed at block 16 but rose from 4.80 to 5.20 queries across active checkpoints, exceeding the 0.25 margin.

An exploratory check found identical scores for all eight inputs on 35 primary probes. Active also trailed uniform on the remaining 45. Even a perfect choice for minimizing search visits could save only 11,106 visits on these full tapes. Selection cost 216,529 visits.

The next useful question is whether an observable stopping rule can convert earlier correct predictions into fewer responses and less work without sacrificing final accuracy. Compare against the existing full tapes and keep private exactness checks outside the learner. This is a development proposal. Confirmation remains closed.

Use the audited E08b panel archive for both runs.

```sh
export PYTHONPATH=src
python3 experiments/e08f.py smoke runs/vectors-example runs/panel-e08b-v1 runs/smoke-e08f-v1
.venv-e03/bin/python tests/audit_e08f.py runs/vectors-example runs/panel-e08b-v1 runs/smoke-e08f-v1
# Require replay of 256 mining tasks, 8 decisions and 64 searches before the panel.
python3 experiments/e08f.py panel runs/vectors-example runs/panel-e08b-v1 runs/panel-e08f-v1
.venv-e03/bin/python tests/audit_e08f.py runs/vectors-example runs/panel-e08b-v1 runs/panel-e08f-v1
python3 experiments/report_e08f.py runs/panel-e08f-v1 runs/panel-e08f-v1
```
