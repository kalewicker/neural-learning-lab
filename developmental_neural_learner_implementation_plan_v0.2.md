# Developmental Neural Learner (DNL)
## Implementation and experimental research plan

**Version 0.2 · 2026-12-12 · Proposed protocol**

Phase I tests discovery, reuse and cumulative development in the finite laboratory. Confirmation precedes graph worlds. This document specifies the target system. See README.md for implemented scope. Experiment numbers supersede v0.1.

> Research question: Can a small, randomly initialized neural system progressively reduce the cost of acquiring new capabilities by accumulating reusable causal models, executable abstractions, and learned search strategies?

## 0. Executive summary

Build a continuously learning agent in a procedurally generated universe of composable mechanisms. The agent acquires experience by actively choosing interventions, learns a relational model of the environment, discovers programs that explain observations, consolidates recurring subprograms into a library, and uses its accumulated knowledge to tackle unfamiliar systems. The architecture is explicitly engineered; the contents of its knowledge, the learned parameters, the discovered abstractions, and the subsequent choice of experiments are not supplied by a teacher.

The first milestone is not AGI, open-ended evolution, language acquisition, or a rich simulated ecology. It is a reproducible demonstration of **cumulative, resource-efficient learning on held-out tasks**. Establish this in a small deterministic world before adding harder environments, neural imagination, or autonomous curricula. A system that solves more tasks only because it searches more programs, stores more examples, or receives an easier curriculum has not demonstrated the central hypothesis.

Recommended implementation: Python, PyTorch, NumPy, and a small typed program interpreter. Use CPU execution first and optional Apple Metal Performance Shaders (MPS) for batched neural training. Target a 100k–1M parameter learner; do not introduce a C++ engine, native GPU kernels, distributed execution, or evolving network topology until profiling or an experimental result justifies it. A symbolic search engine is useful even without a neural model and is a required baseline, not a competing project.

### Research outputs

1. A reproducible benchmark for active, cumulative acquisition of compositional skills.
2. A modular learner with separate experience, inference, search, abstraction, planning, and evaluation interfaces.
3. A versioned corpus of discovered programs and their provenance, without exposing hidden task solutions to the learner.
4. Evidence for or against each proposed mechanism under equal observation and compute budgets.
5. A report identifying the principal bottleneck: observation efficiency, hypothesis search, representation, consolidation, planning, or transfer.

## 1. Hypotheses, definitions, and stopping conditions

| ID | Hypothesis | Primary comparison | Failure interpretation |
|---|---|---|---|
| H1 | Active experiments reduce external observations needed for rule identification. | Active vs random/passive acquisition, same hypothesis class and budgets | Information estimates may be poor, or interventions may not distinguish rules. |
| H2 | Learned dynamics support useful planning from limited experience. | Learned model + planning vs model-free or direct goal policy | Model errors or planning costs dominate. |
| H3 | Discovered executable abstractions reduce later search cost and external sample demand. | Learned library vs fixed primitive library, both with neural guidance | Abstractions do not transfer or search grows faster than reuse benefits. |
| H4 | Neural guidance amortizes previous symbolic search. | Guided vs unguided search, same library, identical verifier | Guidance overhead or distribution shift erases benefit. |
| H5a | Prior experience reduces acquisition cost. | Relevant vs fresh, retrieval and matched unrelated experience | No demonstrated forward transfer |
| H5b | Gains continue after initial training. | Paired early and late changes on common probes | Initial gains may plateau or reverse |
| H5c | A learned abstraction helps discover a second transferable abstraction. | Randomized access during discovery and downstream removal in E07 | Direct reuse or other learning may explain gains |

| H6 | Combining mechanisms yields net resource-efficient gains. | Full system vs strongest simpler baseline | Complexity of the architecture is unjustified. |

**External observation:** one new environment transition or query response containing information about a hidden rule or state. The initial observation and any resets that reveal new information count. A batch is charged by the number of independent responses, not by API calls. Repeated observations from a cache are not new external observations but still incur computation and memory cost. Count actual query cost separately if later experiments have heterogeneous sensors.

**Internal experience:** a generated training example, model rollout, hypothetical transition, or program execution using already acquired information. It does not increase the external observation count, but must be counted in its own ledger. A synthetic sample generated from the ground-truth hidden task program is external supervision and prohibited in ordinary learner runs.

**Skill:** a capability verified on previously unseen instances of a task family. **Abstraction:** a reusable executable expression, parameterized subprogram, or operator that reduces the cost of representing or solving multiple tasks. A renamed primitive is not a new abstraction. **Forward transfer:** earlier learning improves subsequent learning on held-out tasks compared with matched fresh or irrelevant-experience controls. **Open-ended learning:** indefinite extension of capabilities is an aspiration, not something a finite benchmark can establish.

### Primary endpoint and decision rule

For Stage 1, freeze one deterministic prediction for every public input at zero and after **each** response, after charged updates and before another action. Compare the complete predicted vector table to the private table. The primary cost T is first exact agreement on all 512 vectors. Freeze tie breaking, abstentions (wrong), checkpoint compute and fallback predictions. Also report last-checkpoint exact success, losses of exactness, first sustained agreement through the cap, and time to a unique consistent behavior under complete enumeration. A lucky correct prediction need not identify a rule uniquely. Neither metric identifies generating syntax.

Use a common query cap B below domain exhaustion (pilot 32, extend on development if justified). Score each registered task at T if attained within all limits and B otherwise. Keep successes at B distinguishable from failures. Report the mean capped cost, fractions solved by each budget, first 90% full-vector accuracy, full and unqueried accuracy curves and normalized trapezoidal area over 0…B. The unqueried set varies by policy. Mark it undefined when empty. Count zero-shot agreement at zero. Keep acquisition running without evaluator feedback. Freeze the last available prediction on a resource stop. If a response cannot be processed within compute limits, charge it and retain the prior prediction.

Record observation, compute and memory exhaustion, incorrect confident stops, infrastructure failures and unstarted cells separately. Preserve every assigned cell. Resource failures before success receive B, never independent censoring. Missing or corrupt infrastructure records invalidate confirmation, with worst-case B sensitivity reported separately. No outcome-dependent retries, exclusions or threshold changes. A replacement requires a new registration and an archived failure record.

For later control worlds use a fixed private 100-instance bank, 90% goal success and checkpoints 0, 10, 30, 100, 300, 1,000 (optionally 3,000 and 10,000 on hard tiers). Isolate evaluation forks. Use first measured attainment and report interval resolution.

### Confirmatory inference

Before opening E09, freeze a single hypothesis, contender, development-selected comparator, population and weighting, cap vector, primary endpoint, directional contrast, sample size, seed list, manifests, exclusions, stopping and analysis code. Default primary question is H5c, the effect of M1 availability during B on capped C acquisition cost under matched resources in E07. If a different question is selected on development, name it explicitly and narrow the claim. All other comparisons are exploratory unless separately registered.

Estimate 1 − mean(contender cost)/mean(comparator cost) on paired tasks, with absolute differences too. If the denominator is zero, report the relative effect as undefined and withhold a relative pass. Use 10,000 paired bootstrap replicates with frozen RNG, recomputing the statistic. For a fixed bank resample independent training runs and restrict inference to that bank. For population claims independently resample training runs and motif families, then tasks nested in families, preserving all paired conditions and repeated checkpoints. Validate interval coverage by development simulation including saturation and clustered outcomes. Increase independent families as well as seeds when required. If underpowered, report exploratory estimates only.

A two-sided 95% lower bound above zero supports improvement. For practical success require that bound above a predeclared minimum (proposed 10%), a point estimate of at least 25%, and the paired lower 95% bound on final success difference above −5 percentage points. Predeclare retention margins too. Require all gates jointly. Report separate time and operation sensitivity analyses. A mechanism claim additionally requires the corresponding intervention checks in §12.

A development round is a frozen comparison on the same dev panel with a declared tuning allowance (default at most five configurations per arm). After three unsuccessful rounds stop adding complexity and diagnose. Preserve failed configurations and bug reports. Confirmation has no tuning rounds.

## 2. Architecture and trust boundaries

```mermaid
flowchart TD
    E[Procedural world: private rules] -->|charged observations| A[Agent API]
    A --> B[Experience and episodic memory]
    B --> W[Relational neural dynamics ensemble]
    B --> S[Typed hypothesis search]
    L[Versioned abstraction library] --> S
    N[Neural search guide] --> S
    S -->|verified candidates| H[Hypothesis belief store]
    H --> X[Active query selector]
    W --> X
    X -->|interventions| A
    W --> I[Uncertainty-gated imagination]
    H --> I
    I --> P[Bounded goal planner]
    P -->|actions| A
    S --> C[Consolidation and library induction]
    C --> L
    C --> N
    B --> C
    A --> M[Resource and event ledger]
    S --> M
    I --> M
    C --> M
    M --> R[Offline evaluation and reports]
```

The simulator and evaluator are trusted experimental infrastructure. The agent receives only the declared public observation, legal actions, and task goal when applicable. It never sees the generator seed, rule AST, true transition function, evaluator score, reserved test data, or hidden simulator state. In research runs use process isolation (separate simulator/evaluator processes with narrow serialized APIs); an in-process simulator is acceptable only for unit tests. The process separation prevents accidental coupling, not hostile-code containment. The DSL is interpreted with no filesystem, network, Python `eval`, or arbitrary code execution.

All modules accept a `Budget` and an event sink. Components may propose actions, but one controller owns scheduling, simulator access, and budgets. Do not permit silent calls to the ground-truth simulator from planners, library induction, or synthetic data generation.

### Core interfaces (Python-oriented pseudocode)

```python
@dataclass(frozen=True)
class Observation:
    nodes: tuple[NodeObs, ...]     # opaque local IDs + visible attributes
    edges: tuple[EdgeObs, ...]     # typed or untyped per benchmark
    global_features: tuple[int, ...]
    legal_actions: tuple[Action, ...]

@dataclass(frozen=True)
class Transition:
    before: Observation
    action: Action
    after: Observation
    reward: float | None
    done: bool
    episode_id: str
    source: Literal['real', 'imagined', 'hypothesis_generated']
    model_version: str | None = None

class WorldAPI(Protocol):
    def reset(self, reset_request: ResetRequest) -> Observation: ...
    def step(self, action: Action) -> Transition: ...

class WorldModel(Protocol):
    def fit(self, real_batch, budget) -> TrainStats: ...
    def predict(self, obs, action) -> PredictiveDistribution: ...

class Synthesizer(Protocol):
    def infer(self, evidence, library, guide, budget) -> list[Hypothesis]: ...

class QueryPolicy(Protocol):
    def choose(self, obs, beliefs, model, budget) -> Action: ...

class LibraryLearner(Protocol):
    def propose(self, solved_tasks, library, budget) -> list[MacroProposal]: ...

class Planner(Protocol):
    def plan(self, obs, goal, model, beliefs, budget) -> list[Action]: ...
```

Types are intentionally illustrative; implement immutable validated wire schemas first. `reset` has explicit semantics and is charged if it returns new information. Public legal actions may disclose visible affordances but must not depend on hidden rules in the initial world. Task IDs in the learner are random episode-local tokens, never names such as `xor_chain_depth4`.

## 3. Environment: the mechanism universe

### 3.1 Design rationale

Use discrete relational states, not pixels or realistic physics. A world is a finite set of objects with properties and connections. Mechanisms transform objects, and the transformations can be composed in arbitrarily deep (but experimentally bounded) networks. This provides an extensible semantic substrate without paying the cost of evolving life or learning vision first.

Separate two modes:

- **Discovery mode:** infer an unknown deterministic transformation using chosen inputs. The agent receives output observations but no target labels for the hidden mechanism itself. A public, rule-independent action set permits changing inputs.
- **Control mode:** manipulate a mechanism graph to reach a public goal. Each physical action costs one transition. The agent must learn the hidden dynamics as needed; planning rollouts may use only learned models or hypotheses.

Later modes introduce construction of new mechanisms and autonomous generation of tasks. Do not combine all modes in the MVP.

### 3.2 Stage 1: finite transformation laboratory (MVP)

An episode samples a hidden typed program `f: Vec3[Z8] -> Vec3[Z8]`, where `Z8` means integers modulo 8. There are 512 possible input vectors, enough for exhaustive evaluation by the private evaluator but small enough for cheap search and testing. The agent can choose any input vector as an intervention and observe `f(x)`. The initial visible graph contains three labeled input ports and three output ports, with no hidden circuit topology. Each query sets all three input ports and returns all three output values; the entire vector response counts as one observation (also log six input/output scalar slots, and three output symbols). Same observation definition for all variants.

Public primitive grammar (version 1):

| Type | Expressions |
|---|---|
| Scalar `S` | `x0`, `x1`, `x2`, constants `0..7`, `add(S,S)`, `sub(S,S)`, `xor(S,S)`, `rotl1(S)` |
| Boolean `B` | `eq(S,S)`, `lt(S,S)`, `not(B)`, `and(B,B)` |
| Scalar conditional | `if(B,S,S)` |
| Vector `V` | `pack(S,S,S)`, `permute(V,p)` for six public permutations |

All scalar arithmetic has specified 3-bit semantics. `rotl1` is a one-bit cyclic left rotation of a 3-bit word, not a vector rotation. No undefined arithmetic, unbounded recursion, side effects, or hidden primitives. Initially disable conditionals and vector permutation, enabling them in subsequent stages. `pack` is the top-level vector constructor; the synthesizer may solve the three output coordinates jointly or independently with joint verification. Use `let` only when implementing explicit macro sharing; charge definitions and calls.

**Example private task:** `f(x) = pack(add(x0,x1), xor(x1,x2), rotl1(x0))`. Observations might be `(1,2,3) -> (3,1,2)` and `(7,0,4) -> (7,4,7)`. The learner knows the primitive semantics but not which composition generated the outputs. The private evaluator knows the complete mapping.

Generation: sample well-typed ASTs at depth 1–4, with a configurable maximum of 12 scalar-expression nodes per output in later Stage 1 tiers. Start at depth 1–2 and increase only after the enumerator is stable. Compute the complete truth table for generation-time deduplication. Reject constant/identity tasks in higher tiers, duplicates, and tasks whose effective complexity lies outside the intended bucket. Use exact truth-table hash, canonical syntax hash, and minimal expression size where exhaustive search can certify it. If minimal size is unknown, report it as an estimate, not ground truth.

Data splits: disjoint functional truth tables, canonical syntax, and composition templates where possible. Reserve entire operator-composition motifs for transfer tests (e.g., `xor` after addition absent from training while each is present separately), not just new random seeds. Hold out a separate extrapolation tier with longer programs. For zero-shot evaluation use frozen learners with no new task responses; few-shot evaluation permits budgeted queries. Never fit on evaluator inputs unless the agent independently chooses the same legal query; separately report accuracy on inputs not queried. At full enumeration of the input domain, generalization within it becomes meaningless; require structural transfer to held-out functions and report saturation.

### Benchmark characterization

Separate matched grammar, unseen composition, and representation shift. For the last, use private composite operations expressible in public primitives, with no named equivalent supplied. Later add an explicitly out-of-class stratum. Report strata separately. At zero observations the public state is identical across tasks, so measure prior predictive performance only.

For every task record minimum certified or estimated representation cost, reference expansions, queries to identification, remaining behavior count after fixed support, motif novelty and potential macro savings. Compute behavioral distance as the fraction of 512 inputs with differing vector outputs. Bucket nearest training distances (including 1/512), reject exact duplicates, declare near-duplicate exclusions before generation and audit equivalent alternate expressions where feasible. Match difficulty across experimental arms using these pre-treatment descriptors. Never condition inclusion on a contender's success.

### 3.3 Stage 2: interacting mechanism graphs

- Nodes: opaque ID, type from a small public vocabulary (`register`, `switch`, `port`), visible scalar state in Z8, Boolean flag.
- Edges: directed dependency links with typed ports. Connectivity is visible in one tier and hidden in another. Hidden node mechanisms are sampled from the public DSL.
- Actions: `set(node, value)`, `toggle(node)`, `tick`, and `observe(node)` in the partially observable tier. Invalid actions are excluded by public structural legality only.
- Dynamics: synchronous double-buffered update; at time t each node computes its next state from prior states of incoming neighbors and local state. `set`/`toggle` changes the designated state before the synchronous update in the initial version; exactly specify this in tests. `tick` only advances time. No asynchronous updates until the deterministic implementation is validated.
- Size: 4–8 nodes for training, 9–16 for extrapolation. At most 3 incoming edges per node initially. DAGs first, feedback loops later. Randomize node ordering to prevent positional shortcuts.
- Goals: public target values on selected visible nodes, verified within 5–20 actions. Use bounded oracle search during generation to reject unsolvable goals; oracle traces are never given to the learner.

Example: two source registers feed a hidden adder, which feeds a hidden rotator. A switch changes an input. The learner experiments to determine causal dependencies, then seeks a target output. For hidden-edge experiments, supply a public candidate adjacency mask (initially all legal pairs) and require learned edge inference; do not secretly expose actual edges in the neural input.

### 3.4 Stage 3+: richer worlds

| Stage | Extension | Required capability |
|---|---|---|
| 3 | Hidden state, noise, partial observations, context switches | Belief tracking, uncertainty, nonstationarity handling |
| 4 | Composable mechanisms with shared subprogram motifs | Library induction and transfer |
| 5 | Build/connect modules under a material and action budget | Tool construction and long-horizon planning |
| 6 | Executable programs as world objects; bounded loops and conditionals | Algorithmic reasoning and reusable operators |
| 7 | Held-out domain families (graphs, lists, small grid dynamics) | Cross-domain abstraction and representation transfer |
| 8 | Agent proposes new tasks in the public DSL | Curriculum generation and sustained development |

For cross-domain tasks, add typed public primitives for lists/graphs using controlled version changes. Compare transfer in a shared grammar against transfer after expanding the grammar, with the expansion identical for all variants. Do not claim unconstrained intelligence from generalization within a fixed DSL.

## 4. Relational neural world model

### 4.1 Initial model and training

Stage 1 requires no GNN: use a conditional MLP trained on each active task's evidence, optionally initialized with parameters learned from prior tasks. Encode inputs as three 8-way one-hots and outputs as three categorical distributions. An optional set encoder summarizes observed `(input, output)` pairs for a context-conditioned predictor; implement after the simple online MLP. A set encoder has no task-ID input. For fair cold-start comparisons, reset the online optimizer and any task-local state at task boundaries unless the variant explicitly retains it.

Stage 2 introduces a message-passing model with 64-dimensional embeddings, 3 message-passing rounds, 3-layer MLP message and update networks, residual connections, layer normalization, and a categorical output head. Each message includes sender/receiver embeddings, edge/port type, and the action embedding. Aggregate messages by sum; mask padded nodes and noncandidate edges. Use a graph-level context vector from pooled support transitions. Initial hidden-edge variant uses soft edge gates over candidate pairs, with sparsity regularization and intervention-based evaluation. Keep neural causal inference claims limited to what observations and intervention coverage identify.

Use 3 independently initialized ensemble members for epistemic disagreement (report per-member and total parameter counts); start with one for debugging. Aim for ~100k–300k parameters per member and <1M total for the default architecture; count actual parameters in the run manifest. Use small categorical cross-entropy losses:

```text
L_real = mean(CE(predicted_next_node_values, observed_next_node_values))
       + 0.2 * CE(predicted_flags, observed_flags)      # if present
       + 0.1 * BCE(predicted_done, observed_done)      # if present
```

Do not train on the hidden ground-truth rule AST or true adjacency unless running an explicitly privileged oracle diagnostic. `reward` loss is optional; goal satisfaction is computable from public state when fully observed. For partial observations, introduce recurrent belief state and sequence replay; avoid pretending a hidden-state environment is Markov from one observation.

Default hyperparameters (pilot, not optimized): AdamW, learning rate 3e-4, weight decay 1e-4, batch size 32 or 64, gradient norm clip 1.0, 1–4 minibatch updates per real transition averaged over a training block, 10% task-local validation withheld from optimization when enough evidence exists. In extremely low-data tasks use prequential error (predict before learning from a new response) rather than wasting observations on a validation split. Select hyperparameters on development tasks only. Log calibration (negative log likelihood, Brier score, reliability bins), prediction accuracy, and multi-step rollout error.

### 4.2 Model uncertainty

For a categorical variable, ensemble disagreement is `H(mean(p_i)) - mean(H(p_i))`, where entropy is in bits. This approximates epistemic uncertainty, not exact Bayesian information gain. Aggregate per-node terms as a heuristic rather than assuming full joint independence. In deterministic worlds, aleatoric uncertainty should shrink as evidence improves; noise tiers require a distinction between unpredictability and ignorance. Validate uncertainty against error on a development set. A confidently wrong ensemble is a known failure mode.

## 5. Symbolic hypothesis engine

### 5.1 Implementation order

1. Implement immutable typed ASTs, evaluator, stable serialization and canonical hashes. Define all primitive semantics with exhaustive small-domain tests.
2. Implement bottom-up type-directed enumeration by expression cost. Simplify commutative operators with sorted children; fold constants and identities only when equivalence is proven under 3-bit semantics.
3. Use observational signatures (outputs over current support inputs) to prioritize equivalent candidates. Do not permanently discard distinct ASTs merely because they agree on currently observed inputs: they may diverge under future interventions. Keep top-K distinct candidates per signature, track truncation, and re-enumerate or recover on new evidence. Exhaustive truth-table equivalence is permitted for *candidate expressions* in the public DSL; it does not query the hidden rule.
4. Add vectorized evaluation using NumPy and cache candidate behavior on the 512 public inputs if memory permits. A predicted candidate output is internal computation, not an observation.
5. Add a neural-prior-guided priority queue/beam. Use hard limits on generated ASTs, primitive evaluations, wall time and bytes. Always retain an unguided fraction of search to recover from incorrect priors.

For exact reference inference use a uniform prior over distinct behaviors. Compare to a syntax prior by summing mass across equivalent programs. Record the prior and quantify truncation separately. For deterministic support data D, discard candidates contradicted by evidence. Assign remaining candidate weights proportional to `exp(-lambda * description_cost + alpha * guide_logprob)`. Start with lambda=0.5, alpha=0 for the unguided baseline; guide weight tuned on dev only. Normalize weights over retained candidates and log effective sample size. This is an approximate posterior on a truncated set, not a calibrated probability over all possible programs. In noise tiers replace exact filtering with a specified likelihood model.

**Default bounds:** 20,000 candidate AST expansions per task in smoke tests; 100,000–300,000 in main pilots, 128–256 retained hypotheses, 2–8 candidates per observational signature initially, 32 MB per task-local search cache. Cap interpreter work separately from AST count. A run that exhausts its bound records `SEARCH_LIMIT`, not `NO_SOLUTION`. If the true behavior is outside the grammar, use `OUT_OF_CLASS` only in oracle diagnostics; the learner may simply report unresolved evidence.

### 5.2 Hypothesis prediction and disagreement

For retained hypotheses `h` and query `x`, compute `p(y|x,D) = sum_h w_h * 1[h(x)=y]`. Group by full vector output. The expected information gain about a deterministic hypothesis is the entropy of the predicted output. In noisy settings subtract expected conditional output entropy. When candidates all agree or no consistent program remains, switch to neural uncertainty or random coverage; don't claim certainty. Store contradictory samples, invalidate stale belief caches, and resume bounded search. Never fabricate observations to fill gaps.

For Stage 2, infer individual local mechanisms when inputs and targets are observed. If hidden edges are introduced, explicitly include candidate neighbor subsets in hypotheses and cap in-degree. Compare symbolic local inference to the GNN before attempting hybrid joint inference. In partially observable tasks, use symbolic inference only over observable implications or bounded latent-state hypotheses.

## 6. Active experimentation

In the MVP enumerate all 512 legal input vectors, or a deterministic 128-query subset for cost-controlled experiments. Avoid previously queried inputs unless noise makes replication useful. Select actions that maximize weighted hypothesis disagreement, optionally blended with neural ensemble disagreement. Uniform random queries and fixed lexicographic/passive streams are baseline policies.

```python
for x in legal_unqueried_inputs:
    h_sym = entropy(weighted_candidate_outputs(x))
    h_nn = ensemble_disagreement(x)
    score[x] = beta * normalize(h_sym) + (1-beta) * normalize(h_nn)
# 10% coverage exploration; seeded random tie breaking
x = choose_with_random_floor(score, epsilon=0.10)
y = world.query(x)             # one charged external response
beliefs.update(x, y)
```

Start with symbolic-only information gain (`beta=1`) and evaluate neural-only, hybrid and random policies separately. Normalize by theoretical entropy bounds or a fixed dev calibration; do not compare raw quantities in incompatible units. Query scoring charges every candidate interpretation and neural forward pass. In graph worlds use a bounded look-ahead horizon (1 initially, 3 later), information gain per action cost, and optional goal utility. Compare task learning in discovery mode before mixing intrinsic information rewards with extrinsic control rewards.

## 7. Abstraction discovery and consolidation

### 7.1 Library design

A macro is a typed, immutable, executable AST fragment with parameters. Its ID is a content hash of the canonical definition and dependency IDs. Store: signature, body, dependency graph, creation task IDs, observed reuse, description cost, verification result, usage counts, version, and retirement status. A macro may call earlier macros only; this forms a DAG and prevents recursive blowups. Initial cap 32 macros, later 128. Enforce max arity 3 and max expansion depth 8. Primitive definitions never change.

Example: repeated `xor(rotl1(a), b)` becomes `m17(a,b)`. It is discovered by compression across solved hypotheses, not given by the generator. Macro names are opaque. Their definitions are available to the neural guide; hidden generator programs are not.

### 7.2 Wake–consolidate–practice cycle

- **Wake:** solve a block of 16–32 training tasks using charged observations, retaining several high-posterior consistent programs. Candidate solutions are provisional; no private evaluator validates them for the learner.
- **Consolidate:** mine recurring subtrees and bounded anti-unifications (replace differing typed leaves by arguments). Rank candidate fragments by compression across tasks, including macro definition, parameter binding, calls and dependency costs. Use at least three distinct training tasks; support from near-duplicate tasks does not count as independent evidence.
- **Validate:** verify exact equivalence of each proposed AST rewrite by exhaustive public scalar inputs in the MVP or randomized plus property tests later. This verifies the refactoring, not the truth of the inferred environmental rule. Use an internal selection partition of observed training tasks excluded from mining and disjoint from research dev and test to test actual search cost. Commit only if positive compression and nonnegative development search utility under fixed budgets.
- **Practice:** sample public grammar programs using current library priors, execute them internally to create synthetic input/output problems, and train the recognition/search guide to predict productions. Mix synthetic tasks with replay of solved evidence. Generated examples are tagged and counted; never access hidden task programs or test results.

Description-cost example (use a fixed prefix code or explicit bit accounting):

```text
net_gain(m) = sum_i [L(old_program_i) - L(rewritten_program_i)]
              - L(definition(m)) - L(library_overhead(m))
```

Approximate costs in token units are acceptable for initial debugging, but confirmatory results use a declared code length including arity/types and dictionary storage. Count expanded interpreter work separately. Compression of wrong inferred programs is not progress; inspect posterior ambiguity and validate transfer on independent tasks offline. Consider library rollback if held-out development utility deteriorates. Retire macros from future search without deleting older versions needed by stored programs.

### 7.3 Neural search guide

Implement a permutation-invariant support-set encoder: map each `(x,y)` pair to a 64-dimensional embedding via MLP; mean/max pool; concatenate a typed hole/context embedding; predict a distribution over legal productions. Teacher targets come only from learner-discovered hypotheses and internally generated programs. Weight ambiguous targets by approximate posterior rather than treating one solution as uniquely correct. Use masked cross-entropy, a 5–10% unguided exploration mixture, and no gradient from test scores. New macro embeddings can be initialized from their AST definitions; initially rebuild the production head with preserved old weights and new randomly initialized rows. Log head expansion and optimizer resets. Compare guide with fixed library versus guide with learned library to isolate effects.

## 8. Imagination and control

Do not add imagination to Stage 1 merely to generate more examples of known mappings. Its practical role begins when real actions have temporal consequences. Use learned neural dynamics or posterior-sampled symbolic mechanisms to predict futures; a rollout is always marked `imagined` and linked to the originating real observation and model version.

Start with receding-horizon beam search (beam 16, horizon 3, top 8 actions) over a public goal-distance function. Score trajectories by predicted goal progress minus action cost and uncertainty penalty. Replan after each actual action. Compare against random, greedy one-step, model-free policy and a private oracle upper bound. The oracle is never a training signal. For stochastic models propagate multiple samples or ensemble members, not only modal states.

Imagination controls:

- Begin with horizon 1; extend to 3–5 only if held-out real rollout error remains within a predeclared dev threshold.
- Reject imagined trajectories with uncertainty above a calibrated development threshold (initial candidate: 0.1 normalized disagreement), invalid states, or disagreement between neural and symbolic predictors where both exist.
- Use imagined examples to improve planner/policy or recognition model; **do not train the dynamics predictor on its own unverified outputs as if they were ground truth**.
- Default synthetic-to-real policy training ratio 1:1, test 0, 1, 4 and 16. Count each imagined step and all candidate rollouts, including rejected ones.
- Use real transitions exclusively for model calibration and correction; log error accumulation by horizon.

Only after beam search is useful consider actor–critic training on imagined rollouts. A full Dreamer implementation is deliberately out of scope for the MVP.

## 9. Continual learning and the developmental controller

### 9.1 State and memory

Maintain three distinct memory systems:

| Store | Contents | Initial bound | Retention policy |
|---|---|---:|---|
| Task-local evidence | Charged input/output pairs and transitions | 512 unique queries in Stage 1 | Preserve within task; archive immutable log |
| Episodic replay | Stratified real transitions, solved-task support sets | 20,000 transitions | Reservoir by family and difficulty; preserve rare counterexamples |
| Semantic library | Typed macros, candidate hypotheses, learned model parameters | 32 macros initially, 128 later | Versioned commit/retire, usage and utility tracking |

The offline logs may retain all observations for audit but are not accessible to the agent unless deliberately replayed under the memory policy. Track resident memory, serialized knowledge size, and replay accesses. A memory-only baseline uses nearest-neighbor retrieval or retrieval of previous candidate programs without inventing macros. A joint-training oracle receives all previous real data, within the same compute budget, to estimate the cost of continual consolidation; do not interpret it as a biologically plausible learner.

Prevent forgetting initially with stratified experience replay and explicit task-local adapters/context. Test 0%, 10%, 25% and 50% replay fractions (count replay compute). Freeze stable primitive semantics; never let new knowledge overwrite the meaning of older code. Later test distillation or regularization only if replay fails. Maintain a reserved retention battery evaluated at fixed intervals, invisibly to the learner. Measure new task acquisition and retention separately.

### 9.2 Controller loop

```python
for block in public_curriculum:
    for task_token in block:
        state = begin_task(task_token, persistent_knowledge)
        snapshot_prediction(state, budget)
        while not budget.exhausted() and not state.public_stop_condition():
            action = query_policy.choose(state, budget) if discovery_mode else planner.choose(state, budget)
            result = charged_world_step(action, budget)
            state.record(result)
            update_enabled_models_and_beliefs(state, library, guide, budget)
            snapshot_prediction(state, budget)  # includes final affordable update
            if stage >= 2 and imagination_enabled:
                practice_on_gated_rollouts(state, budget)
            checkpoint_if_due(state, budget)
        archive_learner_beliefs(state)
    if library_learning_enabled:
        candidates = discover_macros(learner_beliefs, budget)
        library = commit_validated_macros(candidates, library, budget)
    if guide_learning_enabled:
        train_guide(replay, internal_program_samples, library, budget)
    checkpoint_persistent_state()
    # Offline evaluation uses a separate frozen clone; results are unavailable here.
```

A task stops when its public action goal is reached, its budget is exhausted, or its own posterior-based stopping heuristic triggers (e.g. all retained hypotheses agree on unqueried inputs). Do not stop acquisition based on hidden evaluation scores. For acquisition curves, use fixed-budget snapshots of runs with early-stop disabled, or carry forward the early-stopped learner without further acquisition and report that policy explicitly. Use independent evaluation forks so probing never advances the training state.

### 9.3 Curriculum

Initially generate a fixed schedule: 16 blocks of 16 tasks, balanced by difficulty and family, with 32 independent dev tasks and 64 locked test tasks. Every training variant receives the identical sequence and public instruction. The 64 test tasks are never used for consolidation, selection, or hyperparameter tuning. For transfer, fork each training checkpoint and adapt independently to the same test tasks; discard the fork afterward. The fixed test bank may be reused for final offline curves but not repeatedly inspected to redesign the experiment.

Stage 8, after fixed curricula succeed, introduces teacher-free task selection: sample legal programs from the public grammar and existing library, propose challenges whose estimated solvability is intermediate, and train toward them. Evaluate new abilities against an independent evaluator-generated challenge suite, not the tasks the agent chose itself. Track difficulty, solution novelty, coverage, and rejected proposals. Compare to a fixed curriculum and randomized curriculum under equal resources. Avoid optimizing novelty alone: random inscrutable programs are easy to generate but unhelpful.

## 10. Engineering layout

```text
dnl/
  pyproject.toml
  README.md
  configs/
    base.yaml
    environments/{transform,graph,constructive}.yaml
    variants/{A,B,C,D,E,F}.yaml
    experiments/{e00,e01,e02,e03,e04,e05,e06,e07,e08,e09}.yaml
  src/dnl/
    core/          # schemas, seeds, budget, event log, clock
    dsl/           # types, AST, interpreter, canonicalization, costs
    envs/          # public clients and action schemas
    private_env/   # server, task generator, hidden task data; not imported by agent
    models/        # MLP, context encoder, GNN, ensemble, calibration
    inference/     # enumeration, caches, beliefs, neural guide
    acquisition/   # passive, random, active information gain
    abstractions/  # anti-unification, compression, macro store
    memory/        # replay, semantic and task-local memory
    planning/      # greedy, beam, imagination filters
    controller/    # training schedules, variants, checkpointing
    evaluation/    # isolated evaluator, splits, statistics, metrics
    reporting/     # event aggregation, plots, single Markdown report
    cli.py
  tests/
    fixtures/
    unit/
    integration/
    regression/
  runs/            # excluded from git
  docs/            # design decisions, schema and experiment preregistration
```

Dependencies: Python 3.11+ (choose and lock one tested version), NumPy, PyTorch, PyYAML, pytest, and matplotlib. No internet access is required during training. Use a lockfile or pinned requirements; record Python, package, OS and backend versions. Avoid PyTorch Geometric initially; implement small batched graphs with padded tensors and masks to reduce dependency and backend risk. MPS can be enabled after CPU reference tests; check operation support and CPU/GPU numerical agreement. The symbolic search stays on CPU; profile interpreter and scoring before considering C++ or Rust. Parallelize independent seeds/processes first rather than building complex parallel search.

### 10.1 Configuration example

```yaml
schema_version: 1
experiment: e03
seed: 1001
backend: cpu
world:
  family: transform_z8
  input_width: 3
  modulus: 8
  max_ast_depth: 2
  train_blocks: 16
  tasks_per_block: 16
  dev_tasks: 32
  test_tasks: 64
budgets:
  checkpoint_every_response: true
  max_external_per_task: 32
  max_ast_expansions_per_task: 100000
  max_primitive_evals_per_task: 50000000
  max_neural_updates_per_task: 1000
  max_search_cache_bytes: 33554432
  max_wall_seconds_per_task: 120
  max_resident_bytes: 2147483648
model:
  hidden_dim: 64
  ensemble_size: 3
  lr: 0.0003
  batch_size: 32
search:
  hypotheses: 128
  candidates_per_signature: 4
  guide_weight: 0.0
acquisition:
  policy: symbolic_information_gain
  exploration_floor: 0.1
library:
  enabled: false
  max_macros: 32
  min_distinct_tasks: 3
memory:
  replay_capacity: 20000
  replay_fraction: 0.25
imagination:
  enabled: false
```

Stage 1 has only 512 distinct queries; never apply 1,000+ unique-query checkpoints to it. In small deterministic tasks, terminate acquisition at domain exhaustion. The larger budgets in Section 1 apply to later worlds. The resource defaults are provisional and will need profiling; a task stopped by a compute or memory cap is scored under §1 and marked resource-limited.

### 10.2 Command-line contract (to be implemented)

```bash
python -m dnl doctor --backend cpu
python -m pytest -q
python -m dnl generate --config configs/environments/transform.yaml --seed 7001
python -m dnl validate-splits --manifest artifacts/splits/transform_v1.json
python -m dnl run --experiment e00 --seed 1001
python -m dnl sweep --experiment e02 --seeds 1001:1005 --workers 2
python -m dnl resume --run-id RUN_ID
python -m dnl evaluate --run-id RUN_ID --split dev
python -m dnl compare --experiment e02 --out reports/e02.md
python -m dnl report --run-id RUN_ID
```

Reserve `--split test` for an explicit locked confirmation run. These commands are a specification, not executable software delivered with this document. Use nonzero exit codes on config, budget invariant, corruption, or split-validation failures. A normal scientific failure (e.g. low performance) should complete and be reported, not be treated as an application crash.

## 11. Experimental variants and fair comparisons

Do not require the same architecture in every baseline, but give each an appropriate, documented and equally tuned implementation. All see the same primitive semantics and public actions. Compare parameter counts, total FLOPs or consistent operation proxies, CPU time, GPU time where applicable, wall-clock, bytes, and external observations.

| Variant | Mechanisms | Notes |
|---|---|---|
| A | Random/passive acquisition + direct neural prediction or policy | Conventional online supervised baseline, no external teacher |
| B | Active acquisition + neural prediction | Ensemble disagreement, same architecture as A |
| C | B + learned world model and model-based planning | Stage 2 onward; imagination off then on |
| D | C + persistent episodic memory and replay | No library induction |
| E | C + fixed or learned symbolic library and guided inference | Replay separately controlled; learned vs fixed library is crucial |
| F | Full hybrid with replay, active queries, library and neural guide; imagination in control worlds | Compare to strongest simple variant |
| S0 | Uniform queries + unguided fixed-grammar synthesis | Strong non-neural baseline |
| S1 | Active queries + unguided fixed-grammar synthesis | Isolates active rule inference |
| S2 | S1 + learned library, no guide | Isolates symbolic compression |
| S3 | S1 + neural guide, fixed grammar | Isolates amortized search |
| S4 | S1 + learned library and neural guide | Complete the factorial comparison without replay changes |
| O | Private oracle rule or planner | Ceiling/diagnostic only; never a contender |

In Phase I compare A, B, S0–S4 and the hybrid F with planning disabled. C/D are meaningful only once there are temporal dynamics; a Stage 1 replay-only variant can isolate memory. E is split into fixed and learned libraries rather than conflating two interventions. The full system must be ablated one component at a time, not only compared to a weak neural baseline.

Budget tracks:

1. **Equal external information:** same maximum environment observations; allow distinct internal computation but report its cost.
2. **Equal compute:** fixed wall-time on one device configuration and/or fixed operation caps, plus identical maximum external observations. Distinguish CPU and GPU work; avoid pretending candidate evaluations and FLOPs are directly interchangeable.
3. **Equal cumulative resources:** include prior curriculum training, macro induction, synthetic practice and storage, not merely test adaptation. Plot total cost over a stream of tasks; identify the break-even task count.
4. **Equal prior experience:** compare meaningful curriculum, shuffled or unrelated curriculum, and fresh learner; the fresh learner receives a budget-matched opportunity for computation without accessing the prior task information. Also compare task-independent synthetic pretraining to test whether the prior curriculum itself matters.

The baseline is allowed to spend saved computation on more candidate search or training updates within the same caps. Report Pareto fronts rather than forcing unlike resource units into a single arbitrary scalar.

## 12. Ordered experiments and advancement rules

Begin with an eight-task CPU smoke and a 15-minute ceiling. Use development data only through E08. Record config and code hashes, seed streams, splits, caps, denominators and expected checks before each comparison. Pair tasks and curriculum order across variants. Use three seeds for screening and five for pilots where randomness warrants replication. Size confirmation by simulation of the joint decision rule using development variance and a prespecified alternative (target at least 80% power). Freeze the panel before execution.

| Phase I | Experiment | Required check before advancing the claim |
|---|---|---|
| E00 | Exhaustive primitive fixtures, isolation, replay, ledger and metric tests | Correct reference tables, no private fields, exact counters, reproducible results |
| E01 | Characterize the benchmark before training | Quantify ambiguity, difficulty, saturation and available reuse by stratum |
| E02 | Complete behavioral inference with uniform random versus maximum entropy queries | Measure available query savings and scoring work |
| E03 | Bounded inference with random, symbolic, neural and hybrid acquisition | Localize loss relative to E02, include direct A/B predictors |
| E04 | Supply useful oracle macros vs primitives and matched irrelevant macros | Establish headroom under equal caps before attempting induction |
| E05 | Discover macros from training evidence | Demonstrate selective downstream benefit on independent tasks |
| E06 | Library × guide factorial and cheap learned controls | Estimate both main effects and interaction |
| E07 | Intervene on two generations of knowledge | Establish evidence for each link in the chain below |
| E08 | Sustained transfer, retention and deployment costs | Separate initial gains, continued gains and break-even |
| E09 | One locked Stage 1 confirmation | Apply §1 once, archive all outcomes, require fresh bank for any new confirmation |

**E02–03.** On the enumerable tier use identical behavioral priors, random sampling without replacement, and pure entropy maximization with fixed tie breaking. Log actual entropy reduction, non-eliminating queries, true behavior coverage and mass, truncations, scoring work and total cost. Under bounded search record missing truth as zero mass. Vary exploration separately. If exact inference offers little headroom, diagnose task ambiguity before blaming acquisition.

**E04–05.** Cross recurring motif M, unrelated N and low-recurrence curricula with new instances containing M, new compositions containing M and matched tasks lacking M. Fork the same state with intact library, relevant entry disabled, unrelated matched entry disabled, matched random replacements, oracle M and primitives with saved compute reallocated. Match type, arity, expansion cost and count. Track actual executed calls and offline semantic equivalence. Report every assigned task including failed induction. Test whether removal hurts M tasks more than matched controls.

**E06.** Compare S1/S2/S3/S4 with acquisition, replay, evidence sources, verifier, caps and tuning effort fixed. First replay identical support streams to isolate search, then evaluate closed-loop effects separately. Compare global production counts and counts conditional on type, parent and argument position with fixed smoothing, plus shuffled neural targets. Report the difference of guide effects with and without a library.

**E07.** Construct disjoint A, B and C families. A supports M1. B can exploit M1 to discover M2. C benefits from M2 in novel contexts. Predefine behavioral tests for M1 and M2 independent of names. Randomly assign paired A checkpoint clones to M1 access or matched unrelated removal during B. Include intact and no-recurrence controls. Block aliases and indirect calls, log access, and restore identical M1 availability for C. Measure B cost, M2 discovery frequency and C cost across all pairs, including absent M1 or M2. Avoid selecting only successful chains.

To isolate the library pathway, transplant B discoveries into a common frozen recipient with identical guide, replay and optimizer. Compare intact M2, disabled M2 and matched sham removal, preserving unrelated dependencies. Test oracle M2 rescue in the deprived arm. Require provenance from A through actual use in B, increased M2 discovery with M1, a C benefit, selective loss on M2 removal and rescue before attributing the chain. Report native whole-agent effects separately. If aliases cannot be controlled, limit the claim to the intervention actually achieved.

**E08.** At 0/1/2/4/8/16 blocks use independent forks on common tasks. Contrast 0→4 and 4→16 separately with fresh, shuffled, unrelated, retrieval, caching, frequency-guided and fixed-grammar controls. Prespecify a positive late contrast for sustained improvement. Report retention and reversal costs. In a second continuous stream charge prior training plus every adaptation and consolidation once. Plot cumulative observations, compute and stored bytes separately. Report first and sustained break-even per resource or none within horizon. Do not amortize training over hypothetical future usage.

**Negative controls.** Include independent random tables (expected unseen vector accuracy 1/512 for a fixed prediction independent of hidden outputs), low reuse, misleading motifs, distribution reversal, irrelevant experience, matched random macros, shuffled targets and retrieval. Predeclare leakage alarms using development null simulations. Investigate anomalous controls before interpreting gains.

**Phase II.** After E09 review, separately register representation stress tests, graph control (A/B/C, greedy, symbolic and oracle planners), imagination and replay (C/D/F, horizons 1/3/5 and synthetic ratios 0/1/4), construction and extrapolation, then active curricula. Require a new independent confirmation. A negative Phase I result warrants expansion only with a diagnosed limitation and a specific new hypothesis.

## 13. Measurement, reporting and anti-Goodhart safeguards

### 13.1 Core metrics

| Metric | Definition |
|---|---|
| Sample efficiency | Observations-to-competence survival curve; restricted mean at common cap |
| Fixed-budget generalization | Held-out accuracy/goal success at each scheduled observation budget |
| Forward transfer | Paired difference between prior-trained and fresh/irrelevant-trained learners on identical novel tasks |
| Retention | Change in performance on earlier tasks using frozen evaluation probes |
| Search efficiency | AST expansions, primitive operations and runtime to first consistent and first behaviorally correct candidates, assessed offline |
| Calibration | NLL, Brier, reliability plots and disagreement/error correlation |
| Abstraction utility | Net description-length savings, actual reuse on independent tasks, removal intervention effect |
| Imagination utility | Real goal success and external cost with/without synthetic rollouts; rollout error by horizon |
| Adaptive scaling | Learning-curve change across prior task counts and controlled new-task complexity buckets |
| Resource costs | Cumulative real queries, internal samples, primitive evaluations, forward/backward calls, wall/CPU time and memory |

For task n, a descriptive transfer ratio is `R_n = S_fresh,n / S_prior,n`. Use only where both reach competence with positive measured sample counts; otherwise report nonattainment or zero-shot separately. The primary restricted-mean and success metrics handle these cases without arbitrary division. Plot R against cumulative prior experience at matched task difficulty; a rising ratio is not evidence if later test tasks are easier. At checkpoint k, evaluate on the same held-out task distribution (independent adaptation forks). Compare learning-curve area and retention after each block. Include uncertainty and absolute learning performance.

A test suite for cross-composition transfer should distinguish: new instances of known functions, new functions composed of known motifs, novel compositions of familiar primitives, larger instances, and new domains. Report these categories separately. Generalization in a known finite hypothesis space is not equivalent to general intelligence.

### 13.2 Event and artifact schemas

Each run produces:

```text
runs/<run_id>/
  manifest.json       # immutable configuration, code commit, split hashes, seeds
  events.jsonl        # chronological typed events; one writer
  task_metrics.csv    # one row per task/variant/budget checkpoint
  resources.csv       # cumulative counters and memory/time samples
  abstractions.jsonl  # proposals, commits, retirements, provenance
  checkpoints/        # model, optimizer, RNG, memory, beliefs, library, ledger
  summary.md          # generated single-file human report
  plots/              # optional PNG plots referenced in summary
```

Event fields: `schema_version, run_id, event_index, task_token, block, component, event_type, monotonic_ns, budget_delta, payload`. Common event types: `REAL_QUERY`, `CACHE_HIT`, `HYPOTHESIS_EVAL`, `MODEL_UPDATE`, `IMAGINED_STEP`, `MACRO_PROPOSE`, `MACRO_COMMIT`, `BUDGET_EXHAUSTED`, `CHECKPOINT`, `TASK_END`. Use monotonic counters and append-only events. A true environment call must be charged atomically even if the agent discards the result. On failure after dispatch, record whether the response was observed and count dispatched physical work separately. Resume from a checkpoint with an event-offset consistency check; no repeated queries or duplicate charges.

`task_metrics.csv` fields: `run_id, variant, train_seed, task_seed_hash, split, family, difficulty, block, checkpoint_budget, actual_external, success, exact_rule_accuracy, unseen_input_accuracy, attained, stop_reason, cumulative_internal, cumulative_compute, wall_seconds, peak_bytes, library_size`. Private task metadata and evaluation scores are joined offline; do not let the agent read this file during training. Evaluation resource usage has a separate ledger and is excluded from learner training cost only if never used for learning; still report evaluation cost.

`summary.md` must include config and provenance, primary result with confidence interval, observation and compute matched comparisons, all seeds including failures, retention, abstraction audit (sample definitions and provenance), resource breakdown, regressions, bottleneck classification and the exact next experiments to run. Do not let a missing CSV column or failed metric silently become zero. Validate report schemas using small golden fixtures before real sweeps.

### 13.3 Diagnostic taxonomy

| Outcome | Evidence | Next action |
|---|---|---|
| Representation bottleneck | Oracle within hypothesis class succeeds; neural/symbolic predictions poor | Simplify encoding or improve inference |
| Search bottleneck | Candidate class adequate but limits exhausted | Profile, prune soundly, guide search; compare compute |
| Acquisition bottleneck | Random and active leave high ambiguity | Design identifiable interventions; validate uncertainty |
| Library treadmill | Library grows but independent reuse/transfer is flat | Strengthen compression/utility gate; cap and retire |
| Imagination drift | Longer rollouts degrade accuracy and goal success | Shorten horizons; calibrate; increase real correction |
| Forgetting | New skills improve, old ones deteriorate | Stratified replay, context separation, capacity study |
| Memorization | Known motifs succeed, novel combinations fail | Stronger splits and structural transfer tests |
| Genuine cumulative candidate | Independent transfer improves, retention holds, resource costs justified | Replicate under harder splits and ablations |

These categories are offline diagnoses, not rewards optimized by the agent. Report every metric independently to reduce gaming. Avoid a single weighted 'intelligence' score.

## 14. Verification and test plan

### Unit fixtures (mandatory before training)

- Exhaustive primitive checks over Z8, including overflow and rotation; Boolean and conditional typing.
- AST serialization round-trip, canonical hash stability, sound simplification, and bounded interpretation.
- Known transformation `pack(add(x0,x1), xor(x1,x2), rotl1(x0))`; verify full truth table.
- Hypothesis disagreement fixture: two equally weighted rules, one separating input and one nondiscriminating input; expected entropies 1 and 0 bits.
- Search recovery fixture: two distinct expressions agree on initial evidence and diverge later; retained or recoverable after the separating query.
- Macro anti-unification: repeated typed subtree, exact rewrite equivalence, rejection of negative savings, cyclic dependency rejection.
- Graph updates: two-node directed example, simultaneous update, action order, isolated nodes, and node permutation invariance.
- Budget counting: cache hits, batch queries, resets, abandoned search, rejected imagined trajectories and consolidation; no budget overflow.
- Memory: replay capacity, reproducible sampling, macro retirement with older program execution intact.
- Statistics: synthetic capped, missing, resource-limited and zero-shot cases; paired seed-block bootstrap; missing metric detection.

### Integration and regression tests

1. Same CPU seed/config yields same generated tasks, query sequence, counters and results for deterministic components. For neural GPU training, specify tolerances rather than promise bitwise determinism.
2. Agent module cannot import the private generator in normal execution; schema inspection shows no hidden AST, seed, true graph, or evaluation result in public messages. Run a canary generator with random secret fields and assert they never appear in agent logs.
3. Split checker catches identical truth tables even when syntax differs, motif overlap where prohibited, and near-duplicate families by declared rules.
4. Offline test probes cannot mutate training weights, optimizer, RNG, library or memory; hash state before/after.
5. Checkpoint/resume matches an uninterrupted deterministic run, including budget ledger. Simulate interrupted writes and use atomic checkpoint renames.
6. No imagined data enters the real replay partition; assert `source` field in every minibatch of dynamics training.
7. Oracle achieves expected ceiling; random baseline is not accidentally given the hidden rule; intentionally disabled learner fails a nontrivial fixture.
8. Run e00 on every core schema change; run a small E02 regression when acquisition/search changes, E05 when library changes, and E08 when memory changes.

## 15. Phase gates and extension decisions

Advance scientific claims only under §12. Diagnose saturation with exhaustive inference, library utility with oracle and removal arms, and negative transfer with common forks. Distinguish one-time transfer, sustained accumulation, causal chaining and cumulative savings in every report. Report a failure as unresolved unless interventions identify its source. In Phase II compare oracle and learned planning before altering representations. Publish negative and positive results with their scope.

### Optional later modules, in priority order

1. Learn a grammar distribution over abstractions, not only a search heuristic.
2. Hierarchical skills: executable temporally extended actions with initiation and termination conditions. Compare primitive-action planners under equal physical action costs.
3. Object/relationship discovery from less structured observations; remove explicit ports/types in controlled steps to measure the cost of discovering ontology.
4. Adaptive model capacity: add modules only after a persistent representational bottleneck is observed. Compare with equal-capacity static networks and charge parameters/compute.
5. Meta-learn update rules or module routing across task distributions. Compare against standard gradient adaptation; avoid introducing unconstrained self-modifying host code.
6. Multi-agent teaching and self-play over constructible tasks. Require independently verified challenges and a compute-matched single-agent baseline.
7. Connect to a causal hypergraph or constructive chemistry simulator via the public `WorldAPI`. Keep the relational learner and evaluator unchanged where possible. First use a fixed set of interpretable graph rewrite rules; only later investigate unknown rule-generating processes.

## 16. Risks and explicit assumptions

- **Built-in knowledge:** typed primitives, object ports, action semantics, arithmetic in the ring Z/8Z and architectural structure are supplied by the designer. This is deliberate and must be disclosed. Removing priors can be studied via matched variants; the MVP is not a blank slate.
- **Combinatorial search:** program synthesis is exponential in general. Bounded enumeration, semantic caching, library caps and neural guidance may help but do not guarantee tractability.
- **Finite-world saturation:** the Stage 1 domain is small on purpose. Once it is mastered, extend the domain or composition depth; never extrapolate a finite learning curve to infinity.
- **Misleading data efficiency:** zero external datasets does not mean zero information or cheap learning. The grammar and task distribution encode prior information; internal computation and generated examples are accounted for.
- **Curriculum leakage:** generators must not leak solutions via task IDs, graph ordering, legality masks, or private evaluator scores. Test splits must distinguish semantics rather than only seed values.
- **Ambiguous hypotheses:** consistent programs may be wrong outside observed support. Compression and neural imitation can amplify this; maintain uncertainty and actively seek counterexamples.
- **Hybrid dependence:** if the symbolic component does all the work, this is an informative result. Require neural ablations before claiming neural learning is responsible for gains.
- **Scope:** the first implementation is a research instrument, not a general-purpose autonomous AI. It uses a sandboxed DSL and finite actions. It does not require external web access, real-world control or unrestricted code modification.

## 17. Research foundations (starting reading list)

These are inspirations for individual mechanisms, not evidence that the proposed integrated architecture works. This is a selective list rather than a systematic literature review.

1. Ellis et al., *DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning* (2023). [DOI](https://doi.org/10.1098/rsta.2022.0050), [preprint](https://arxiv.org/abs/2006.08381). Basis for alternating inference, library induction and neural recognition training. The proposed implementation is a smaller typed-enumeration approximation, not a reproduction.
2. Hafner et al., *Mastering diverse control tasks through world models* (2025). [Nature](https://www.nature.com/articles/s41586-025-08744-2). Basis for learned-model imagination; DNL uses simpler uncertainty-gated planning initially.
3. Ye et al., *Mastering Atari Games with Limited Data* (2021). [NeurIPS](https://papers.neurips.cc/paper_files/paper/2021/hash/d5eca8dc3820cad9fe56a3bafda65ca1-Abstract.html). Reference for sample-efficient model-based reinforcement learning; its benchmark numbers should not be compared directly to DNL's symbolic query counts.

## 18. Definition of done for the first implementation

- [ ] Typed deterministic world, private rule generator, verified semantic splits.
- [ ] Exact resource ledger, replayable logs, resumable checkpoints and report generator.
- [ ] Random/passive neural learner, fixed-grammar symbolic solver, active information-gain variant.
- [ ] Learned macro library and neural guidance, each independently switchable.
- [ ] E00–E08 executed with matched budgets, retention tests and development-only tuning.
- [ ] E09 registered, frozen, executed once and reported separately.
- [ ] Single Markdown report documenting both positive and negative results, costs, failure modes and next experiments.

The first question is deliberately narrow: **does a learner's acquired knowledge become a better instrument for acquiring further knowledge?** If the answer is yes, the next project is to find out how far that effect survives increasing compositional depth, novel domains and the removal of designer-supplied structure. If it is no, use controlled diagnostics to determine which explanations remain plausible.
