# Selecting extra downstream tests for a change across the build graph

**Authors:**
* @ashokponkumar

**Tracking issue:** torch-spyre/torch-spyre#7456
**Depends on:** torch-spyre/RFCs#54 (per-test code recording, tracking issue torch-spyre/torch-spyre#7439)

## **Summary**

When a change lands in any node of the build graph (a native component, torch-spyre, hf-adapters,
spyre-inference), CI already runs the integration tests of every downstream consumer. Some higher-tier tests of
those consumers (regression, model, and other suites that pull-request CI does not run) may reach the changed
code too. This RFC adds a **selector** that reads the per-test code recordings from RFC #54, picks those extra
tests, and runs them **in parallel with the integration tests, without making the job's wall-clock time longer**.
It starts informational on spare capacity and is designed so it can become a planned, required part of the flow
later without a redesign.

The selector only **adds** tests. It never removes anything the existing flow runs.

## **Motivation**

* **A change reaches more tests than the integration tier covers.** For a change in one component, the integration
  suite of each consumer is a sample. Other tests of the consumer exercise the same code, and today they run
  nightly or on push, so a break they would catch is found after the merge.
* **The right extra tests depend on the change.** Running the whole higher tier on every pull request is too slow
  and too expensive on cards. Which tests are relevant is a question about code reach, and RFC #54 records that.
* **CI already fans out downstream.** A comment-triggered fan-out (`/spyre-test`) and the orchestrator's
  downstream direction already retest consumers. The selection plugs into that fan-out; it does not add another one.
* **The saving is not in skipping.** Skipping tests needs strong evidence and fresh recordings. Adding the tests
  that matter does not remove protection anyone has today, so it can ship first, and it produces the evidence that
  later decisions need.

## **Proposed Implementation**

### Terminology

* **Change set**: the changes that make up one run, a list of `(node, base_sha, head_sha)`; a pull request
  with companion pull requests in other repositories is one change set.
* **Consumer**: a node downstream of a changed node in the build graph.
* **Base lane**: what the fan-out already runs for a consumer (its integration tests).
* **Delta**: tests of a consumer that the base lane does not run, from higher tiers or from suites outside the
  tier ladder (model suites, compile-mode variants).
* **Selection**: the delta tests chosen for one consumer and one change set, with reasons and ranks.
* **Reach**: whether a recorded test runs a given function (RFC #54, `test_coverage`, `code_symbols`).

### Flow

```text
change set (PR, /spyre-test, upstream trigger, merge)
   │
   ├─ base lane per consumer                 (unchanged: the consumer's integration tests)
   │
   └─ select (new, one step, runs from default-branch code, never PR code)
        input : change set; changed files and their contents through the API; the consumer cone of the build graph
        reads : recordings in ClickHouse (reach), test history (flakes, base status), per-config timings
        writes: one selection per consumer -> selection_decisions row, selection.json
        │
        └─ delta lane per consumer          (new: same dispatch mechanism as the base lane, own status check)
             legs packed to finish by the base lane's predicted finish, in parallel with it
```

### The consumer cone comes from the existing graph

The build graph is declared by the components' dependency declarations that the orchestrator already uses
(the same data that drives the downstream direction of the fan-out). The selector reads that data to find the
cone of a change set and records a digest of what it used; it never keeps a second list.

### Selecting tests: evidence per changed file

For each changed file, the selector uses the strongest evidence available, then falls back:

| Rung | Evidence that test T reaches changed function F | Needs |
|---|---|---|
| exact | T's recording contains F, and the recorded file's blob hash equals the changed file's base blob | recordings with blob hashes (RFC #54) |
| by name | T's recording contains a function with the same qualified name | recordings |
| bridge | F is reachable inside its library from an exported function A, and T's recorded native functions call A | static call information of the library's build |
| library | T loaded F's library | the `libs` channel (RFC #54) |
| unknown | no evidence, or a build, pin or CI file changed | nothing: rank only, never block |

* Python and instrumented native code are matched **by fully qualified function name**, not by commit,
  because a recording is of another commit than the change's base.
* A native library that is not built with the recorder's hook can still take part at the bridge and library
  rungs; building it with the hook (RFC #54, one shared hook object) gives it the exact rung.
* Static information is conservative on purpose: an indirect call or dynamic lookup it cannot resolve
  **widens** the evidence to the library rung, never narrows it.
* Selection ranks tests by reach strength, by historical failure rate, and by cost. Unknown evidence changes
  ranking only.

### The selection contract

A selection is a JSON document (`selection.json`, v1) and one row in `selection_decisions`:

```json
{
  "v": 1, "selection_id": "<uuid>", "consumer": "hf-adapters",
  "change_set": [{"node": "torch-spyre", "base": "...", "head": "..."}],
  "graph_digest": "...", "arch": "x86_64",
  "map": {"coverage_run": "<uuid>", "age_commits": 140,
          "rungs": {"exact": 12, "by_name": 3, "bridge": 1, "library": 0, "unknown": 0}},
  "capacity": "spare", "base_wall_s": 1620, "deadline_s": 1500, "predicted_delta_wall_s": 1380,
  "legs": [{"leg": 1, "predicted_s": 1380, "tests": 41}],
  "tests": [{"nodeid": "...", "config": "...", "required": false, "rank": 1,
             "reason": "reaches lowering.py::lower_add", "est_s": 20}],
  "deferred": [{"nodeid": "...", "reason": "does not fit the deadline"}],
  "fallback": null
}
```

* The recording used is "the latest healthy recording" resolved at run time; no commit or run id is ever pinned.
* `fallback` is set, with a reason, whenever evidence was stale or missing.
* The consumer receives the selection's **id**, not the list, and fetches it from `selection_decisions`
  (workflow input limits stay safe; the consumer already reads ClickHouse to publish results).

### Wall-clock neutrality: the deadline rule

The delta lane runs in parallel with the base lane and **must be done when the base lane is done**.

1. `deadline = predicted wall time of the base lane` for that consumer (a high percentile of recent runs from the
   per-config timings and the recorded CI run timings), minus the delta lane's own fixed cost.
2. Tests are taken in rank order and packed longest-first onto parallel legs so each leg's predicted duration
   fits in the deadline. What does not fit is listed as `deferred`.
3. Each delta leg has a hard timeout at the deadline plus a small grace. Tests that did not finish are
   recorded as `timeboxed`, neither passed nor failed.
4. Every decision records base wall time, deadline, delta wall time, headroom and the timeboxed count, so
   "no measurable increase in time to green" is a measured gate, not an intention.

### Capacity is a policy: spare now, planned later

One setting per consumer, `capacity: spare | reserved | planned`, recorded in every decision. The deadline
rule holds in all three.

| Mode | Where the capacity comes from | Required? | Wall-clock guarantee |
|---|---|---|---|
| `spare` (start here) | a spare pool only (separate runner label); the selector reads free headroom and shrinks or skips the lane when it is short; a leg that would start after the base lane is done is dropped | no, informational | by construction: it cannot slow the base lane |
| `reserved` | a fixed slice of the pool set aside for delta legs, so headroom is predictable | owner's choice | the base lane keeps its slice; delta fits the deadline within its slice |
| `planned` | the delta legs are cells in the plan, counted in capacity and in the predicted critical path; the check is required | yes | base and delta are sized together to finish together; a required test is never dropped for headroom, the plan adds legs instead |

What keeps the move from `spare` to `planned` cheap:

* The **selection contract is the same** in every mode; only its consumer changes: dispatch on spare runners
  today, the orchestrator and matrix generators planning the legs later.
* Each test carries `required` (set by evidence tier or by owners); spare mode records it, planned mode enforces it.
* The packer takes `(deadline, capacity)`; capacity can come from measured headroom, a slice, or the plan.
* A required lane that cannot finish in time is reported as `undersized` and widens the plan on the next run;
  it does not silently skip tests.
* Card-bound legs are the scarce resource in every mode; CPU-only selected tests use the wide pool and are
  preferred when ranks tie.

### How a delta failure is judged

Delta tests come from tiers that pull-request CI does not run, so some are already failing or flaky on the
default branch. A failed delta test is a **finding** only if it passed in the latest default-branch run for the
same variant and is not in the flake set (from `test_case_runs`: base status and flip rate). Otherwise it is
reported as `preexisting` or `flaky` and does not fail the lane. The same rule applies unchanged when the lane
becomes required.

### Recording delta runs without breaking the tier logic

Existing logic that skips or reuses tests reads a run's tier tag and subsumes by tier rank. A partial run of a
higher tier must not make a later run believe that tier is covered. This RFC proposes:

* **A (recommended): keep the tier ladder.** The selected run is the existing `regression` mode restricted to the
  selected tests; rows keep `testtype__regression` and add `selection__<id>` and `partial__true`. One predicate
  is added to the code that resolves covered tiers and to the reuse gate: rows with `partial__true` never count
  as tier coverage. Each gets a test.
* **B: a tag outside the ladder** (`testtype__delta`): no reader change, because readers ignore it by
  construction, but a new mode in configuration and dashboards.

Either way an audit of every reader of the tier tags is part of the change. A partial run read as a full tier is
the one silent under-test this feature could cause.

### Where the selector runs

* One extension, installed from the default branch like `clickhouse-ingest` (never pinned), with the selector
  as a library and a command line. It reads ClickHouse the way the existing tier-delta resolver does,
  and **fails open: on any error the delta lane is empty**, and the base lane is unaffected.
* **Comment-triggered fan-out** (`downstream_integration.yaml`): a `select` job after `resolve` writes the
  selections; the dispatch matrix gains a second entry per consumer, started at the same time as the base entry,
  with its own status context and `wait: false`.
* **Upstream-triggered runs** (the integration workflow's dispatch with a triggering repository and sha): the same
  `select` step, with the triggering node as the change set.
* **Orchestrators and other CI systems** call the same extension; the document describing that wiring lives with
  the orchestrator.
* **Fork pull requests** have no ClickHouse credentials: the selector prints nothing and the lane is empty,
  and the check says why.

### Consumer side

* Each consumer's matrix generator takes `--selection <id>`: it builds legs from the selected tests, and per
  leg passes node ids to pytest (`--only-tests`, a flag of the test runner that also reports deselected tests
  in its accounting). A consumer that cannot fetch the selection runs nothing and says so.
* No change for the base lane.

### Safety

* The selector never executes pull-request code: it reads changed file contents through the API and parses
  them (`ast`) only, and runs from default-branch code, as the dispatch step does today.
* The lane is add-only and informational at first; it cannot remove or delay an existing test.
* Missing or stale evidence ranks tests; it never blocks. Missing recordings mean "may reach".

### Data

One new table is needed beyond RFC #54:

```sql
CREATE TABLE selection_decisions (
  ts DateTime, selection_id UUID, consumer LowCardinality(String), run_id UUID,
  graph_digest String, arch LowCardinality(String), capacity LowCardinality(String),
  coverage_run_id UUID, map_age_commits UInt32,
  base_wall_s UInt32, deadline_s UInt32, predicted_delta_wall_s UInt32, delta_wall_s UInt32, timeboxed UInt32,
  headroom Map(LowCardinality(String), UInt32),
  tests_selected UInt32, tests_deferred UInt32, fallback LowCardinality(String),
  props Map(LowCardinality(String), String))
ENGINE = MergeTree PARTITION BY toYYYYMM(ts) ORDER BY (consumer, ts);
```

Delta results are ordinary `test_case_runs` rows with the tags above. Views: delta yield (findings per
card-minute), delta recall (failures of the next full run that the selection had included before merge), and
time-to-green with and without the delta lane.

### Rollout

| Phase | What | Gate |
|---|---|---|
| 0 offline | replay merged changes against recordings: what would have been selected; compare with the consumer's next full-run failures | recall above a random-at-the-same-deadline baseline; p90 predicted delta wall time within the deadline |
| 1 shadow | the selector runs on every triggering event, writes `selection_decisions`, dispatches nothing | at least 4 weeks, selector error rate under 1%, +30 s on the job |
| 2 advisory | delta lane runs on opt-in (comment form), `capacity: spare`, own non-required check | findings are real, flake share under a threshold, no time-to-green increase |
| 3 default on | on for every fan-out; second consumer added | recall holds for 8 weeks |
| 4 reserved, then planned and required | per consumer, by owner decision; legs planned as cells | zero false blocks for 4 weeks; time-to-green unchanged |
| later | skipping tests of the base lane reuses the same selector and evidence | separate RFC |

### Test plan

* Unit tests for the selector on fixture recordings (each rung, staleness, unknown, a changed build file), the
  packer (deadline, longest-first, deferred), and `selection.json` against its JSON Schema.
* `chdb` tests for `selection_decisions` and the views, as for other ClickHouse changes.
* A test that a `partial__true` run never counts as tier coverage in the covered-tier resolver or the reuse gate.
* A failure-injection test: ClickHouse unreachable, recording missing, selection id not found: all give an
  empty delta lane and an unchanged base lane.
* `actionlint` and the repository linters on every workflow change.

## **Metrics**

* **Recall** of regressions (first failures of the consumer's next full run that passed on the base) that the
  selection had included, against a random selection at the same deadline.
* **Time to green** with and without the delta lane, per consumer (must not rise).
* **Cost**: delta wall time and card-minutes per event; timeboxed and deferred counts.
* **Findings**: confirmed regressions caught before merge; share that are `preexisting` or `flaky`.
* **Selector health**: error and fallback rates; selector time on the job; evidence rung distribution; recording age.

## **Drawbacks**

* More runs: the lane adds work, bounded by the deadline rule, and in `planned` mode it adds required
  capacity.
* A new lane needs a trusted verdict: flaky or already-red tests would make it noise; the base-status rule is
  what prevents that, and it depends on good test history.
* The evidence is only as good as the recordings: consumers' higher tiers must be recorded (RFC #54 leaves the
  cadence for two consumers open), and stale recordings reduce precision.
* Native components without the hook only reach the coarse rungs; instrumented builds add a build variant for
  their owners.
* More moving parts across CI systems (the fan-out, upstream triggers, the orchestrator) that must agree on one
  selection.

## **Alternatives**

* **Run the whole higher tier of every consumer on every change:** exact and simple; too slow and too expensive on
  cards.
* **Static import-graph or path-based rules:** cheap; they miss registries, decorators, `torch.ops` and anything
  `torch.compile` dispatches, and they cannot cross the native boundary.
* **A separate tool that picks tests and runs them in its own environment:** gives up the existing fan-out, status,
  tagging and capacity handling, and its choices would not be reproducible from CI data.
* **Predictive (learned) selection services:** need long failure history, are probabilistic, and do not
  answer coverage questions; the evidence here is deterministic and explainable.
* **Skip tests instead of adding:** larger saving potential, higher soundness bar, needs fresh recordings; left for a
  later RFC that reuses this selector.
* **Doing nothing:** regressions in higher tiers keep being found after the merge.

## **Prior Art**

* Google's TAP and Meta's predictive test selection: build-graph and learned selection at scale
  (<https://research.google.com/pubs/archive/45861.pdf>, <https://engineering.fb.com/2018/11/21/developer-tools/predictive-test-selection>).
* Microsoft Test Impact Analysis (<https://learn.microsoft.com/en-us/azure/devops/pipelines/test/test-impact-analysis>)
  and Datadog Test Impact Analysis (<https://docs.datadoghq.com/tests/test_impact_analysis>): per-test coverage mapped
  to changed code, with skipping; both note that unknown evidence must run.
* vLLM's CI selector (<https://github.com/vllm-project/ci-infra/tree/main/buildkite/ci_selector>): records
  functions per CI step and selects by change.
* Bazel and similar build systems: dependency graph and content-addressed results, the model our existing tier-delta
  reuse follows.

Lessons: selection is trusted when it explains itself and fails open; unknown evidence widens, never narrows;
precision depends on freshness; a measured recall metric matters more than a claimed one.

## **How we teach this**

* A page in the CI user guide: what the delta lane is, how to read its check, how to read a `selection.json`,
  what `timeboxed`, `deferred`, `preexisting` and `flaky` mean, and how to opt in with the comment form.
* Terms used consistently: *change set*, *consumer*, *base lane*, *delta*, *selection*, *reach*, *capacity mode*.
* Owners get a short guide to the capacity modes and what moving a consumer from `spare` to `planned` changes.

## **Unresolved questions**

To resolve in this RFC:

* Tagging: keep the ladder with `partial__true` (A) or a tag outside it (B)?
* The capacity inputs: how the selector reads free runner and card headroom, which label spare legs use, and how
  headroom is split across a wide cone (a change in a low node fans out to many consumers at once; base-critical
  consumers first).
* Where the base lane's p90 comes from per consumer, and what to do for cells whose duration varies widely.
* Whether auto-merge also triggers the delta lane, or only the comment form until `planned`.
* Name and placement of the selector extension.

To resolve through implementation:

* Recording the delta tiers of the downstream consumers (cadence and cost; RFC #54 leaves two open).
* Static information for native libraries (call graph per build, per-function import tables) and the hook build
  variant for their owners.
* The measured recall and cost per consumer from the offline replay.
* Cone size effects when many consumers get a delta lane at once.

Out of scope, independent follow-ups:

* Skipping tests of the base lane.
* Selection for tests that need specific hardware generations or cards beyond the pool described here.
* A dashboard for selection health.

## Resolution

(left for the RFC process)
