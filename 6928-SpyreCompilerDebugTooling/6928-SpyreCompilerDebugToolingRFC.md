# Compiler Debugging Tooling for Spyre

**Authors:**

* @jturney

---

## **Summary**

This RFC proposes a compiler debugging toolkit for torch-spyre, shipped as one command, `torch-spyre`, with five parts.

1. **Compile bisection (`torch-spyre bisect`).** Make PyTorch's `torch._inductor.compiler_bisector` work on Spyre, and register Spyre's own compiler decisions with it. For a program that crashes or gives a wrong answer, it finds the one decision that causes it: an LX residency, a relayout, a core division, a fusion, or an optional pass. When the cause is not a decision, it says so.
2. **Plan inspection (`torch-spyre sdsc`).** Land the `sdsc` tool (draft PR [#4851](https://github.com/torch-spyre/torch-spyre/pull/4851)), which turns a compile's SDSC artifacts and cost dumps into one table per kernel, a terminal browser, and a plan diff.
3. **First wrong value (`torch-spyre compare --intermediates`).** Run a graph on CPU and on Spyre, read back every intermediate the device writes, and report the first that diverges.
4. **Repeatability (`torch-spyre repeat`).** Compile and run a program several times, cold and with a warm cache, and report any plan or output that differs.
5. **Environment and build checks (`torch-spyre env`).** Print the environment an issue report needs, and with `--check`, catch a stale or mismatched build.

The parts compose. `env --check` and `repeat` establish that the setup can be trusted, `compare` says which value goes wrong first, `bisect` says which decision causes it, and `sdsc diff` shows what that decision did to the plan.

The motivation is measured. On main, PyTorch's bisector run on a Spyre function that is always correct returns `BisectionResult(backend='eager')`: it blames a failure that does not exist. [Why the upstream bisector fails on Spyre](#why-the-upstream-bisector-fails-on-spyre) explains why, and A1 fixes it.

## **Motivation**

### Debugging a wrong result today is manual bisection

The debugging guide (`docs/source/user_guide/debugging/`) teaches the right method. [Differential testing](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/debugging/differential_testing.md) finds that the compiled run diverges from CPU. [Failure classes](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/debugging/failure_classes.md) then says what to try, for example "rerun with `LX_PLANNING=0`".

That second step is bisection by hand, one environment variable at a time, and it stops at the granularity of the switch. `LX_PLANNING=0` says some LX decision is wrong. On a prefill graph with hundreds of buffers, finding which one has meant reading `sdsc_*.json` files, adding prints to the allocator and recompiling, often for a day or more.

Three issues show the three shapes this takes, each needing a different tool:

* **One wrong decision.** An LX start address dropped a slice offset for one sliced intermediate (fixed in #2683). It was one residency among hundreds, and spilling that buffer avoids it, so a bisector that switches decisions off one at a time would have isolated it (Part A).
* **A defect that is not a decision.** Two chained coarse-tile hint groups gave 94.6% wrong values (#4008). The program requested the tiling, and the cause was two pass-ordering defects, so there is no decision to switch off. It was found by reading intermediate buffers back by hand, which Part C automates.
* **A decision that was never made.** A restickify barrier rejected an LX-eligible K page (#4655). The result was correct and only slower, so there is no failure to bisect. The answer was the allocator's residency reason for that buffer, which Part B puts in the plan table.

### PyTorch already has the mechanism

PyTorch 2.14 ships `CompilerBisector` (`torch/_inductor/compiler_bisector.py`). It runs a predicate repeatedly, in two stages:

* It finds the first `torch.compile` backend that fails, in the order `eager`, `aot_eager`, `aot_eager_decomp_partition`, `inductor`.
* It then tries that backend's registered subsystems in list order, and stops at the first one whose full disable fixes the failure.

A subsystem is one of two kinds. A `ConfigChange` flips one config value, needs one run, and is the final answer. A `BisectSubsystem` counts its applications: a step with limit *m* keeps the first *m* and disables the rest, and a binary search finds the smallest *m* that still fails.

Inductor registers `pre_grad_passes`, `joint_graph_passes`, `post_grad_passes`, `lowerings`, `cudagraphs` and four config changes. It bypasses the FX graph cache while bisecting, and has a CLI that treats a command's exit code as good or bad.

torch-spyre registers nothing, so every Spyre decision is invisible to the bisector. Worse, the parts that are registered give a wrong answer on Spyre.

### Plans are hard to read

Once a decision is named, the developer still needs to see the plan. The raw material exists, as SDSC files, two cost dumps and, since #6746, a per-kernel cost sidecar (`TORCH_SPYRE_KERNEL_COST_DIR`), but in four formats keyed four ways, and a real model produces hundreds of SDSC files. The `sdsc` tool joins the first three into one view; it has been used on IBM model work since September, but it lives on an unmerged draft branch.

### Much debugging time goes to a setup that cannot be trusted

Much investigation time has gone to the setup, not the compiler, and each of these cases produced confident, wrong results:

* Scripts run from outside a checkout imported a different torch-spyre installation, so a "reproduction on main" of #4883 and a "verified fix" for it both ran the wrong code.
* Stale object files survived a branch switch and were linked into a mixed build, which failed LX planning tests that passed after a clean rebuild (seen while evaluating #3001).
* A `_C.so` built from different C++ sources than the checked-out Python loaded without warning.
* The same command gave different answers on different runs: multi-worker CP-SAT returned different plans for one graph (#4985 added the one-worker setting), a kernel cache key omitted `SENCORES`, and a shared Inductor cache hid new warnings.
* A machine's flex was older than the checked-out C++ sources expected after #6050. The extension built and loaded, and failed only at run time, on dtype-converting copies, as hundreds of unrelated-looking test errors.

None of these is visible from the failure itself. A tool that bisects or compares on such a setup gives a precise answer to the wrong question.

## **Proposed Implementation**

### Part A: Compile bisection

#### Why the upstream bisector fails on Spyre

Spyre eager ops are compiled kernels. `torch_spyre/ops/eager.py` registers most aten ops as `compile_once(op)`, which calls `torch.compile` the first time the op runs.

The bisector overrides the backend of every `torch.compile` call while it is active. So in its first step, `backend="eager"`, the per-op kernel for `aten.mul` is itself compiled with the eager backend, which runs `aten.mul` on a Spyre tensor, which dispatches back into the same kernel. torch-spyre's re-entry guard catches that and raises. The `lowerings` subsystem fails the same way: a disabled lowering becomes a fallback kernel, the fallback runs the Spyre eager op, and that op's nested compile sees the same disabled lowering.

The bisector does not fail loudly. For a function that is always correct, it returns `BisectionResult(backend='eager')`. The table in A1 shows the measurements.

#### A1. Exempt Spyre's per-op compiles from bisection

Per-op kernels are the device's eager mode. For the bisector they are part of the reference, not of the program under test, so they must see neither the backend override nor the subsystem counters.

We propose a small upstream change to PyTorch: a thread-local `CompilerBisector.suspended()` context manager. Inside it, `torch.compile` keeps the caller's backend, and `disable_subsystem` returns `False` without counting. Every place torch-spyre compiles a nested kernel enters it. Main has five: `compile_once`, the on-device view rebuilder, the `rms_norm` custom op, the lazy compile of a Spyre decomposition, and the compiled matmul behind `fft` (added by #6376). Three of them (the static-shape branch of `compile_once`, the view rebuilder and the decomposition) share one helper, `_static_compile` in `torch_spyre/ops/eager.py`, so the region is entered there once. The other branch of `compile_once`, `rms_norm` and `fft` call `torch.compile` directly.

Each site covers both the `torch.compile(...)` call and every call of the compiled kernel. The backend override is read at construction, but the subsystem counters fire when the kernel first runs, so covering only the construction is not enough.

The change is a few lines and is not Spyre-specific: any backend whose eager ops are compiled needs it. It generalizes the existing `test_configs.bisect_keep_custom_backend_for_inductor` escape hatch, which covers only custom backends under `inductor`. Until PyTorch carries it, torch-spyre wraps the bisector's three queries itself (`get_backend`, `get_config_change`, `disable_subsystem`), and steps aside if the installed PyTorch has its own `suspended`. A program under bisection is unchanged: only code that compiles a kernel on behalf of the device's eager mode enters the region. The proposed API, as a sketch (the working code is in #6467):

```python
# Upstream: torch/_inductor/compiler_bisector.py
class CompilerBisector:
    @classmethod
    @contextmanager
    def suspended(cls):
        """Exempt this thread's compiles from the active bisection."""
        _exempt.depth += 1  # thread-local, so regions can nest
        try:
            yield
        finally:
            _exempt.depth -= 1

    # Inside a region, each of the bisector's three queries returns early:
    #   get_backend()        -> None   torch.compile keeps the caller's backend
    #   get_config_change()  -> None   no config override is applied
    #   disable_subsystem()  -> False  nothing is disabled, nothing is counted


# torch-spyre: a call site (compile_once, simplified)
def wrapper(*args, **kwargs):
    nonlocal compiled
    with CompilerBisector.suspended():
        if compiled is None:
            compiled = torch.compile(_op_frame(op), **compile_kwargs)
        return fn(*args, compiled=compiled, **kwargs)  # runs the kernel
```

**Prototype.** A1 has been built (draft PR [#6467](https://github.com/torch-spyre/torch-spyre/pull/6467)) and measured on a card (PyTorch 2.14.1, a 64x128 fp16 `relu(x + 2*y).sum(-1)`). The "Before" column was measured again on main `6d195e80` and is unchanged:

| Setting | Before | With A1 |
|---|---|---|
| `CompilerBisector.do_bisect(always_correct_fn)` | `BisectionResult(backend='eager')` | `None` |
| `TORCH_BISECT_BACKEND=eager` | re-entry error | correct |
| `TORCH_BISECT_BACKEND=aot_eager` | re-entry error | correct |
| `TORCH_BISECT_BACKEND=aot_eager_decomp_partition` | re-entry error | correct |
| `TORCH_BISECT_BACKEND=inductor` | correct | correct |
| `TORCH_BISECT_SUBSYSTEM=lowerings`, `TORCH_BISECT_MAX=0` | re-entry error | correct |
| a defect planted in the graph-level lowering of relu | not measured | `BisectionResult('inductor', 'lowerings', 2, 'relu')` |

The last row shows the exemption does not blind the bisector. The planted lowering negates relu's result only for the program under test, and the per-op kernels keep the correct lowering.

The prototype is one module of about 120 lines, four call sites, and 13 tests, 11 of which need no card. The two card tests fail when the call sites are reverted. The region costs about 320 ns per eager op call. It was built on main `8d13d06e`, before the `fft` site and `_static_compile` existed, so it now conflicts with main and needs a rebase and the fifth site.

With A1, the backend ladder has a Spyre meaning:

* `eager`, `aot_eager` and `aot_eager_decomp_partition`: every op runs as its own Spyre kernel, with no cross-op fusion, LX residency or relayout.
* `inductor`: the Spyre backend compiles the whole graph.

So a failure that first appears at `inductor` is in graph-level compilation, and one that appears at `eager` is in a single op's kernel. The second case needs one more step, because no subsystem is registered at `eager`. The driver reports the failing op, and `torch-spyre bisect --backend inductor` on a repro that wraps that op in `torch.compile` applies the subsystems of A2 to the op's own compile.

#### A2. Register Spyre subsystems

torch-spyre inserts its subsystems into `BACKENDS["inductor"]` at import. Each has one hard rule: **its disabled path must be a path the compiler already supports in production.** A bisector that switches something off into an untested state finds defects in the switch, not in the program.

**Order matters, because the bisector stops at the first subsystem whose full disable fixes the failure.**

* **Spyre subsystems come before `lowerings`.** With A1 in place, disabling every lowering turns the graph into per-op fallback kernels. That hides most graph-level defects, so the bisector would blame `lowerings` and never reach a Spyre subsystem. The prototype shows the effect on the planted defect, where `lowerings` happens to be the right answer.
* **Counted subsystems come first, binary subsystems last.** `LX_PLANNING=0` fixes every LX residency and relayout defect. Tried first, it would end the search at "LX planning", the manual answer this RFC exists to improve on. It saves nothing either: the full-disable probe of a counted subsystem is also one run.
* **A subsystem whose full disable implies another's comes after it.** With no buffer in LX there is no relayout, so `spyre_relayout` is tried before `spyre_lx_residency`. The order is: relayout, coarse tiling, work division, LX residency, fusion, optional passes, then the binary rows.

If no subsystem fixes the failure, the cause is not a registered decision (a code-generation defect, for example). The driver reports `subsystem: none` and points to `torch-spyre compare --intermediates` (Part C).

Upstream's own rows must also compile on Spyre, since the search runs them too. `emulate_precision_casts` did not until December 2026: a three-op graph failed with `Unsupported` (a type conversion without a source dtype), and `div` and `softmax` failed with "Cannot resolve target for 'truediv'". [#6414](https://github.com/torch-spyre/torch-spyre/pull/6414) fixed it, and the row now compiles and runs on main `6d195e80`.

**Counted subsystems** (`BisectSubsystem`, binary search over applications, tried in this order):

| Subsystem | One application | Disabled state | `debug_info` names |
|---|---|---|---|
| `spyre_relayout` | one edge that is a candidate for a relayout | the edge has no relayout candidate and goes through HBM | edge, and the relayout kind the baseline plan chose |
| `spyre_coarse_tiling` | one op that is a candidate for solver-chosen coarse tiling | the op is not a candidate | op, and the tile shape the baseline plan chose |
| `spyre_work_division` | one op's menu of core divisions | the menu holds only one core | op, and the division the baseline plan chose |
| `spyre_lx_residency` | one buffer that is eligible for LX | the buffer is not eligible and stays in HBM | buffer, size, and its address in the baseline plan |
| `spyre_fusion` | one fusion that `spyre_fuse_nodes` accepts | the two nodes stay separate kernels | both node names |
| `spyre_optional_passes` | one run of a pre-scheduling pass declared skippable | the pass is not run | pass name |

* **Solver decisions are counted as candidates, not as outcomes.** Upstream's search assumes that disabling a later application leaves the earlier ones unchanged. That holds for passes and fusions, which are applied one after another. It does not hold for residency, relayout, division and tiling: the co-optimizing solve chooses them jointly, so forcing one spill makes the solver re-plan the rest. For these four, an application is one **candidate**, enumerated in program order before the solve, and "disabled" removes it from what the solver may choose. The candidate list does not depend on the solve, so the count is the same at every step.
* **Removing a candidate is a production path.** A buffer the allocator already refuses for LX carries a residency reason such as `op not allowed`, and the solver plans around it. A disabled candidate takes the same path with the reason `disabled by bisection`. Draft [#7157](https://github.com/torch-spyre/torch-spyre/pull/7157) puts the candidate lists for all four in one place, the solve facts of its optimization graph: a buffer's `residency_reason`, an op's division menu with its `pin_reason` and the tilings its options carry, and the relayout options of each edge. Both solver families read those facts, so one filter per subsystem covers CP-SAT and simulated annealing. The filter runs inside the graph builder, after the facts and menus are read and before the tables that index into the menus are built, and a menu it shortens is marked incomplete so that simulated annealing does not generate divisions outside it. A prototype of this on #7157 removed residency, division and relayout candidates under both solvers on the card.
* **The answer is a candidate, and the plans around it can differ more widely.** The steps that allow and refuse candidate *m* are two separate solves. The driver names candidate *m* and shows the whole `sdsc diff`; it does not claim the first line of the diff is the cause.
* **Optional passes are declared, not inferred.** Required passes such as stickification, `insert_restickify` and `finalize_layouts` are never counted. The pass list in `CustomPreSchedulingPasses` gains a `skippable` marker, starting with `optimize_restickify_locations`, `dedup_and_promote_constants` and `elide_proven_read_copies`.
* **Only solver-chosen coarse tiling is bisectable.** That is `auto_coarse_tiling`, off by default, so `spyre_coarse_tiling` is registered only when it is on. A tile group requested with `for_each_tile` or a `spyre_hint` is program semantics. So is a span-overflow tiling, which CP-SAT now applies inside the solve (#6456, also off by default): the op must be tiled, and its menu holds one tiling today, so there is nothing to switch off.
* **Every counted subsystem gets a "disable all" test.** `TORCH_BISECT_MAX=0` across the op test suite must still compile and match CPU. That test is what makes the production-path rule enforceable.

**Binary subsystems** (`BinarySubsystem`, one run each, tried last):

| Subsystem | Disabled state | Already supported as |
|---|---|---|
| `spyre_lx_planning` | `lx_planning=False` | `LX_PLANNING=0` |
| `spyre_co_optimizing_lx_planning` | `co_optimizing_lx_planning=False` | its config flag |
| `spyre_lx_solver_relayout` | `lx_solver_relayout=False` | `SPYRE_LX_SOLVER_RELAYOUT=0` |
| `spyre_hbm_pool_planning` | `hbm_pool_planning=False` | `HBM_POOL_PLANNING=0` |
| `spyre_read_copy_elision` | `read_copy_elision=False` | `SPYRE_READ_COPY_ELISION=0` |
| `spyre_layout_solver_sa` | `layout_solver="simulated_annealing"` (default `"cpsat"`) | `LAYOUT_SOLVER=simulated_annealing` |

* **They are `BinarySubsystem`s, not `ConfigChange`s.** Upstream applies a `ConfigChange` to `torch._inductor.config`, and these flags live in `torch_spyre._inductor.config`. So the Spyre compile entry point asks `disable_subsystem` for each row and patches its own config for that compile.
* **A binary row is a coarse result.** It is reached only when no counted subsystem fixed the failure, and the driver reports it as such.
* **There is one solver row.** CP-SAT is the baseline every other step runs under, and simulated annealing is the other solver that supports co-optimizing LX planning. On main the greedy, best-fit and first-fit solvers raise `ValueError` under co-optimization unless `ALLOW_EXHAUSTIVE_SEARCH=1` is set, and greedy placement is still reached through `spyre_co_optimizing_lx_planning`. #7157 removes those solvers and that flag: `layout_solver` accepts only `cpsat` and `simulated_annealing`, and `co_optimizing_lx_planning=False` runs the same solve with every op pinned to the division work division committed. Both rows stay production paths either way.
* **A solver swap is a hint.** It replaces the whole plan, so "fixed by simulated annealing" does not mean CP-SAT is wrong: a different plan may simply avoid a defect downstream.

#### A3. Make compiles repeatable while bisecting

A counted subsystem only works if every run enumerates the same applications in the same order, and the same restriction gives the same plan.

* **Multi-worker CP-SAT is not repeatable.** A wall-clock-limited solve with several workers ends at different plans across identical runs. While bisecting, the LX solve uses one worker and a deterministic limit, OR-Tools' `max_deterministic_time`, and the wall-clock limit (`cpsat_time_limit_seconds`) is switched off. Left on, the clock races the deterministic limit, and whichever fires first decides the plan. It is slower, which is acceptable for a debugging session.
* **The deterministic limit is measured, on a small sample.** With one worker, three builds of one model graph under `max_deterministic_time` ended at identical plans, while the wall time at the stop varied from 42.6 to 43.4 s. The same graph under a 24 s wall-clock limit ended at three different plans. torch-spyre has no setting for a deterministic limit today, so this part adds one. A limit on the number of conflicts is also deterministic with one worker, and is the fallback if `max_deterministic_time` does not repeat on more graphs. The A3 pre-check below is what catches either limit failing. The solver already drops to one worker under `torch.use_deterministic_algorithms(True)`, but that flag also changes the graph Inductor builds (one model graph went from 9326 to 8169 solver variables), so bisection does not use it. #7157 gathers the time limit, the worker count and a `deterministic` switch into one `SolveSettings` record that both families take; the deterministic limit belongs in that record, set from a Spyre setting and not from the torch flag.
* **Equal-cost plans.** Several workers can each end at a different plan of the same cost; that is what #6600 saw. One worker removes the variation, and the uniqueness check (#5183, `enable_uniqueness_check`) explains it: after a solve that ends `OPTIMAL`, a second solve looks for a different plan of the same cost over the decision variables (residency, relayout and division, not placement). The pre-check and `torch-spyre repeat` turn it on, and report a non-unique optimum as the likely cause when plans differ. The second solve has no time limit, so the check stays off in production compiles.
* **Simulated annealing needs no change.** Both annealers use fixed seeds and bound the search by step count, not wall-clock time. The co-optimizing annealer can now run several restarts (#6733, `sa_coopt_restarts`, default 1); restart *k* always uses the same seed and ties go to the lowest seed, so the result still repeats.
* **Caches.** Inductor's FX graph cache is already bypassed while bisecting, and `SPYRE_KERNEL_CACHE`, which persists across runs, is bypassed explicitly. The SDSC cache only reuses content within one compile, so it cannot carry a decision between runs.
* **Forked compiles.** Inside a `fork_inner_compiles` pool (#6262) the inner compile, LX planning included, runs in a forked child. The bisector's counters are per process, and a child's result reaches the parent only through the FX graph cache, which is bypassed while bisecting. So while bisection is enabled the pool compiles in the parent, and every application is counted in the process that runs the program.

Before the first step, the driver runs `torch-spyre env --check` (Part E) and a short `torch-spyre repeat` (Part D) with no subsystem disabled, which also compares the application counts per subsystem. If either fails, it stops and says why. During the search, a step whose solve finds no plan is reported as an invalid step, not as a pass: with no plan the greedy fallback places the buffers on main, and under #7157 every buffer stays in HBM, and either can hide the defect.

#### A4. A Spyre driver

Upstream's `run` mode needs a command whose exit code means good or bad. For Spyre the useful predicate is usually "matches CPU", which every user would otherwise write by hand. `torch-spyre bisect` has three modes:

```bash
# Crash or compile error: exit code is the predicate (upstream behavior).
torch-spyre bisect run -- python repro.py

# Wrong result: the repro defines fn(*inputs); the driver compares to CPU.
torch-spyre bisect compare repro.py:fn --inputs repro.py:make_inputs \
    --atol 0.1 --rtol 0.1

# Frontend crash only: stop before the backend compiler, no card needed.
torch-spyre bisect run --frontend-only -- python repro.py
```

* `compare` runs `fn` on CPU once, then on Spyre in each step, with the tolerances of `compare_with_cpu`. Spyre fp16 is not IEEE half, so exact comparison is never the default.
* `--frontend-only` sets `TORCH_SPYRE_FRONTEND_ONLY=1`, which is much faster for crashes in torch-spyre passes.
* Each step runs in a fresh process: the card is exclusive to one process, and a fresh process resets every global cache.
* `--subsystem NAME` starts at one subsystem when the failure class is known, and `--backend inductor` skips the backend ladder.
* The driver uses upstream's state machine, counters and cache handling unchanged. It adds the predicate, the pre-checks, the fresh process per step and the report.
* At the end it captures the compiles at `bisect_number - 1` (good) and `bisect_number` (bad) and prints their `sdsc diff`.

Illustrative output (the format is a proposal; the values are made up):

```text
backend: inductor
subsystem: spyre_lx_residency
bisect_number: 37 of 212 candidates
debug_info: buf14 (65536 B) eligible for LX; the baseline plan places it at 0x1a000
good plan: ~/spyre_bisect/20261203-1012/good   bad plan: .../bad
sdsc diff (3 ops differ; the named candidate first):
  k2/sdsc_5  buf14 output   HBM -> LX 0x1a000-0x2a000
  k2/sdsc_6  buf14 input    HBM -> LX, consumer division 32 -> 8 cores
  k2/sdsc_9  buf21 output   LX 0x1a000 -> LX 0x2a000   (re-planned around buf14)
```

### Part B: Plan inspection with `sdsc`

The tool exists (draft PR #4851, `tools/cost_model/summarize-sdsc/`). This RFC asks to accept it as a supported developer tool and move it into the `torch-spyre` command, with its subcommands unchanged:

| Command | What it does |
|---|---|
| `torch-spyre sdsc capture -- <cmd>` | Runs a compile with the Inductor cache, `SPYRE_DUMP_COST` and `SPYRE_DUMP_COST_EXPR_FILE` directed to one fresh directory. |
| `torch-spyre sdsc report [DIR]` | One table per kernel: per tensor, the tile shape and size, format, LX/HBM address, LX footprint and occupancy, cores used out of the compile's cap, predicted time, the solver's objective term and residency reason. `--format github --collapsible` for PRs and issues. |
| `torch-spyre sdsc tui [DIR]` | A terminal browser over the same data, with producer and consumer navigation and the full objective expression per op. |
| `torch-spyre sdsc diff A B` | Whole-run totals side by side, then only the ops whose plan differs. Kernels pair by op sequence, not by content hash, so a code change does not make every op look different. |

What it answers that the raw artifacts do not:

* **Why is this buffer in HBM?** The allocator's own reason (`op not allowed`, `spilled by solver`, `partial/offset read`).
* **What is this placement worth?** The op's objective term, and the same term with its residency flipped.
* **Is this core count a waste?** Cores are shown against the compile's actual cap, which spyre-inference lowers per graph.
* **Did the solver finish?** The header warns when a plan is `FEASIBLE` and not `OPTIMAL`, hit its time limit, or found no plan. On main that means the greedy fallback placed the buffers; with #7157 it means every buffer stayed in HBM.

Two changes before merge:

* Its third-party imports (`tabulate`, `textual`, `sympy`) move into the `tools` extra described below; `report` and `diff` work without `textual`.
* A smoke test runs `report` and `diff` on a checked-in capture of a small graph, so a format change that breaks the tool fails CI.

### Part C: First wrong value

Differential testing compares final outputs, and the bisector names a decision. Neither says which buffer first holds a wrong value, which is usually the fastest way to see what a defect does.

```bash
torch-spyre compare repro.py:fn --inputs repro.py:make_inputs --intermediates
```

```text
node              shape        max abs err   max rel err   status
exp               (64, 128)    0.0039        0.0011        ok
mul               (64, 128)    0.0078        0.0019        ok
add_1             (64, 128)    3.1406        0.9844        FIRST DIVERGENCE
relu              (64, 128)    3.1406        0.9844        diverged
sum_1             (64,)        12.250        0.4102        diverged
```

(Illustrative; the values are made up.)

How it works:

* **Device side: Inductor's intermediate hooks.** With `torch._inductor.config.generate_intermediate_hooks=True`, generated wrapper code calls `run_intermediate_hooks(name, value)` after each buffer it writes, keyed by the buffer's origin FX node. On Spyre this covers almost nothing today: the wrapper emits the hook only after a fallback kernel, and upstream emits the rest from kernel code generation that Spyre replaces. A three-op graph with no fallbacks gives zero hook calls. This part makes the Spyre wrapper emit the hook for each buffer a compiled kernel materializes, so the existing PyTorch API works on Spyre.
* **CPU side: the same graph, node by node.** The reference runs the post-grad FX graph on CPU under an interpreter that records every node's value. Device and reference values are joined by FX node name. Spyre passes can give several buffers the same origin node (a split op, a restickify, a padding copy), so the join takes the last buffer written for a node and lists the earlier ones as unmatched. The reference never touches a Spyre tensor, so it avoids the nested per-op compiles that break the bisector.
* **Tolerance.** The tolerances of `compare_with_cpu`. The report walks nodes in topological order, marks the first one out of tolerance, and keeps the full table so a slowly growing error is visible too.
* **Local error, not only accumulated error.** The reference feeds CPU values forward, so a node's error includes everything upstream of it. The first node out of tolerance can then be a correct op where accumulated fp16 rounding crossed the threshold. So each node is also run on CPU from the **device's** input values, where those were hooked, and compared with the device's output. A node with a large local error is wrong by itself; one with a large accumulated error and a small local one inherited it.

What it cannot see: a value that lives only inside a fused kernel, or only in LX, is never written to a buffer the wrapper sees. `--split` recompiles with every `spyre_fusion` application disabled, and `--no-lx` with every `spyre_lx_residency` application disabled, so more intermediates reach HBM. Both change the plan, so the report says when the divergence moved or vanished under them, which is itself a hint that fusion or LX residency is involved.

### Part D: Repeatability

The A3 pre-check is useful on its own:

```bash
torch-spyre repeat -n 3 -- python repro.py
torch-spyre repeat -n 3 repro.py:fn --inputs repro.py:make_inputs
```

It runs the program `n` times, each in a fresh process with a fresh Inductor cache and its compile captured, then once reusing the first run's cache, and once with `SPYRE_KERNEL_CACHE=1`. It compares the plans with `sdsc diff` and the outputs bit for bit. Bit for bit is right here, unlike in `compare`: the same plan on the same card must give the same bits.

| What differs | What it means | Example |
|---|---|---|
| plans across cold runs | the compile is not deterministic | multi-worker CP-SAT ending at different plans (#4985); 2 of 26 compiles of one small graph with 4 workers, none with 1 (#6600) |
| outputs, with identical plans | runtime nondeterminism, or device state carried between kernels | none measured yet |
| cold run against warm-cache run | a cache key is missing an input | a kernel cache key that omitted `SENCORES` |

The report names the first kernel and op whose plan differs. When plans differ across cold runs, it also says whether the uniqueness check (A3) found an optimum that is not unique.

### Part E: Environment and build checks

#### `torch-spyre env`

Today the bug-report template asks for "environmental details" in free text. The pieces exist but are scattered. PyTorch's `python -m torch.utils.collect_env` covers the OS, Python, compilers and PyTorch build, and says nothing about Spyre. FFDC (`torch_spyre/profiler/_ffdc.py`) has Spyre collectors, but runs them only when a failure is captured, and lists seven environment variables.

`torch-spyre env` prints the `collect_env` output followed by a Spyre section built from the FFDC collectors, so the two cannot drift apart:

* the torch-spyre version or commit, and the path it was imported from;
* whether the card is available;
* every `torch_spyre._inductor.config` value that differs from its default.

The config diff replaces a hand-kept list of variables, because almost every Spyre setting is read into that config. "Default" means the value with no Spyre environment variable set. The config module cannot answer that today, since it records each default after the environment has been read, so `LX_PLANNING=0` looks like the default. `env` gets the reference values by importing the config once in a child process with a scrubbed environment.

`--ffdc` adds the path and failure category of the newest FFDC report. `bisect` and `repeat` write the same report into their output directories, so a result attached to an issue carries its environment.

#### `torch-spyre env --check`

`--check` turns the report into pass/fail checks, and exits non-zero if any fails:

| Check | Catches |
|---|---|
| The imported `torch_spyre` is the checkout in the current directory, or the one the user names | a script that silently imports a different installation |
| `_C.so` was built from the C++ sources now checked out | a stale or borrowed `_C.so` |
| Every object file in `build/` was compiled from the sources and headers now checked out | a mixed build after a branch switch |
| The backend compiler versions found at run time are the ones `_C.so` was built against, and are new enough for the checked-out sources | a build against one deeptools/flex and a run against another, or an installation older than the sources need |

The last three need one build change: the build writes a small `_build_info.json` next to `_C.so`. It holds a hash of the `csrc/` tree, the commit, the backend compiler versions, and for each object file a hash of the sources and headers it was compiled from. The checks compare content hashes, not file times, because file times are what the build trusted when it kept the stale objects.

`bisect`, `compare` and `repeat` run `env --check` before they start.

### One command: `torch-spyre`

All five parts ship as subcommands of one console command installed with the wheel:

```text
torch-spyre bisect run|compare ...
torch-spyre sdsc capture|report|tui|diff ...
torch-spyre compare ... [--intermediates] [--split] [--no-lx]
torch-spyre repeat [-n N] ...
torch-spyre env [--ffdc] [--check]
```

* **Why one command.** The parts call each other: the bisector runs `env --check` and `repeat` before it starts and ends with a capture and a diff. Shipping `sdsc` in the wheel also ties it to the compiler version that wrote the dumps it parses.
* **`sdsc` stays a group.** `report` and `diff` are about plans, so they stay under `sdsc`, where they cannot collide with a `diff` of something else.
* **The command must start without torch.** `sdsc report` and `sdsc diff` are often run on a laptop against a copied capture. `torch_spyre/__init__.py` imports torch, so the command lives in a separate top-level package in the same wheel, `torch_spyre_cli`. It imports neither torch nor torch_spyre at startup; `bisect`, `compare`, `repeat` and `env` import them inside their own subcommands. A test runs `torch-spyre sdsc report` with torch made unimportable.
* **Dependencies stay optional.** `tabulate`, `textual` and `sympy` go in a `tools` extra (`pip install torch-spyre[tools]`), imported lazily. A subcommand whose dependency is missing exits with the install command.

### Rollout

1. **Part B.** #4851 is reworked to add the `torch-spyre` command and the `torch_spyre_cli` package, with `torch-spyre sdsc` as its first subcommand. It goes first because it exists, and because `repeat` and `bisect` call `sdsc capture` and `sdsc diff`.
2. **A1.** The exemption in torch-spyre, with the upstream PyTorch PR opened in parallel. This step is prototyped in draft PR [#6467](https://github.com/torch-spyre/torch-spyre/pull/6467).
3. **Part E.** `env`, `env --check` and the build's `_build_info.json`. The bug-report template asks for `torch-spyre env` output.
4. **Part D, A3, A4.** `torch-spyre repeat`, then repeatable compiles on top of it, then `torch-spyre bisect`.
5. **A2.** One subsystem per PR, each with its "disable all" test, landing in the order LX residency, relayout, work division, fusion, optional passes, coarse tiling. Each is inserted at its place in the A2 search order, which is not the landing order. If #7157 merges first, the four solver subsystems are written against its optimization graph; written before it, they would be written twice.
6. **Part C.** Intermediate hooks in the Spyre wrapper, then `compare --intermediates`; `--split` and `--no-lx` once the fusion and LX residency subsystems exist.
7. **Validation** (see Metrics) and a debugging-guide page, "Debugging a compiler failure with `torch-spyre`".

### Future work

Out of scope here: emitting `trace_structured` from Spyre passes for tlparse; `torch.spyre.Event` timing; a memory snapshot with allocation history; a host-side emulation of Spyre fp16 for exact comparisons; FLOP formulas for Spyre custom ops.

## **Metrics**

* **Correctness on the null case.** `do_bisect` of an always-correct Spyre function returns "no failure found". Met by the A1 prototype.
* **Historical replay.** At least five fixed issues, reproduced by reverting the fix on a branch. For decision-shaped issues (the sliced-intermediate LX address, one fusion defect, and one relayout or division defect still to be chosen), the bisector names the candidate the fix changed. For the others (#4008, the unfold overlapping-view read), it reports `subsystem: none`. In both kinds, `compare --intermediates` marks a buffer the fix changed as the first node with a large local error. #4655 was never a wrong result, so it is checked separately: `sdsc report` on the unfixed compile shows the K page's residency reason.
* **Setup failures caught.** `env --check` catches each setup problem from the Motivation when it is recreated on purpose, and `repeat` reports the multi-worker CP-SAT case.
* **Cost.** Compile-and-run steps and wall time to an answer, per replayed issue. Binary search over 200 buffers needs about 8 runs, but the search first spends one run per backend, one per earlier subsystem and one to count the candidates, so a full search is closer to 30 fresh-process compiles. `--subsystem` cuts that when the failure class is known.
* **Adoption.** Issues filed with a `torch-spyre` result or `env` report attached, counted over the following quarter.

## **Drawbacks**

* **A solver decision cannot be switched off in isolation.** Removing one candidate makes the solver re-plan, so the answer is "the failure needs candidate *m*", and the two plans can differ in more than that candidate. Two interacting decisions give the later of the two.
* **Decision-site instrumentation is permanent code** in the allocator, the planner and the fusion pass. Each site is one call, but a new decision kind that misses it is silently not bisectable. #7157 would reduce the four solver subsystems to one filter on the solve facts; fusion and the optional passes keep their own sites.
* **One-worker CP-SAT is slow on large graphs,** and its plans can differ from production plans. A defect that only appears in a plan the multi-worker search finds is invisible to the bisector; the A3 pre-check reports that case.
* **The A1 patch touches PyTorch internals** until the upstream change lands, and needs re-checking on every PyTorch upgrade.
* **`sdsc` parses formats it does not own.** The smoke test makes a format change a CI failure instead of a silent wrong report.
* **Intermediate hooks cost readbacks.** Every hooked buffer is copied to the host, which is slow on a large graph; with the setting off, the wrapper emits nothing.
* **`--check` can fail on a setup that is fine,** which trains people to ignore it, so each check needs a test that it passes on a clean build.

## **Alternatives**

* **Keep the manual workflow.** It works at the granularity of environment switches and costs days per issue at the granularity of decisions.
* **`git bisect`.** It answers which commit, and only for regressions. Most Spyre compiler issues are a decision that was always wrong for a shape nobody had tried.
* **A torch-spyre bisector written from scratch.** It would duplicate PyTorch's driver, CLI and cache handling, and diverge from upstream.
* **Record and replay the first run's plan, instead of one-worker CP-SAT (A3).** It would keep the production search, but it changes the code path the allocator takes, which is the code under test. One-worker CP-SAT is measured to give identical plans.
* **A Spyre-specific readback mechanism for Part C.** It would work, but the upstream hooks already define the API, the node-name keying and the opt-in setting.
* **Extend tlparse instead of `sdsc`.** tlparse is the right home for pass-by-pass traces, but it does not join the cost model and solver objective to the final plan, and it has no plan diff.

## **Prior Art**

* PyTorch's `CompilerBisector`, the mechanism this RFC builds on. Its subsystem list carries the comment `# TODO - add more - fusions ?`, and Spyre's fusion subsystem is an instance of that.
* PyTorch's intermediate hooks (`torch._inductor.hooks`) and AOTInductor's intermediate value printer, the mechanism Part C builds on.
* PyTorch's accuracy minifier (`TORCHDYNAMO_REPRO_LEVEL=4`), which shrinks a graph to the smallest subgraph that still diverges from eager. Part C reaches a similar answer by comparing every intermediate in one run, without the minifier's replay, which fails on Spyre today.

## **How we teach this**

* **Terminology.** A **decision** is one choice the compiler makes and could have made differently (a residency, a relayout, a division, a fusion). A **subsystem** is a family of decisions the bisector can switch off one at a time. For decisions a solver makes jointly, what is switched off is the **candidate**: the buffer, edge or op the solver was allowed to choose.
* **The debugging guide's order becomes:** reproduce; trust the setup (`env --check`, `repeat`); differential test; find the first wrong value (`compare --intermediates`); find the decision (`bisect`); see what it did (`sdsc diff`); then classify. Each failure class that says "rerun with `X=0`" gains the command that narrows it further.
* **Issue reports.** The checklist's separate version lines become one item, the output of `torch-spyre env`.
* **Contributors.** A new optimization decision registers a subsystem, and a new optional pass declares itself skippable.

## **Unresolved questions**

* **Should `sencores` be a subsystem?** Dropping to one core is a natural first check, but `config.sencores` is frozen at import while the backend compiler reads `SENCORES` (#4248). Proposed: leave it out until that is fixed.
* **Upstream API shape for A1.** A context manager is proposed (see the sketch in A1); PyTorch reviewers may prefer a registration of functions whose compiles the bisector leaves alone, for example a decorator on the function that owns the nested compile.
* **Backend compiler and firmware versions.** Issues often depend on the deeptools and flex builds and the card's firmware, but no torch-spyre API reports them, and the sources declare no minimum version. The fourth check needs both: a supported way to read the installed versions, and a declared minimum to compare them with. Until then, `env` prints the installed package versions it can find and the check is skipped with a note.
* **Command and package names.** `torch-spyre` and `torch_spyre_cli` are proposed. `spyre` is shorter but is taken: `extensions/spyre-cli` installs a `spyre` command (the spyreCode launcher), and `extensions/spyre-bench` installs `spyre-bench`. Both are separate packages under `extensions/`. This RFC keeps its command in the torch-spyre wheel instead, because `bisect`, `compare`, `repeat` and `env` import the compiler they debug and `sdsc` parses that compiler's dumps.
* **Repro extraction and the minifier.** PyTorch's minifier (`TORCHDYNAMO_REPRO_AFTER`) would turn a failure inside a model into a small standalone repro, but it does not work on Spyre today. The `repro.py` it writes does not parse, because the config dump writes Spyre's registered pass object as `<... object at 0x...>`. With that fixed, replaying the graph fails in the same per-op `compile_once` kernels that break the bisector. Making it work is proposed as a follow-up RFC.

## Resolution

TBD.

### Level of Support

TBD.

#### Additional Context

TBD.

### Next Steps

TBD.

#### Tracking issue

TBD.

#### Exceptions

TBD.
