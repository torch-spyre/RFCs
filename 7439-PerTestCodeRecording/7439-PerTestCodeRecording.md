# Per-test code recording for CI test selection and coverage analysis

**Authors:**
* @ashokponkumar

**Tracking issue:** torch-spyre/torch-spyre#7439

> **Status of the code in this document.** Everything below is a design sketch. What has actually been run:
> the recorder core (`sys.monitoring`, restart-based re-arm) as a 150-line prototype on CPU torch with a toy
> backend; the function-entry hook as a benchmark on a toy 300-function library with gcc 11.5; the node-id
> mapping rules and the ClickHouse layout against a real recorded map in a personal sandbox. Not run: the
> two-tool local re-arm path, the run_test.sh / Makefile / workflow edits, the `pack` and ingest code, the
> landing-table + materialized-view insert path, anything on a Spyre card. Phase 0 exists to close that gap
> before any rollout.

## **Summary**

Record, once a day on the full nightly, which code each test runs (Python functions, optionally lines; C++
functions), store it in the shared v2 ClickHouse schema, and make that one dataset serve several consumers:
test selection, plain coverage reports, "which tests cover function F", and dead or redundant test analysis.

The recorder is a small extension, `extensions/spyre-coverage`, in this repo. It plugs into the existing
`run_test.sh` / `make tests` entry point with a `--record <dir>` flag, so every CI cell that runs
`make tests TEST_TYPE=...` records the same way. hf-adapters and spyre-inference install the same extension
(`pip install "git+https://github.com/torch-spyre/torch-spyre@main#subdirectory=extensions/spyre-coverage"`,
as they already do for `clickhouse-ingest`) and prefix their test command.

This RFC defines the data, the collector, the integration points and the storage. It does not define a
selection policy (what may be skipped); that is a follow-up RFC that consumes this data.

## **Motivation**

CI today skips tests with path filters: everything or nothing. There is no record of which code a test
exercises, so a change to one function cannot be mapped to the tests that can see it, and the same question
("what covers this code?") is answered ad hoc by each repo.

Three things make a shared, standard-shaped recording worth having:

* **One dataset, several uses.** Selection needs per-test, per-function data. Coverage reports need the union.
  "Which tests cover `lowering.py::foo`" needs the reverse index. All three are views of the same rows.
* **Three repos run the same tests differently.** torch-spyre, hf-adapters and spyre-inference each have a
  runner. A recorder that hooks the *process* (not a runner) works in all three, and the data keys on
  `(component, classname, name)`, which is already the identity v2 uses across them.
* **Stock tools cannot do it at an acceptable cost.** Measured on CPU proxy workloads (Python 3.12,
  coverage.py 7.18): the fast `sys.monitoring` core with no contexts costs +2% on a Python-heavy suite and
  +15% to +46% on torch-heavy ones, and gives per-file data only. Per-test contexts
  (`dynamic_context = test_function`) make coverage.py print `Can't use core=sysmon: it doesn't yet support
  dynamic contexts` and fall back to the slow tracer: +15% and +106% on the same workloads.

Why not just record at coarser grain? An offline replay of historical changes against a prototype map showed
function grain within about one point of line grain in tests selected, file grain a few points worse, and
test-file or CI-leg grain 10 to 20 points worse; and that file-level rows are nearly useless on their own,
because import-time code (`<module>`) runs for every test. So function grain is the default.

About 10% of commits to `main` touch `torch_spyre/csrc` (111 of 1,116 since 2026-09-21), so C++ matters but
is not the first milestone.

## **Proposed Implementation**

### Terminology

* **Recording**: the files one run writes: one JSONL file per Python process plus a manifest.
* **Context**: what the recorder attributes code to: a test, a shared fixture, "before the first test", or a
  child process.
* **Grain**: function (default), line (opt-in), or C++ function.
* **Attribution**: `own` (ran inside the test's window), `shared` (ran in a fixture other tests also use),
  `before` (import time and anything before the first test). The recorder reports; the consumer decides what
  `shared` and `before` mean for soundness.
* **Map**: the stored per-test, per-function table in ClickHouse.

### Architecture

```text
 make tests TEST_TYPE=...          hf-adapters / spyre-inference runners
   run_test.sh --record DIR           spyre-coverage record DIR -- <their command>
          \                                  /
           v                                v
   spyre-coverage record  (sets env; preflight; execs the command; exit code is the command's)
          |
          |  every Python process (sitecustomize) + pytest plugin: one JSONL line per context
          v
   DIR/manifest.json  DIR/<pid>.jsonl ...  (+ C++ function addresses when the traced build is used)
          |
          |  CI uploads DIR as an artifact (7 days)
          v
   push-coverage-to-clickhouse (workflow_run): spyre-coverage pack  ->  spyre-clickhouse-ingest coverage
          v
   ClickHouse spyre_v2: coverage_runs, coverage_tests, code_symbols, test_coverage (+ views)
          v
   consumers: selection policy (later RFC), coverage reports, reverse lookups, exporters (coverage.py data)
```

### Where things live

New and changed files, by repository. `(new)` is a new file, `(chg)` an edit shown as a diff below.

```text
torch-spyre/
├── extensions/
│   ├── spyre-coverage/                          (new)  the collector, installable on its own
│   │   ├── README.md
│   │   ├── pyproject.toml                       stdlib-only runtime; `pack` extra needs `regex`
│   │   ├── docs/
│   │   │   ├── format.md                        recording format v1 (normative)
│   │   │   └── recording.schema.json            JSON Schema of one JSONL line and of manifest.json
│   │   ├── spyre_coverage/
│   │   │   ├── __init__.py
│   │   │   ├── __main__.py                      python -m spyre_coverage {record|pack|export}
│   │   │   ├── cli.py                           record / pack / export
│   │   │   ├── env.py                           every env var name, one place
│   │   │   ├── recorder.py                      sys.monitoring core (stdlib only, never raises)
│   │   │   ├── plugin.py                        pytest plugin: test boundaries, fixtures, outcomes
│   │   │   ├── startup/sitecustomize.py         loads the recorder into every child process
│   │   │   ├── caches.py                        per-test cache folders
│   │   │   ├── cxx.py                           reads the C++ hook through ctypes
│   │   │   ├── manifest.py                      commit, image, host, command, roots
│   │   │   ├── symbols.py                       AST function table with line spans; nm table for C++
│   │   │   ├── nodeid.py                        pytest node id -> (classname, name)
│   │   │   ├── pack.py                          recording -> upload payload
│   │   │   └── export.py                        payload / ClickHouse -> coverage.py data
│   │   └── tests/                               toy package + pytester; fork, xdist, torchrun smoke
│   └── clickhouse-ingest/
│       ├── schema/91-coverage.sql               (new)  tables, landing table, MV
│       ├── schema/92-coverage-views.sql         (new)  two views
│       ├── spyre_clickhouse_ingest/coverage.py  (new)  payload -> rows
│       ├── spyre_clickhouse_ingest/__main__.py  (chg)  add the `coverage` command
│       ├── docs/schemas/coverage.upload.schema.json   (new)
│       └── tests/test_coverage.py               (new)  chdb
├── tests/oot_framework/run_test.sh              (chg)  --record flag
├── Makefile                                     (chg)  RECORD_DIR
├── setup.py                                     (chg)  TORCH_SPYRE_COVERAGE_BUILD=1
├── torch_spyre/csrc/coverage_hook.cpp           (new)  the hook, built as libspyre_cov_hook.so only with that build flag
├── .github/actions/run-test-suite/action.yml    (chg)  record_dir input
├── .github/workflows/_test_matrix.yaml          (chg)  record input, traced build job, artifact upload
├── .github/workflows/runtests_nightly.yaml      (chg)  record: true
├── .github/workflows/push-coverage-to-clickhouse.yaml  (new)  workflow_run ingest
└── docs/source/user_guide/test_recording.md     (new)

hf-adapters/, spyre-inference/                   (later PRs, phase 3; see "Use in hf-adapters and spyre-inference")
├── .github/actions/install-spyre-coverage/action.yml   (new) pip install from torch-spyre@main
└── .github/workflows/<their test workflow>.yml         (chg) recorded step + artifact upload on the daily run
```

Repository rules the new code follows: Apache 2.0 header on every file, 88-column ruff, mypy clean,
`import regex` and never `import re` (the recorder itself needs no regex), DCO sign-off, and
`pre-commit run --all-files` before the PR.

### The recording format (v1)

`manifest.json`, written by `record` before it starts the command:

```json
{
  "v": 1,
  "tool": "spyre-coverage 0.1.0",
  "started": "2026-12-22T01:00:03Z",
  "command": ["bash", "tests/run_test.sh", "tests/configs/..."],
  "level": "functions",
  "caches_isolated": true,
  "python": "3.12.12",
  "host": "runner-123",
  "image": "<$SPYRE_COVERAGE_IMAGE, if set>",
  "roots": [
    {"repo": "torch-spyre", "path": "/work/torch-spyre", "sha": "abc123...", "dirty": []},
    {"repo": "hf-adapters", "path": "/work/.venv/lib/python3.12/site-packages/hf_adapters",
     "sha": null, "version": "0.9.1"}
  ],
  "libs": [{"name": "_C.so", "build_id": "b3a9..."}],
  "blobs": "blobs.json"
}
```

One JSONL file per process, `<dir>/<pid>.jsonl`. The first line is a header
`{"h":1,"pid":..,"ppid":..,"py":"3.12.12"}`. Every other line is one context:

```json
{"t": "tests/test_x.py::TestA::test_b[spyre-float16]", "k": "test",
 "f": {"/work/torch-spyre/torch_spyre/_inductor/lowering.py": ["lower_add", "pick_kernel"]},
 "fx": ["tests/conftest.py::device"], "o": "passed", "cxx": {"_C.so": [4096, 8192]}, "lost": 0}
```

* `k` is `test`, `fixture` (a shared fixture's setup, keyed by fixture), `before`, `child` or `exit`.
* `f` maps a file to the qualified names of the functions that ran; with `level=lines` there is also `l`
  (file to line numbers).
* `fx` lists the shared (non-function-scope) fixtures the test used, so a consumer can add the fixture
  contexts' code to the test.
* `cxx` maps a traced library to function offsets from its load base; `lost` counts what the hook could not
  place, so absence is never claimed when `lost > 0`.
* Paths are absolute in the recording and made repo-relative by `pack` using `roots`.
* `blobs.json` (written next to the manifest) maps every in-root file to its **git blob hash** (`sha1("blob <size>\0" + bytes)`),
  computed from the file bytes at record time. It needs no git checkout, so it works for code installed as a wheel, and
  it is the exact-match key for freshness: a consumer compares the recorded blob with the blob of the file at the commit it asks
  about, and a match means the recorded behaviour is of that exact source.
* No argument values, environment, tensor data or file contents are recorded. Phase 1 does not record files
  read, programs started, dependency functions or kernel launches.

### The collector

#### `recorder.py` (Python 3.12 or later; stdlib only)

Two `sys.monitoring` tools. Tool `FIRST` watches every function's first call, anywhere, once: code outside
the roots is disabled for good (never re-armed, so torch's thousands of functions cost nothing after the
first call). Code inside the roots is handed to tool `AGAIN`, which watches it per context and is re-armed
between contexts by toggling that code object's local events, not by `restart_events()`, which would
re-enable the out-of-root code as well. (The restart-based variant is what the prototype measured; the
local toggle is the intended design and is a Phase 0 item.)

```python
"""Per-test code recorder on sys.monitoring. Stdlib only; never raises into the program it watches."""

import atexit
import contextlib
import json
import os
import sys

mon = sys.monitoring
E = mon.events
DISABLE = mon.DISABLE
FIRST, AGAIN = 3, 4  # tool ids; 0 debugger, 1 coverage.py, 2 profiler, 5 optimizer by convention
NAME = "spyre_coverage"

_out = None  # recording directory, None when not recording
_roots: tuple = ()
_lines = False
_rearm_by = "local"  # or "restart": the simple fallback, re-arms out-of-root code too
_cur: dict = {}  # id(code) -> code that ran in the current context (id: equal bodies compare equal)
_cur_lines: set = set()  # (id(code), line) at level lines
_ctx = ["before", None]  # [kind, key] of the current context
_pid = None


def _first(code, offset):
    """Global PY_START, once per code object ever."""
    try:
        if code.co_filename.startswith(_roots):
            mon.set_local_events(AGAIN, code, E.PY_START | (E.LINE if _lines else 0))
            _cur[id(code)] = code
    except Exception:
        pass
    return DISABLE


def _again(code, offset):
    _cur[id(code)] = code
    return DISABLE


def _line(code, line):
    _cur_lines.add((id(code), line))
    return DISABLE


def start(out, roots, lines=False, rearm="local"):
    """Idempotent. Returns True if recording. Never raises."""
    global _out, _roots, _lines, _rearm_by, _pid
    try:
        if _out is not None:
            return True
        if mon.get_tool(FIRST) or mon.get_tool(AGAIN):
            return False  # another tool holds our ids: record nothing rather than fight it
        mon.use_tool_id(FIRST, NAME)
        mon.use_tool_id(AGAIN, NAME + ", per context")
        mon.register_callback(FIRST, E.PY_START, _first)
        mon.register_callback(AGAIN, E.PY_START, _again)
        if lines:
            mon.register_callback(AGAIN, E.LINE, _line)
        mon.set_events(FIRST, E.PY_START)
        _out, _roots, _lines, _rearm_by, _pid = out, tuple(roots), lines, rearm, os.getpid()
        os.makedirs(out, exist_ok=True)
        _append({"h": 1, "pid": _pid, "ppid": os.getppid(), "py": sys.version.split()[0]})
        atexit.register(_at_exit)
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=_after_fork)
        _label_from_parent()
        return True
    except Exception:
        return False


def _append(rec):
    try:
        with open(os.path.join(_out, f"{os.getpid()}.jsonl"), "a") as fh:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except Exception:
        pass


def _rearm():
    codes = list(_cur.values())
    if _rearm_by == "restart":
        mon.restart_events()
    else:
        for code in codes:
            ev = mon.get_local_events(AGAIN, code)
            mon.set_local_events(AGAIN, code, 0)  # off and on: an event is new only where it was off
            mon.set_local_events(AGAIN, code, ev)
    _cur.clear()
    _cur_lines.clear()


def flush(**extra):
    """Write the current context and re-arm for the next."""
    if _out is None:
        return
    try:
        by_file: dict = {}
        for code in _cur.values():
            by_file.setdefault(code.co_filename, set()).add(code.co_qualname)
        rec = {"t": _ctx[1], "k": _ctx[0], "f": {p: sorted(q) for p, q in by_file.items()}}
        if _lines:
            lines: dict = {}
            for cid, line in _cur_lines:
                lines.setdefault(_cur[cid].co_filename, []).append(line)
            rec["l"] = {p: sorted(set(v)) for p, v in lines.items()}
        rec.update(extra)
        _append(rec)
    except Exception:
        pass
    finally:
        try:
            _rearm()
        except Exception:
            pass


def switch(kind, key):
    """Close the current context and open another."""
    flush()
    _ctx[:] = [kind, key]


@contextlib.contextmanager
def region(kind, key):
    """A shared fixture's setup: its code is that fixture's, not the test's that happened to run it first."""
    outer = list(_ctx)
    switch(kind, key)
    try:
        yield
    finally:
        flush()
        _ctx[:] = outer


def _label_from_parent():
    """A child process takes its context from PYTEST_CURRENT_TEST: '<nodeid> (call)'."""
    cur = os.environ.get("PYTEST_CURRENT_TEST")
    if cur and os.environ.get("SPYRE_COVERAGE_CHILD") == "1":
        _ctx[:] = ["child", cur.rsplit(" (", 1)[0]]


def _after_fork():
    global _pid
    _cur.clear()
    _cur_lines.clear()
    _pid = os.getpid()
    _append({"h": 1, "pid": _pid, "ppid": os.getppid(), "py": sys.version.split()[0]})
    _label_from_parent()
    # fork children leave through os._exit, so atexit never runs: flush from multiprocessing's own hook
    try:
        from multiprocessing import util

        util.register_after_fork(_after_fork, lambda _o: util.Finalize(None, _at_exit, exitpriority=100))
    except Exception:
        pass


def _at_exit():
    if _out is not None and _ctx[0] in ("child", "before"):
        flush()
```

Measured behaviour of the prototype this is adapted from (CPU torch 2.16, Python 3.12.12): each distinct
function a test touches costs about 2 µs per test; the call to re-arm is not the cost (1.3 to 7.6 µs even with
50,000 code objects disabled). LINE events cost 2.3x at 100 functions and 11x at 1,000, so lines are opt-in.
Popen, spawn, fork (with the fork hook above), `pytest-xdist -n 2` and `torchrun` ranks all recorded.

#### `plugin.py` (loaded with `PYTEST_PLUGINS=spyre_coverage.plugin`)

```python
"""pytest side: test boundaries, shared fixtures, outcomes. Does nothing where the recorder is off."""

import pytest

from . import caches, recorder

_outcomes: dict = {}


def pytest_configure(config):
    config._spyre_cov = recorder._out is not None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if not getattr(item.config, "_spyre_cov", False):
        yield
        return
    try:
        # the JUnit XML carries the node id, so ingest joins by it and not by a name guess
        item.user_properties.append(("coverage.nodeid", item.nodeid))
        caches.next_test()
        recorder.switch("test", item.nodeid)
        recorder._ctx_fixtures = _shared_fixtures(item)
    except Exception:
        pass
    yield
    try:
        recorder.flush(fx=getattr(recorder, "_ctx_fixtures", []), o=_outcomes.pop(item.nodeid, None))
    except Exception:
        pass


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    if getattr(request.config, "_spyre_cov", False) and fixturedef.scope != "function":
        with recorder.region("fixture", f"{fixturedef.baseid}::{fixturedef.argname}"):
            yield
    else:
        yield


def pytest_runtest_logreport(report):
    if report.outcome != "passed" or (report.when == "call" and report.nodeid not in _outcomes):
        _outcomes.setdefault(report.nodeid, report.outcome)


def _shared_fixtures(item):
    info = getattr(item, "_fixtureinfo", None)
    defs = [d for ds in info.name2fixturedefs.values() for d in ds] if info else []
    return sorted({f"{d.baseid}::{d.argname}" for d in defs if d.scope != "function"})
```

#### `startup/sitecustomize.py` (a folder put on `PYTHONPATH` by `record`)

Every process the tests start records, including `subprocess`, `multiprocessing`, xdist workers and torchrun
ranks. It must chain to any `sitecustomize` it hides and must never stop a process starting.

```python
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("SPYRE_COVERAGE") and sys.version_info >= (3, 12):
    try:
        from spyre_coverage import env, recorder

        recorder.start(os.environ["SPYRE_COVERAGE"], env.roots(), env.lines(), env.rearm())
    except BaseException as e:  # a recording that cannot start is no reason for a process not to
        if isinstance(e, KeyboardInterrupt):
            raise

# the sitecustomize this one hid, if any, runs as it would have
path = sys.path[:]
sys.path[:] = [p for p in path if os.path.abspath(p) != HERE]
sys.modules.pop("sitecustomize", None)
try:
    import sitecustomize  # noqa: F401
except ImportError as e:
    if e.name != "sitecustomize":
        raise
finally:
    sys.path[:] = path
```

#### `caches.py`: per-test cache isolation

A warm inductor cache hides lowering code, both from the recording and from the test itself (verified: a
mutated lowering still passed against a cache warmed by the old code and failed against an empty one). So a
recorded test gets its own empty cache folders, removed at exit.

```python
import atexit
import os
import shutil
import tempfile

CACHES = {
    "TORCHINDUCTOR_CACHE_DIR": "torch",
    "TRITON_CACHE_DIR": "triton",
    "VLLM_CACHE_ROOT": "vllm",
}
_base = None
_n = 0


def next_test():
    global _base, _n
    if os.environ.get("SPYRE_COVERAGE_CACHES", "1") != "1":
        return
    if _base is None:
        _base = tempfile.mkdtemp(prefix="spyre-coverage-caches-")
        atexit.register(shutil.rmtree, _base, True)
    _n += 1
    for var, name in CACHES.items():
        os.environ[var] = os.path.join(_base, str(_n), name)
```

This is the dominant cost for some suites (a recorded run loses any shared compile cache), which is why it is
a flag and why the nightly, not every PR, records.

#### `cli.py`: `spyre-coverage record <dir> -- <command...>`

`record` prepares the environment, checks it can record, then replaces itself with the command, so signals,
stdin and the exit code are the command's. If anything fails before that, the command runs unrecorded.

```python
def record(args):
    out = os.path.abspath(args.dir)
    env = dict(os.environ)
    env.update(
        SPYRE_COVERAGE=out,
        SPYRE_COVERAGE_ROOTS=os.pathsep.join(default_roots(args.roots)),
        SPYRE_COVERAGE_LEVEL=args.level,
        PYTHONPATH=os.pathsep.join(filter(None, [STARTUP, env.get("PYTHONPATH")])),
        PYTEST_PLUGINS=",".join(filter(None, [env.get("PYTEST_PLUGINS"), "spyre_coverage.plugin"])),
    )
    if sys.version_info < (3, 12) or not _preflight(env):
        print("spyre-coverage: not recording (needs Python 3.12 and a working recorder)", file=sys.stderr)
        os.execvp(args.command[0], args.command)
    os.makedirs(out, exist_ok=True)
    write_manifest(out, args)  # manifest.json and blobs.json
    os.execvpe(args.command[0], args.command, env)


def _preflight(env):
    """One recorded Python, bounded: if it crashes, hangs or prints anything, nothing records."""
    try:
        p = subprocess.run(
            [sys.executable, "-c", "pass"], env=env, timeout=float(env.get("SPYRE_COVERAGE_TIMEOUT", "60")),
            capture_output=True,
        )
    except Exception:
        return False
    return p.returncode == 0 and not p.stdout and not p.stderr
```

`default_roots` is the git root of the current directory plus the install folders of `torch_spyre`,
`hf_adapters` and `spyre_inference` that `importlib.util.find_spec` finds.

### C++ recording (opt-in, gcc)

CI builds with gcc (the dev image installs `gcc`, `gcc-c++`; torch's `CppExtension` picks the default
compiler), so SanitizerCoverage's cheap clang-only per-function mode is not available. GCC supports only
`trace-pc` there. Measured on a toy library of 300 functions, gcc 11.5, per-test, exact function sets in all
500 tests for every technique:

| Technique | call-heavy loop | branch-heavy loop | reset | read | per test |
|---|---|---|---|---|---|
| `-fsanitize-coverage=trace-pc` + hook | +283% | +1473% | 2.6 µs | 38 µs | 7.6 KB |
| `-finstrument-functions` + epoch hook | +199% | about 0% | 0.8 µs | 3.7 µs | 534 B |
| gcov, non-atomic, in-process | about 0% | +129% | 4.8 µs | 8.8 µs | 275 B |
| gcov, atomic | +415% | +507% | 6 µs | 20 µs | 275 B |

The call-heavy loop is nothing but tiny calls, so it overstates real cost; the real-extension number is a
Phase 0 item. This RFC picks `-finstrument-functions` with an epoch hook: function granularity is what
selection needs, and the per-test read is a few microseconds. The GCC manual documents that functions expanded
inline are instrumented as if they were entered (addressable copies must exist); Phase 0 verifies that on
the real build, because if inlined functions were missed the hook would under-report.

Build switch, in `setup.py` next to the existing `EXTRA_CXX_FLAGS`:

```diff
 EXTRA_CXX_FLAGS = ["-g", "-Wall", "-Wno-deprecated", "-std=c++20"]
+# Opt-in function-entry tracing for per-test code recording (extensions/spyre-coverage). Off by default.
+if os.environ.get("TORCH_SPYRE_COVERAGE_BUILD") == "1":
+    EXTRA_CXX_FLAGS += [
+        "-finstrument-functions",
+        "-finstrument-functions-exclude-file-list=/usr/include,/usr/lib/gcc,site-packages/torch/include",
+    ]
```

and the hook is built as its own small shared library, `libspyre_cov_hook.so`, shipped with the traced wheel and
listed as a dependency (`DT_NEEDED`) of every traced library. One hook object means **one epoch table for all
traced libraries**, so a native library that is not part of this repository can opt in with the same two
flags and report into the same per-test set. A process that does not use the recorder still loads it (an
empty `enter` call per function entry), and no `LD_PRELOAD` is needed:

```cpp
// torch_spyre/csrc/coverage_hook.cpp -- built only with TORCH_SPYRE_COVERAGE_BUILD=1.
// One bit per function and test: a slot remembers the epoch it was last seen in, so a repeat is one load.
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {
constexpr unsigned kSlots = 1u << 20;
std::atomic<uintptr_t> pc[kSlots];
std::atomic<unsigned> at[kSlots];
std::atomic<unsigned> epoch{1}, lost{0};
// slots first seen in an epoch, so reading them is no scan; two lists by epoch parity
std::atomic<unsigned> touched[2][kSlots], count[2];
}  // namespace

extern "C" {
__attribute__((no_instrument_function)) void __cyg_profile_func_exit(void*, void*) {}

__attribute__((no_instrument_function)) void __cyg_profile_func_enter(void* fn, void*) {
  const uintptr_t p = reinterpret_cast<uintptr_t>(fn);
  const unsigned now = epoch.load(std::memory_order_relaxed);
  unsigned i = (static_cast<unsigned>(p) * 2654435761u) & (kSlots - 1);
  for (int n = 0; n < 64; n++, i = (i + 1) & (kSlots - 1)) {
    uintptr_t had = pc[i].load(std::memory_order_relaxed);
    if (!had && pc[i].compare_exchange_strong(had, p)) had = p;
    if (had != p) continue;
    if (at[i].load(std::memory_order_relaxed) == now || at[i].exchange(now) == now) return;
    unsigned k = count[now & 1].fetch_add(1);
    if (k < kSlots) touched[now & 1][k].store(i);
    if (k >= kSlots || epoch.load() != now) lost.fetch_add(1);  // late or full: counted, never silent
    return;
  }
  lost.fetch_add(1);  // a full neighbourhood
}

unsigned spyre_cov_lost() { return lost.load(); }

// Ends the epoch and returns the function addresses seen in it: how many, the first `max` in `out`.
// One thread calls it, between tests.
__attribute__((no_instrument_function)) size_t spyre_cov_switch(uintptr_t* out, size_t max) {
  const unsigned was = epoch.load();
  count[(was + 1) & 1].store(0);
  epoch.fetch_add(1);
  const unsigned k = count[was & 1].load();
  size_t n = 0;
  for (unsigned j = 0; j < k && j < kSlots; j++, n++)
    if (n < max) out[n] = pc[touched[was & 1][j].load()].load();
  return n;
}
}
```

`cxx.py` reads it once per test through `ctypes.CDLL(None)` (the symbols are in the already loaded
`_C.so`), turns each address into an offset from the library's load base using `/proc/self/maps`, and writes
`{"cxx": {"<library>": [offsets]}, "lost": n}`, one key per traced library (the hook records absolute addresses; the reader maps each to its library from `/proc/self/maps`) into the test's record. `pack` turns offsets into demangled names
with `nm -S --defined-only -C` and a binary search over the symbol table, checked against the `build_id`
in the manifest so a rebuilt library can never be decoded with the wrong table.

### Channels: adding kinds of data later without redesign

What is recorded is a set of independent **channels**, switched on by a flag. The first release ships
`functions` (default), `lines`, `cxx_functions` and `libs`; call edges, durations, files read, programs started and
kernel launches are designed for here but built only when a consumer needs them. Adding one then means a new
recorder module, a new payload key and, for a new shape, one new table, with no change to what exists.

**Selection.** `SPYRE_COVERAGE_CHANNELS=functions,lines` (also `--channels`). Default `functions`
(`cxx_functions` is added when the traced build is present). The old `level=lines` is `functions,lines`.
Expensive channels can be limited to some tests: `--channels edges,durations --only-tests <file of node ids>`,
so a profile of one leg or one test never costs the nightly.

**In the recording.** Each channel owns one key in a record (`f` functions, `l` lines, `cxx` C++ functions, `lb` shared libraries loaded;
later `e` edges, `d` durations, `r` files read, `p` programs, `k` kernels). The header line and
`manifest.json` list the enabled channels and each one's own `v`. Rules that keep it extensible:

* A format version only adds keys; a reader ignores keys it does not know and never fails on them.
* A channel's recorder is a module with `start()`, `begin(ctx)`, `end(ctx) -> dict` and `stop()`; the
  recorder core only loops over the enabled modules. `functions` and `lines` are the first two.
* Each module declares its own tool ids and cost, and `record` refuses combinations that cannot share
  (for example `edges` and `functions` both want call events, so `edges` implies the function data).

**In the schema.** Channels are grouped by shape, and a shape has one table:

| Shape | Channels | Table | Row |
|---|---|---|---|
| Set of ids | `functions`, `lines`, `cxx_functions`, `libs`, later `files`, `kernels` | `test_coverage` (exists above) | per (run, test, file, channel): bitmap of symbol ids or line numbers |
| Edges | later `edges` | `test_edges` (reserved) | per (run, test, caller_id, callee_id): `calls` |
| Durations | later `durations` | `test_timing` (reserved) | per (run, test, symbol_id): `calls`, `total_ns`, `self_ns`, `max_ns` |

A new channel of an existing shape is a new `channel` value, so it needs no DDL. A new shape adds one
table, with the same keys (`run_id`, `test_ord`, `code_repo`, `code_sha`, and `symbol_id` from
`code_symbols`), so ids stay comparable across all channels and a profile and a coverage map join. The two
reserved tables are sketched, not created:

```sql
-- reserved, created with the edges channel
CREATE TABLE test_edges (ts DateTime, run_id UUID, test_ord UInt32, code_repo LowCardinality(String),
    code_sha LowCardinality(String), caller_id UInt32, callee_id UInt32, calls UInt64, path String)
ENGINE = MergeTree PARTITION BY toYYYYMM(ts) ORDER BY (code_repo, path, run_id, test_ord);
-- reserved, created with the durations channel
CREATE TABLE test_timing (ts DateTime, run_id UUID, test_ord UInt32, code_repo LowCardinality(String),
    code_sha LowCardinality(String), path String, symbol_id UInt32, calls UInt64,
    total_ns UInt64, self_ns UInt64, max_ns UInt64)
ENGINE = MergeTree PARTITION BY toYYYYMM(ts) ORDER BY (code_repo, path, run_id, test_ord);
```

**`libs`.** One entry per shared library the test process had mapped, read once per process at exit from the loader's
memory map (Linux), so it costs nothing per test. Ids are `code_symbols` rows of kind `lib`. It is the coarsest evidence that a test
reaches a native library, available without building that library with the hook.

**Bridges between libraries (reserved).** A static link from code in one library or repository to code in another (a native
function calling an exported function of a lower library, a Python import of another package) is a different shape from a
per-test set, so it gets its own table when a consumer needs it, keyed like `code_symbols`:

```sql
-- reserved, created when a consumer needs it
CREATE TABLE code_bridges (ts DateTime, kind LowCardinality(String),   -- call | reloc | py_import
    src_repo LowCardinality(String), src_sha LowCardinality(String), src_path String, src_symbol_id UInt32,
    dst_repo LowCardinality(String), dst_sha LowCardinality(String), dst_path String, dst_symbol_id UInt32,
    provenance LowCardinality(String))
ENGINE = MergeTree PARTITION BY toYYYYMM(ts) ORDER BY (dst_repo, dst_path, dst_symbol_id);
```

**In ingest.** `coverage_runs.channels` records what a run has, so a reader asks for a channel and can
tell "not recorded" from "recorded and empty". The ingest keeps a small registry `channel -> (shape,
table)`; a payload with a channel it does not know is rejected (exit code 2) and not dropped, so a recorder
that is newer than the ingest fails loudly. Each new channel adds its registry entry, its `pack` function and
its JSON Schema fragment in `coverage.upload.schema.json`.

**Cost of a channel.** `functions` is the measured cheap one. `lines` and anything that keeps events on
(`edges`, `durations`) cost an order of magnitude more per touched function, so they are opt-in and
per-test selectable, and a run that enables one is never the nightly default.

### Joining the recording to test identity

The v2 schema derives `test_case_id` from `(component, classname, name, identity tags)` and takes those from
JUnit XML. The recorder sees pytest node ids. Two layers make the join safe:

1. **Exact.** The plugin adds a JUnit property `coverage.nodeid` to every test (`item.user_properties`), so
   the ingest joins by node id read from the same run's XML. `run_test.sh` merges shards: Phase 0 checks the
   property survives the merge.
2. **Fallback, measured.** Against a real map of 32,460 torch-spyre node ids, three rules matched 98.6%
   of ids against the dev `test_cases` table (the rest looked like gaps in the dev sample; a sample of 200 of
   the unmatched ids all matched in prod): (a) path to dotted module, plus class, plus name with `[params]`
   verbatim, 92.1%; (b) ids with no directory resolved by classname suffix, 94.8%; (c) class suffix `SPYRE`
   to `PRIVATEUSE1`, 98.6%.

```python
# spyre_coverage/nodeid.py
def split(nodeid: str):
    """Split on '::' only before the first '[': params may contain '::' (e.g. [aten::abs_])."""
    head, bracket, params = nodeid.partition("[")
    path, *parts = head.split("::")
    name = parts[-1] + (bracket + params if bracket else "")
    return path, parts[:-1], name


def classname_and_name(nodeid: str):
    path, classes, name = split(nodeid)
    module = path.removesuffix(".py").replace("/", ".")
    return ".".join([module, *classes]), name


def device_suffix(classname: str) -> str:
    return classname[: -len("SPYRE")] + "PRIVATEUSE1" if classname.endswith("SPYRE") else classname
```

Do not recompute `test_case_id` from the triple: 6.9% of prod torch-spyre triples have more than one id
because identity tags are hashed in. Resolve it through `test_case_runs` on `(component, classname, name)`.

### Storage

Tables go in the shared v2 schema (`extensions/clickhouse-ingest/schema/91-coverage.sql`), applied by the
existing `apply_schema` path and verified with the sandbox's `schema_diff` / `verify_schema` before the PR.

A dedicated header table is used, not a new `artifact_results.result_kind`. The constraint
`chk_result_kind` rejects an unknown kind (verified), and the schema README records that earlier new kinds
needed edits to several reader views; a separate table touches no existing reader.

```sql
-- One row per recorded run: what was recorded and how healthy it is.
CREATE TABLE IF NOT EXISTS coverage_runs
(
    ts           DateTime DEFAULT now(),
    run_id       UUID,                           -- the test run it belongs to (same derivation as test_case_runs)
    artifact_id  UUID,                           -- WHAT was tested
    component    LowCardinality(String),         -- the test side: torch-spyre | hf-adapters | spyre-inference
    test_type    LowCardinality(String),
    tool         LowCardinality(String),         -- spyre-coverage version
    channels     Array(LowCardinality(String)),  -- what this run recorded, e.g. ['functions','cxx_functions']
    caches_isolated Bool,
    tests        UInt32,                         -- tests with a healthy record
    tests_total  UInt32,                         -- tests the run collected
    unmapped     UInt32 DEFAULT 0,               -- recorded names the symbol table could not place
    cxx          Bool DEFAULT false,
    props        Map(LowCardinality(String), String),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (component, test_type, run_id);

-- One row per (run, test): the join to test identity, and the attribution facts.
CREATE TABLE IF NOT EXISTS coverage_tests
(
    ts           DateTime DEFAULT now(),
    run_id       UUID,
    test_ord     UInt32,                         -- small integer used by test_coverage: the uuid was 67% of its size
    test_case_id UUID,
    nodeid       String,
    outcome      LowCardinality(String),
    weak         Bool DEFAULT false,             -- a child process did not record, or the hook lost blocks
    fixtures     Array(String)                   -- shared fixtures it used: their contexts are attributed to it too
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (run_id, test_ord)
TTL ts + INTERVAL 30 DAY;                        -- 30 days proposed, see Unresolved questions

-- The symbols of a file at a commit, in a fixed order, with their line spans.
CREATE TABLE IF NOT EXISTS code_symbols
(
    code_repo  LowCardinality(String),
    code_sha   LowCardinality(String),
    path       String,                           -- repo-relative; C++: lib:<name>
    symbol_id  UInt32,                           -- rank in the file's sorted symbol list
    symbol     String,                           -- qualified name; C++: demangled
    kind       LowCardinality(String),           -- py | cxx | cxx_export | lib
    blob_sha   String DEFAULT '',                -- git blob hash of the file as recorded; '' if unknown
    line_start UInt32 DEFAULT 0,                 -- a diff's changed lines map to symbols without re-parsing
    line_end   UInt32 DEFAULT 0
)
ENGINE = MergeTree
ORDER BY (code_repo, code_sha, path, symbol_id);

-- Detail: per (run, test, file), the symbols that ran as a bitmap. Path-major sort: lookups by file prune.
CREATE TABLE IF NOT EXISTS test_coverage
(
    ts        DateTime DEFAULT now(),
    run_id    UUID,
    test_ord  UInt32,
    code_repo LowCardinality(String),            -- the CODE side: a hf-adapters test also covers torch_spyre
    code_sha  LowCardinality(String),
    path      String,
    attr      LowCardinality(String),            -- own | shared | before
    channel   LowCardinality(String),            -- functions | lines | cxx_functions | (later set channels)
    ids       AggregateFunction(groupBitmap, UInt32)   -- symbol_ids (functions) or line numbers (lines)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (code_repo, path, channel, run_id, test_ord)
TTL ts + INTERVAL 30 DAY;

-- Landing table: ingest inserts plain arrays; the MV builds the bitmaps server-side.
CREATE TABLE IF NOT EXISTS test_coverage_in
(
    ts DateTime DEFAULT now(), run_id UUID, test_ord UInt32, code_repo LowCardinality(String),
    code_sha LowCardinality(String), path String, attr LowCardinality(String),
    channel LowCardinality(String), ids Array(UInt32)
) ENGINE = Null;

CREATE MATERIALIZED VIEW IF NOT EXISTS test_coverage_mv TO test_coverage AS
SELECT ts, run_id, test_ord, code_repo, code_sha, path, attr, channel, bitmapBuild(ids) AS ids
FROM test_coverage_in;
```

Measured in a sandbox with a real map (32,460 tests, function and line grain, 6.3M detail rows):

| Layout | Rows | Compressed |
|---|---|---|
| bitmap `test_coverage` (functions and lines), channel layout of this RFC, integer test ordinal | 12.0M | 95 MB |
| bitmap, earlier layout (functions and lines in one row, `test_case_id` uuid) | 6.3M | 144 MB |
| naive one row per (test, function), functions only | 59.6M | 960 MB |

Point lookups ("tests that ran file X", "tests that ran function Y") were 8 to 28 ms on both layouts: a good
sort key matters more than the bitmap. The bitmap layout wins on size (about 6.4x) and on large diffs
(1,000 functions: 231 ms against 315 to 431 ms). The map used was folded over many runs, so one real run
should be smaller. At about 27,000 tests a night that is about 125 MB a night, about 45 GB a year if every
night were kept, hence the TTL.

Two views for the common reads (`92-coverage-views.sql`):

```sql
-- The newest healthy run per (component, test_type): what consumers should read.
CREATE VIEW IF NOT EXISTS v_coverage_latest AS
SELECT component, test_type, argMax(run_id, ts) AS run_id, max(ts) AS ts
FROM coverage_runs
WHERE tests_total > 0 AND tests >= 0.99 * tests_total
GROUP BY component, test_type;

-- Tests that ran a function, in the latest healthy run: the reverse lookup.
CREATE VIEW IF NOT EXISTS v_tests_for_symbol AS
SELECT l.component, l.test_type, c.code_repo, c.path, s.symbol, t.nodeid, t.test_case_id
FROM test_coverage AS c
JOIN v_coverage_latest AS l ON c.run_id = l.run_id
JOIN code_symbols AS s ON s.code_repo = c.code_repo AND s.code_sha = c.code_sha
     AND s.path = c.path AND c.channel = 'functions' AND bitmapContains(c.ids, s.symbol_id)
JOIN coverage_tests AS t ON t.run_id = c.run_id AND t.test_ord = c.test_ord;
```

The channel layout was loaded in the sandbox from the earlier map through the landing table and
materialized view, and round-tripped exactly (59,589,425 function ids and 857,901,654 line numbers, equal
before and after). One gotcha it found: `bitmapBuild([1,2,3])` of a literal is `UInt8` and fails against a
`UInt32` bitmap (`ILLEGAL_TYPE_OF_ARGUMENT`), so queries pass a typed array (`CAST(... AS Array(UInt32))` or a
typed parameter).

A selection read for a diff (changed lines resolved to symbols by `line_start`/`line_end`):

```sql
SELECT DISTINCT t.nodeid
FROM test_coverage AS c
JOIN coverage_tests AS t USING (run_id, test_ord)
WHERE c.run_id = {run:UUID} AND c.code_repo = {repo:String} AND c.path = {path:String}
  AND c.channel = 'functions' AND bitmapHasAny(c.ids, bitmapBuild({ids:Array(UInt32)}));
```

#### Ingest: `spyre_clickhouse_ingest/coverage.py` and the CLI

`pack` turns a recording directory into one payload (repo-relative paths, symbol ids from an AST table of the
checkout, C++ addresses decoded, test ordinals, node-id join), validated against
`docs/schemas/coverage.upload.schema.json`. `python -m spyre_clickhouse_ingest coverage <payload>` writes the
rows. Exit codes follow the existing convention (0 ingested or already ingested, 1 failed and retryable,
2 rejected, 3 incomplete); the run is idempotent on `run_id`.

```diff
 def main(argv=None):
     argv = list(sys.argv[1:] if argv is None else argv)
     commands = (
         "artifacts",
         "results",
         "ci-run-timings",
         "dispatch",
         "spool",
         "relay",
         "bench-verdicts",
+        "coverage",
     )
@@
     elif command == "bench-verdicts":
         from .bench_verdicts import main as run
+    elif command == "coverage":
+        from .coverage import main as run
```

The symbol table is static, so it does not depend on what ran:

```python
# spyre_coverage/symbols.py
import ast


def python_symbols(source: str):
    """(qualname, first line, last line) for every function, in co_qualname form, plus '<module>'."""
    out = [("<module>", 1, source.count("\n") + 1)]

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                out.append((name, child.lineno, child.end_lineno))
                walk(child, name + ".<locals>.")
            elif isinstance(child, ast.ClassDef):
                walk(child, prefix + child.name + ".")
            else:
                walk(child, prefix)

    walk(ast.parse(source), "")
    return sorted(out)
```

Recorded names that do not match (lambdas, some synthesized code) are counted into
`coverage_runs.unmapped`, so a drifting rule shows up as a metric and not as silently thinner data.

#### Exporter to standard tools

```python
# spyre_coverage/export.py -- coverage.py data, one context per test (line grain)
from coverage import CoverageData


def to_coverage_py(payload, path=".coverage"):
    data = CoverageData(basename=path)
    for test in payload["tests"]:
        data.set_context(test["nodeid"])
        data.add_lines({f: lines for f, lines in test["lines"].items()})
    data.write()
```

### CI integration

#### `run_test.sh`: one flag, same behaviour in every cell

The runner already parses its own flags (`--parallel`, `--skip-slow`, `--mode`). `--record` re-executes the
script under `spyre-coverage record`, so recording needs no knowledge of what runs inside (pytest per file,
torchrun, the xdist retry), and the exit code is unchanged.

```diff
 _SKIP_SLOW=0
 _PARALLEL=0
 _MODE="gating"
+_RECORD_DIR=""
 _FILTERED_ARGS=()
+_REEXEC_ARGS=()
 _take_next_mode=0
 for _arg in "$@"; do
+    case "$_arg" in
+        --record=*) _RECORD_DIR="${_arg#--record=}"; continue ;;
+    esac
+    _REEXEC_ARGS+=("$_arg")
     if [[ $_take_next_mode -eq 1 ]]; then
@@
 set -- "${_FILTERED_ARGS[@]+"${_FILTERED_ARGS[@]}"}"
+
+# --record=DIR: run this same command under the recorder. SPYRE_COVERAGE is set once it has, so this runs once.
+if [[ -n "$_RECORD_DIR" && -z "${SPYRE_COVERAGE:-}" ]]; then
+    if python3 -c 'import spyre_coverage' 2>/dev/null; then
+        exec python3 -m spyre_coverage record "$_RECORD_DIR" -- bash "$0" "${_REEXEC_ARGS[@]}"
+    fi
+    echo "[torch_oot_device_tests_run] WARNING: --record given but spyre_coverage is not installed; running unrecorded" >&2
+fi
```

`Makefile`: a variable that forwards the flag to all three `run_test.sh` calls (single card, multi card,
single config):

```diff
 TEST_TYPE ?= regression
+RECORD_DIR ?=
+_RECORD_ARG := $(if $(RECORD_DIR),--record=$(RECORD_DIR),)
@@
-	@TORCH_SPYRE_TEST_TYPE="$(TEST_TYPE)" bash tests/run_test.sh $(_PATHS) $(PYTEST_ARGS)
+	@TORCH_SPYRE_TEST_TYPE="$(TEST_TYPE)" bash tests/run_test.sh $(_PATHS) $(PYTEST_ARGS) $(_RECORD_ARG)
```

The same one-line change applies to the other two `run_test.sh` invocations in the `tests` target.

#### `run-test-suite` action: a `record_dir` input

```diff
+  record_dir:
+    description: Record which code each test runs into this folder (spyre-coverage); empty means no recording
+    required: false
+    default: ''
@@
       env:
+        RECORD_DIR: ${{ inputs.record_dir }}
@@
+        _RECORD_FLAG=""
+        [[ -n "$RECORD_DIR" ]] && _RECORD_FLAG="--record=${RECORD_DIR}"
         printf ' %q' env ${_DTLOG_PREFIX} bash tests/run_test.sh $CONFIG \
-            ${_PARALLEL_FLAG} ${{ inputs.extra_test_flags }} ${_SLOW_FLAG} ${_JUNIT_FLAG} ${xdist_flag}
+            ${_PARALLEL_FLAG} ${{ inputs.extra_test_flags }} ${_SLOW_FLAG} ${_JUNIT_FLAG} ${xdist_flag} ${_RECORD_FLAG}
```

(and the same flag on the line that runs it).

#### `_test_matrix.yaml` and the nightly

`_test_matrix.yaml` gains a boolean input `record` (default `false`); `runtests_nightly.yaml` passes
`record: true`. When it is set:

1. a job `build_torch_spyre_coverage`, beside `build_torch_spyre`, builds the wheel with
   `TORCH_SPYRE_COVERAGE_BUILD=1`, keeps its own ccache key, checks that `_C.so` exports
   `spyre_cov_switch`, and uploads it as `torch-spyre-wheel-coverage`. No job `needs` it and it is
   `continue-on-error`, so it can never fail or delay a run;
2. each test leg, after the plain wheel is installed, downloads `torch-spyre-wheel-coverage`, installs it,
   and runs an import check; on any failure it reinstalls the plain wheel and records Python only. It also
   runs `uv pip install ./extensions/spyre-coverage` (from the checkout: no token, no pin);
3. each leg passes `record_dir: $RUNNER_TEMP/recording` to `run-test-suite`, then uploads it as
   `recording-<suite>`, kept 7 days, `continue-on-error`.

Ingest is a separate workflow, so a failed upload never touches a test result and runs with its own
credentials (the existing `push-*-to-clickhouse.yaml` pattern):

```yaml
name: push-coverage-to-clickhouse
on:
  workflow_run:
    workflows: [tests-nightly]
    types: [completed]
jobs:
  ingest:
    if: ${{ github.event.workflow_run.conclusion != 'cancelled' }}
    runs-on: ubuntu-latest
    steps:
      - uses: ./.github/actions/setup-clickhouse-ingest
      - name: Download recordings
        env:
          GH_TOKEN: ${{ github.token }}
          RUN_ID: ${{ github.event.workflow_run.id }}
        run: gh run download "$RUN_ID" --pattern 'recording-*' --dir recordings
      - name: Pack and ingest
        run: |
          uv pip install ./extensions/spyre-coverage[pack]
          python -m spyre_coverage pack recordings/ --out payload.json
          python -m spyre_clickhouse_ingest coverage payload.json
```

hf-adapters and spyre-inference add `.github/actions/install-spyre-coverage` (one `uv pip install` of the
`git+...torch-spyre@main#subdirectory=extensions/spyre-coverage` form, the shape the repo already uses for
`clickhouse-ingest`) and put `python -m spyre_coverage record "$DIR" --` in front of their test command. When
and how often they record is an open question below.

### Use in hf-adapters and spyre-inference

Both repos use the same extension and the same tables; only the wrapper differs, because they have no
`run_test.sh`. The repo-specific insertion points below are a sketch from reading their workflows, not a
tested patch, and each lands as its own PR in that repo (phase 3).

**Install.** One composite action in each repo, the same install form they already use for
`clickhouse-ingest` (no token, tracks `main`, no pinned commit):

```yaml
# .github/actions/install-spyre-coverage/action.yml (hf-adapters and spyre-inference)
name: install-spyre-coverage
description: Install the torch-spyre test recorder
runs:
  using: composite
  steps:
    - shell: bash
      run: >-
        uv pip install
        "spyre-coverage @ git+https://github.com/torch-spyre/torch-spyre@main#subdirectory=extensions/spyre-coverage"
```

**Record.** The recorder wraps the existing test command; the command itself does not change.

```bash
# hf-adapters / spyre-inference: the existing test step, recorded
python -m spyre_coverage record "$RUNNER_TEMP/recording" \
    --roots hf_adapters            `# spyre_inference in the other repo` \
    --also torch_spyre             `# installed wheel: their tests also cover it` \
    -- pytest tests/ -m "$MARKERS" --junit-xml="$JUNIT"
```

`--roots` is the repo's own source (checkout, or the editable install). `--also` adds installed packages
whose code the tests exercise, so a test here appears in the map of code in another repo. The rows land in
the same `test_coverage` table with `code_repo` set to the code's repo, `component` (in `coverage_runs`) set to
the test's repo. The recording step is wrapped in a step with `continue-on-error: true` guarded by the
recorded-run condition, and uploads `recording-<job>` as an artifact; ingest is the same
`push-coverage-to-clickhouse` workflow, which learns the two repos' workflow names.

**What is repo-specific.**

| | hf-adapters | spyre-inference |
|---|---|---|
| Roots | `hf_adapters` | `spyre_inference` (a vLLM plugin) |
| Also covers | `torch_spyre` | `torch_spyre`; optionally `vllm` read-only (code outside the repo, off by default) |
| Existing coverage | none | coverage.py already runs on each leg for its own report |
| Processes | pytest, mostly one process | pytest plus vLLM engine-core subprocesses |
| Node-id join | `coverage.nodeid` property; fallback rules not yet measured | `coverage.nodeid` property; fallback rules matched 98.0% of ids that had a file match |
| Formatter / lint for the PR | black (88), ruff, mypy, `uv.lock` must be in sync | ruff, ruff-format, typos, markdownlint, `ty` |

**spyre-inference and coverage.py together.** They do not clash: coverage.py's `sysmon` core uses tool id 1
and the recorder uses 3 and 4. Running both in one leg adds both overheads, so the recorded leg does not turn
the existing coverage report off in phase 3; the recorded run is the scheduled one, and the PR legs keep
doing exactly what they do today. Whether the recorder can later replace the line-coverage report is a
separate decision, since the recorder is function grain by default.

**vLLM engine processes.** The model code of `spyre_inference` runs in engine-core subprocesses, which the
recorder reaches through `PYTHONPATH` and `sitecustomize`. A subprocess started by one test and reused by
later ones (a session-scoped engine) cannot attribute its code to the test that triggered it, so it is
recorded as a `child` context keyed to the test that started it and marked `weak`. For these suites the
useful per-test signal is the Python the test process itself runs plus the child records; whether
per-request attribution inside a long-lived engine is worth adding is an unresolved question, and until then
consumers treat `weak` tests as "may reach everything the engine ran".

**Cadence.** Both repos run their matrix on pull requests and pushes to `main` and have no scheduled run.
One recorded run a day means either a scheduled run of a reduced matrix (extra card time) or "record the
first push to `main` of the day" using a one-line check against `coverage_runs` for today's date before
setting the recorded flag. The recorded run's cost is the unresolved question below, not a reason to record
every push.

**How the data is used across the three repos.** A change to `torch_spyre/_inductor/lowering.py` maps, in
one query, to tests in torch-spyre, hf-adapters and spyre-inference, because the same `test_coverage` rows
carry `code_repo = torch-spyre` from all three recordings. A change to `hf_adapters` maps to hf-adapters
tests, and to any torch-spyre test that imports it. Each repo's recording is independent: a repo that has not
recorded is simply absent from the answer, and consumers must treat absence as "may reach".

### Safety properties (what a reviewer should be able to verify)

* **Fail open.** Every callback and hook catches everything; `start` returns False on any error; `record`
  runs the command unrecorded if the preflight fails; the ingest runs in its own workflow.
* **No change to outcomes.** The recorder does not select, skip, reorder or retry. The one thing it changes
  is the cache folders, and that is a flag. Phase 1 compares JUnit outcomes of recorded and unrecorded runs.
* **No secrets or data.** Only file paths, function names and counts are recorded; no values, no
  environment, no argv beyond the command's program name.
* **Bounded.** A recording stops at a size cap per context and says so in the record (`lost`).
* **Honest absence.** A test with `weak`, `lost > 0` or no healthy record is never treated as having run
  nothing; consumers must treat missing evidence as "may reach".

### Test plan

* `extensions/spyre-coverage/tests`: toy package plus `pytester`; popen, multiprocessing spawn and fork,
  xdist `-n 2`, torchrun 2 ranks on gloo, a fixture of each scope, a warm versus empty inductor cache,
  Python 3.11 (must run unrecorded and say so), coverage.py running at once (no tool-id clash).
* Golden node-id fixtures from real JUnit XML (include `__oot_wrapper`, `[::]` params, `PRIVATEUSE1`).
* `clickhouse-ingest/tests/test_coverage.py` against `chdb` (and the sandbox via `verify_schema`):
  landing-table bitmaps, idempotent re-ingest, TTL parts, the two views.
* `pre-commit run --all-files` on every PR; `actionlint` on the workflow changes.

### Rollout

| Phase | What | Gate to continue |
|---|---|---|
| 0 | Measurements on a real card leg: stock coverage.py per file versus the recorder, same leg; local re-arm versus `restart_events()` with torch loaded; function-entry hook on the gcc 14 image (inlining, binary size, thread pool); `coverage.nodeid` survives `run_test.sh`'s JUnit merge; per-test cache env honoured mid-process | recorder overhead at most 5% of a leg's wall time and no outcome change; otherwise fall back to per-file stock coverage for torch-spyre |
| 1 | `extensions/spyre-coverage` plus the nightly records torch-spyre, Python only, artifacts only; recorded and unrecorded outcomes compared for 7 nightlies | 7 nights, zero outcome changes, recording health at least 99% of tests |
| 2 | Schema, ingest, node-id join; C++ opt-in build | join rate at least 99%; ingest idempotent; query p95 under 500 ms on a diff |
| 3 | hf-adapters and spyre-inference record; cross-repo rows (their tests covering `torch_spyre`) | their cost accepted by their owners |
| 4 | Consumers: selection policy RFC, shadow mode first (compute what would be skipped, skip nothing) | out of scope here |

## **Metrics**

* Recorder overhead: percent of leg wall time and card-hours a day, per repo, recorded versus unrecorded.
* Recording health: share of tests with a healthy record; `lost`, `weak` and `unmapped` rates.
* Join rate: share of recorded node ids joined to a `test_case_id` (target 99% or more).
* Freshness: age in commits of the recording a consumer reads (most torch-spyre changes sit hundreds of
  commits from any single recording; daily recording is what keeps this useful).
* Storage: bytes a night, query latency for the reverse lookup and for a diff.
* Downstream, in shadow mode: tests a selector would skip, and failures it would have missed.

## **Drawbacks**

* **Cost.** Recording is not free: about 2 µs per distinct function a test touches, and per-test cache
  isolation loses any shared compile cache for the recorded run. It is bounded by recording once a day.
* **A real saving is not proven.** On an offline replay of historical changes the selection saving was
  modest, and many changes fall back to "run everything". The shared data is useful beyond selection
  (coverage, reverse lookup, dead tests), but if only selection mattered this might not pay for itself.
* **Python 3.12 or later** for the recorder (`sys.monitoring`); the repos allow 3.11. On 3.11 the leg runs
  unrecorded and says so.
* **gcc only for C++** in this design, and only function granularity.
* **More schema.** Four tables, a landing table, an MV and two views to own, and a TTL decision.
* **A warm compile cache hides code** from both the recording and the test; recording therefore runs with
  empty caches, so a recorded run is not the same run as the ordinary one.

## **Alternatives**

* **Stock coverage.py with per-test contexts.** Falls back to its slow core and costs +15% to +106% on the
  proxies above. The sysmon core cannot do dynamic contexts today, and the upstream feature request is
  open. Stock coverage.py with no contexts, one data file per test file, is cheap on Python-heavy suites
  but gives per-file data only, which selects almost everything (import-time code touches every file). It is
  kept as the Phase 0 baseline and the fallback.
* **pytest-testmon.** Per-test, per-block dependency tracking, but it hard-codes coverage.py's slow tracer
  and is Python only.
* **A vendor test-impact collector** (Datadog's collector uses the same `sys.monitoring` mechanism, with a
  per-test re-arm). The mechanism is the right one; it is not a reusable library.
* **Per-CI-step recording** (what vLLM's `ci_selector` does): about 0% overhead, enough when CI skips whole
  jobs. It cannot attribute code to a test, so it cannot serve the coverage and reverse-lookup uses.
* **Static import-graph selection.** Cheap, but misses registries, decorator registration, `torch.ops` and
  anything `torch.compile` dispatches. Kept as the consumer's fallback, not a substitute.
* **Predictive (ML) selection services.** Need failure history, are probabilistic, and answer none of the
  coverage questions.
* **A new `artifact_results.result_kind = 'coverage'`** instead of `coverage_runs`: fewer tables, but it
  requires the constraint change and an audit of every reader view.
* **Keep the recorder out of tree** (separate private repo): needs private package access in three repos'
  CI and a version pin to keep tool versions aligned. In tree, it versions with the code it records.
* **Doing nothing**: path filters stay all-or-nothing, and each repo keeps its own coverage story.

## **Prior Art**

* coverage.py: contexts, `COVERAGE_CORE=sysmon` and its limits (<https://coverage.readthedocs.io/en/latest/config.html>);
  SlipCover, near-zero-overhead coverage (<https://arxiv.org/abs/2305.02886>).
* vLLM CI selector: records functions per CI step through `sys.monitoring` and kernels per step through
  CUPTI; selects a step on one observation and drops one only on healthy evidence
  (<https://github.com/vllm-project/ci-infra/tree/main/buildkite/ci_selector>).
* Datadog Test Impact Analysis (per-test coverage collector): <https://docs.datadoghq.com/tests/test_impact_analysis>.
* Microsoft Test Impact Analysis (Azure DevOps): <https://learn.microsoft.com/en-us/azure/devops/pipelines/test/test-impact-analysis>.
* Google TAP and Meta predictive test selection (build-graph and learned selection):
  <https://research.google.com/pubs/archive/45861.pdf>, <https://engineering.fb.com/2018/11/21/developer-tools/predictive-test-selection>.
* CPython `sys.monitoring`: <https://docs.python.org/3/library/sys.monitoring.html>.

Lessons: the cheap mechanism is "disable on first hit, re-arm per test" (vLLM, Datadog); the hard part is
attribution of shared state, not collection; and consumers must treat missing evidence as "may reach".

## **How we teach this**

* A user-guide page, `docs/source/user_guide/test_recording.md`: what a recording is, how to record one
  locally (`bash tests/run_test.sh <config> --record=/tmp/rec` then `python -m spyre_coverage pack`), how to
  read the data (`v_tests_for_symbol`, the exporter to coverage.py), and how recording differs from a normal run.
* Terms used consistently: *recording*, *context*, *grain*, *attribution* (`own`, `shared`, `before`).
* The environment variables are a table in the extension README: `SPYRE_COVERAGE` (folder; set means
  recording), `SPYRE_COVERAGE_ROOTS`, `SPYRE_COVERAGE_CHANNELS` (`functions`, `lines`, ...),
  `SPYRE_COVERAGE_CACHES` (`1`), `SPYRE_COVERAGE_REARM` (`local` or `restart`), `SPYRE_COVERAGE_TIMEOUT`.
* `AGENTS.md` gains one line: tests must not depend on a warm compile cache, because recorded runs do not
  have one.

## **Unresolved questions**

To resolve in this RFC:

* Retention: 30 days for `test_coverage` and `coverage_tests` (proposed), longer for the small
  `coverage_runs`?
* Which cadence for hf-adapters and spyre-inference: both run their PR matrix on push to main and have no
  scheduled run of it; recording one push a day needs a gate (the API-based "already recorded today" check
  is one option), or a scheduled run costs extra card time.
* Code installed as a wheel (`torch_spyre` seen from hf-adapters or spyre-inference) has no checkout: rows carry the file's
  blob hash and the wheel's version, and a consumer matches by blob hash and falls back to name. Whether `code_sha` should be
  empty for such rows or set from the wheel's build metadata when it has one.
* Attribution inside a long-lived vLLM engine process (see "Use in hf-adapters and spyre-inference").
* Whether `--also` (code outside the repo) should be on by default for the two downstream repos.
* Name of the extension and the tables (`spyre-coverage` / `coverage_*` here).
* Whether the header table or a new `result_kind` is preferred by the schema owners.
* Whether Python 3.11 legs matter: a 3.11-only repo would never record.

To resolve through the implementation (Phase 0):

* Cost of local re-arm versus `restart_events()` when torch is loaded (the prototype measured only the latter;
  with out-of-root code re-firing it was about 3x slower at 10,000 out-of-root functions).
* Overhead on a real card leg; the proxies here are CPU and overstate fixed per-test cost for card-bound legs.
* `-finstrument-functions` on the real extension under gcc 14: that inlined functions are reported, binary
  size, thread-pool behaviour, and two traced libraries sharing the one hook object (addresses must be reported with the library they belong to).
* Whether setting the cache environment variables per test is honoured by inductor and triton once imported.
* Whether `coverage.nodeid` survives `run_test.sh`'s JUnit shard merge.
* Dynamo guards and frame evaluation with the recorder on real models (a toy backend showed no change in
  compile counters or outcomes).
* Long-lived children (a spawn pool, inductor compile workers) keep a stale `PYTEST_CURRENT_TEST`: their
  records are labelled with whichever test started them and are ignored; whether that loses real coverage.

Out of scope, to be independent follow-ups:

* The selection policy: how `shared` and `before` attribution, kept-state (`lru_cache`, once-flags) and
  stale recordings widen a selection, and when a test may be skipped.
* The channels beyond `functions`, `lines` and `cxx_functions` (edges, durations, files read, programs
  started, kernel launches): the format and schema leave room for them, see "Channels".
* Line-level C++ and branch data.
* A dashboard for recording health.

## Resolution

(left for the RFC process)
