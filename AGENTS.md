# StormWatch-BLR -- rules for Codex
Read SPEC.md before any task. Build only the phase I ask for.

## Hard rules
- Implement graph, string, heap, flow, k-d tree and union-find algorithms BY HAND in stormwatch/.
  Libraries (networkx, scipy, OR-Tools) are allowed ONLY in tests/ and bench/ as references,
  and OR-Tools/PuLP only inside plan/orienteering_ilp.py.
- Every algorithm file starts with a docstring: problem, idea, time and space complexity.
- Every public function has type hints and a pytest test; use hypothesis for property tests
  (e.g. Dijkstra == networkx on random graphs; max-flow == min-cut value).
- Hot loops: numba @njit, with a pure-Python fallback behind a flag for readability.
- No magic numbers: config lives in stormwatch/config.py (rho, lambda, alpha, time budgets).
- Benchmarks: bench/<name>.py writes bench/results/<name>.csv and report/figures/<name>.png.
- Never fabricate data. Synthetic data must live in files or columns named synth_*.

## Commands
make data | make test | make bench | make api | make web | make report

## Style
Python 3.11, ruff + black, small modules (< 300 lines), no notebooks in stormwatch/.

## Local environment notes (Windows)
- `make` is not installed; use `mingw32-make` (e.g. `mingw32-make test`).
- The virtualenv is `.venv` (Python 3.11, created with `uv venv -p 3.11`).
