# StormWatch-BLR

**Which street trees should Bengaluru's arborist crews inspect before a storm, in what order,
and by which crew?** StormWatch-BLR answers this as a *submodular team orienteering problem
with a storm deadline*: maximise expected harm prevented, where harm is the hospital access
a fallen tree would cut, measured by min-cut criticality on the real road graph.

Paper: [`report/paper/stormwatch.pdf`](report/paper/stormwatch.pdf) (rebuild with `make paper`).

## Contributions

| | What is new | Algorithm |
|---|---|---|
| I1 | Tree impact = loss of hospital access if its road is blocked | Dinic / push-relabel max-flow, min-cut, detour Dijkstra |
| I2 | Diminishing value of trees on the same segment; proof of submodularity + supermodularity counterexample for the exact model | concave-of-modular objective |
| I3 | Selection and routing solved together under a hard deadline | lazy cost-benefit greedy (1 − 1/√e), ALNS + 2-opt/Or-opt, exact ILP, recursive greedy |
| I4 | Recall-guaranteed screening + expert-disagreement abstention | Mondrian split conformal, Dawid–Skene EM |
| I5 | Free-text Kanglish complaint → posterior over trees + Bayes-optimal dispatch point | Aho–Corasick, BK-tree edit distance, k-d tree |
| I6 | Complaint de-duplication by posterior overlap | Rabin–Karp shingles, MinHash-LSH, Bhattacharyya, union-find |
| I7/I8 | Warm-start re-planning; cascade after a fall | pairing / Fibonacci heaps, Ramalingam–Reps decremental SSSP, ALT A* |

Every graph, string, heap, flow, k-d tree and union-find algorithm is hand-written in
`stormwatch/` (numba kernels with pure-Python fallbacks) and property-tested against
networkx / SciPy (141 pytest + hypothesis tests).

> **Data honesty:** OpenStreetMap roads, hospitals, power lines and the BBMP census trees
> (1,419 trees, Jayanagar East) are real. Storms, falls, arborist ratings and complaints are
> **synthetic** with known ground truth, in `synth_*` files and columns
> (`stormwatch/io/synth_*.py`). Negative and partial results are reported, not hidden.

## Results (`make bench`; all numbers in the paper are generated from these CSVs)

| Exp | Question | Result |
|---|---|---|
| E1 | Does planning beat complaint order? | Ours-ALNS captures a median **8.8×** the harm of FIFO at equal crew-hours (6 storms × crews {2,4,8} × lead {3,6,12} h) |
| E2 | How close is ALNS to optimal? | Gap 0% where CBC proves optimality (n = 10); for n = 15–30 the ILP times out at 60 s and ALNS beats its incumbent on 16/16 instances |
| E3 | Does submodularity matter? | Ours-G beats modular impact-greedy on 58/60 paired seeds (0 losses, Wilcoxon p < 1e-5) but only by ~1.8%; the impact term carries most of the gain |
| E4 | Does min-cut impact pick the right trees? | **−27%** ambulance access lost vs uniform weights (Monte Carlo through the cascade update) |
| E5 | Re-planning speed | 1,405 candidates, 6 crews: p50 2.1 s, p95 2.3 s (target < 3 s); Fibonacci heap fastest decrease-key |
| E6 | Complaint resolution | Dispatch point within 30 m: **94%** with GPS, 51% text-only (= 92% of an oracle ceiling); exact single-tree ID is information-theoretically capped (~14% oracle) because trees are ~3 m apart |
| E7 | De-duplication | Posterior-overlap rule best or tied across a 5–600 incidents/km² sweep; text-only collapses with density (F1 0.006 at 600/km²) |
| E8 | Abstention | Mondrian conformal keeps **84%** of falling trees in the pool; marginal conformal keeps **0%** while reporting 81% "coverage" |
| E9 | Calibration | Leave-one-storm-out AUROC 0.85–0.87; isotonic ECE 0.002 |
| E10 | Scalability | Log-log slopes match theory (Dijkstra 1.10, k-d build 1.05, lazy greedy 1.10) up to 256k-node graphs and 680k trees |

## Setup (Windows, Python 3.11)

```powershell
uv venv -p 3.11
uv pip install -e ".[osm,dev,api-test]"
mingw32-make data          # OSM ward graph + trees + impact + synthetic complaints/storms
mingw32-make test          # 141 tests
mingw32-make bench         # E1-E10 -> bench/results/*.csv, report/figures/*.png
mingw32-make paper         # report/paper/stormwatch.pdf (needs MiKTeX or TeX Live)
```

## 5-minute demo

1. `mingw32-make api`, open <http://localhost:8000/> (API docs at `/docs`).
2. **Risk map:** trees coloured by expected harm (p × w); grey = abstained (reason shown).
3. **Storm plan:** 4 crews, 6 h ETA, solver `greedy` → **Plan**. Switch to `alns` / `ilp` to
   compare; **Forecast +20%** triggers a warm-started re-plan; export CSV / GPX.
4. **Complaints:** paste "honge mara leaning on 28 B mn rd nr 39th crs". You get the posterior
   over trees, a 30 m dispatch circle, location confidence and the duplicate cluster.
5. **Replay:** Monte Carlo storm replays compare FIFO, risk-greedy, impact-greedy and ours.
6. **Algorithm lab:** Dijkstra vs ALT (nodes settled), three heaps, Aho–Corasick vs KMP.

## Layout

`stormwatch/{graph,heaps,spatial,strings,risk,plan,sim,api,io}` · `tests/` (mirrors the
package) · `bench/` (one script per experiment) · `scripts/` (figures, paper numbers) ·
`report/figures/` · `report/paper/` · `web/` (Leaflet dashboard served by the API).
