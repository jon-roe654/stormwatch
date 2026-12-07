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
networkx / SciPy (pytest + hypothesis tests).

> **Data honesty:** OpenStreetMap roads, hospitals, power lines and the BBMP census trees
> (1,419 trees, Jayanagar East) are real. Storms, falls, arborist ratings and complaints are
> **synthetic** with known ground truth, in `synth_*` files and columns
> (`stormwatch/io/synth_*.py`). Negative and partial results are reported, not hidden.

## Results (`make bench`; all numbers in the paper are generated from these CSVs)

<!-- results:start -->
| Exp | Question | Result |
|---|---|---|
| E1 | Does planning beat complaint order? | Ours-ALNS captures a median **8.8x** the harm of FIFO at equal crew-hours (54 configurations) |
| E2 | How close is ALNS to optimal? | Gap 0.00% where CBC proves optimality (n <= 10); beyond that ALNS beats the timed-out ILP incumbent on 16/16 instances (median 26%) |
| E3 | Does submodularity matter? | Ours-G beats modular impact-greedy on 30/30 road seeds (gain 1.9%, p = 9e-10) |
| E4 | Does min-cut impact pick the right trees? | **-27%** ambulance access lost vs uniform weights |
| E6 | Complaint resolution | Auto-dispatch hit rate 89%; Aho-Corasick 3,897x faster than repeated KMP |
| E7 | De-duplication | Posterior overlap F1 0.68 at 5/km2 and 0.35 at 600/km2; text-only 0.01 at 600/km2 |
| E8 | Abstention | Mondrian conformal keeps **84%** of falls (screens 85%); severity Mondrian 87% (87%); weighted 72% (91%); marginal keeps 0% |
| E9 | Calibration | LOSO AUROC 0.851-0.870; ECE 0.0108 -> 0.0019 |
| E10 | Scalability | Dijkstra on 255,025 nodes in 52 ms; k-d build of 680,000 trees in 0.41 s |
| City | Real-ward planning | 8 real OSM wards planned end to end in 23 s (2 low-priority workers); greedy <= 0.14 s per ward |
<!-- results:end -->

## Setup (Windows, Python 3.11)

```powershell
uv venv -p 3.11
uv pip install -e ".[osm,dev,api-test]"
mingw32-make data          # OSM ward graph + trees + impact + synthetic complaints/storms
mingw32-make test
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
