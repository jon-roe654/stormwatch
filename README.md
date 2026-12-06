# StormWatch-BLR

Plans which street trees city crews should inspect before a storm in a Bengaluru ward,
and in what order. Every core algorithm is written by hand in `stormwatch/`:

- **Graph:** Dijkstra (binary and pairing heaps), ALT A*, Dinic and push-relabel max-flow,
  min-cut criticality, and incremental hospital-access cascades.
- **Strings:** Aho-Corasick, KMP, Rabin-Karp, a BK-tree, and MinHash-LSH de-duplication of complaints.
- **Heaps and spatial:** indexed binary, pairing and Fibonacci heaps; k-d tree; union-find.
- **Risk:** a physics prior plus gradient-boosted fall model, isotonic calibration,
  Dawid-Skene rater fusion, and split-conformal abstention.
- **Planning:** lazy-greedy submodular selection (KMN), ALNS team orienteering,
  an exact PuLP ILP, a recursive greedy, and a warm-started re-planner.

> **Data honesty:** OpenStreetMap trees and roads are real. Storms, falls, arborist ratings
> and complaints are **synthetic** and live in `synth_*` files and columns
> (see `stormwatch/io/synth_*.py`).

## Setup (Windows, Python 3.11)

```powershell
uv venv -p 3.11
uv pip install -e ".[osm,dev,api-test]"
mingw32-make data          # OSM ward graph + trees
mingw32-make impact complaints storms
mingw32-make test
```

## 5-minute demo

1. Run `mingw32-make api` and open <http://localhost:8000/>. Interactive API docs are at `/docs`.
2. **Risk map:** shows trees coloured by expected harm (p × w). Grey trees were abstained by the
   conformal or rater-entropy rule and go to a human review queue.
3. **Storm plan:** set 4 crews, a 6 h ETA and the `greedy` solver, then **Plan**. Coloured routes appear.
   Switch the solver to `alns` or `ilp` to compare. Use **Forecast +20%** to trigger a warm-started
   re-plan. Right-click a stop to file a crew report. Export the plan as CSV or GPX.
4. **Complaints:** free text is resolved to a tree via the gazetteer, Aho-Corasick and BK-tree,
   then clustered with MinHash-LSH.
5. **Replay:** Monte-Carlo replays of a storm (200 draws) compare FIFO, risk-greedy,
   impact-greedy and our planner.
6. **Algorithm lab:** compares Dijkstra and ALT on nodes settled, three heaps on
   decrease-key cost, and Aho-Corasick against repeated KMP.

## Experiments (`mingw32-make bench`, writes `bench/results/*.csv` and `report/figures/*.png`)

| Exp | Question | Result (synthetic storms) |
|---|---|---|
| E1/E4 | Harm captured vs crews / impact weighting | `e1_e4_e5_replay.png` |
| E2 | ALNS vs exact ILP (n ≤ 12, proven optimal) | ALNS matches the optimum on 12/12 instances in about 1 s |
| E3 | Ours-G vs risk-only / impact-only greedy | Ours-G ≈ impact-greedy (0.061 vs 0.061) and about 2× risk-greedy (0.028); an honest tie with B3 |
| E5 | Heaps and re-plan latency | Fibonacci heap has the fastest decrease-key; a 1405-tree re-plan takes about 2.1 s |
| E6/E7 | Complaint resolution and de-dup | `e6_resolver.png`, `e7_dedup.png` |
| E8/E9 | Abstention and calibration | `e8_abstention.png`, `e9_calibration.png` |

## Layout

`stormwatch/{graph,heaps,spatial,strings,risk,plan,sim,api,io}`, `tests/` (pytest + hypothesis,
with networkx/scipy used only as references), `bench/`, `web/index.html` (Leaflet single page served by the API).
