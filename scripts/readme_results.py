"""Regenerate the README results table from the benchmark CSVs.

Problem: hand-copied numbers in README drift from the CSVs. Idea: reuse the macros that
scripts/paper_numbers.py computes from bench/results/*.csv (report/paper/numbers.tex) and
rewrite the block between the README's results markers.
Time and space: O(size of numbers.tex + README).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / "report" / "paper" / "numbers.tex"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"

ROWS = [
    ("E1", "Does planning beat complaint order?",
     ("Ours-ALNS captures a median **{eOneRatio}x** the harm of FIFO at equal crew-hours "
     "({eOneConfigs} configurations)")),
    ("E2", "How close is ALNS to optimal?",
     ("Gap {eTwoGapMean} where CBC proves optimality (n <= {eTwoOptN}); beyond that ALNS beats "
     "the timed-out ILP incumbent on {eTwoBeatCount} instances (median {eTwoBeatMed})")),
    ("E3", "Does submodularity matter?",
     ("Ours-G beats modular impact-greedy on {eThreeWinsRd} road seeds "
     "(gain {eThreeGainRd}, p = {eThreePRd})")),
    ("E4", "Does min-cut impact pick the right trees?",
     "**-{eFourCut}** ambulance access lost vs uniform weights"),
    ("E6", "Complaint resolution", ("Auto-dispatch hit rate {rAutoHit}; Aho-Corasick "
     "{acSpeedup}x faster than repeated KMP")),
    ("E7", "De-duplication", ("Posterior overlap F1 {dOursLo} at {dLoDens}/km2 and {dOursHi} at "
     "{dHiDens}/km2; text-only {dTextHi} at {dHiDens}/km2")),
    ("E8", "Abstention", ("Mondrian conformal keeps **{cMondFalls}** of falls (screens "
     "{cMondScreen}); severity Mondrian {cSevFalls} ({cSevScreen}); weighted {cWtdFalls} "
     "({cWtdScreen}); marginal keeps {cMargFalls}")),
    ("E9", "Calibration", "LOSO AUROC {aucIso}-{aucPrior}; ECE {ecePrior} -> {eceIso}"),
    ("E10", "Scalability", ("Dijkstra on {eTenBigN} nodes in {eTenBigMs} ms; k-d build of "
     "{eTenKdN} trees in {eTenKdS} s")),
    ("City", "Real-ward planning", ("{cityWards} real OSM wards planned end to end in "
     "{cityWallS} s ({cityWorkers} low-priority workers); greedy <= {cityPlanMaxS} s per ward")),
]


def macros(path: Path = NUMBERS) -> dict[str, str]:
    """name -> value from \\newcommand{\\name}{value} lines, LaTeX escapes removed."""
    pat = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*)\}")
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2).replace("\\%", "%")
    return out


def table(m: dict[str, str]) -> str:
    """The markdown results table."""
    lines = ["| Exp | Question | Result |", "|---|---|---|"]
    lines += [f"| {e} | {q} | {r.format(**m)} |" for e, q, r in ROWS]
    return "\n".join(lines)


def main() -> int:
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        print(f"README has no {START} / {END} markers")
        return 1
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(f"{head}{START}\n{table(macros())}\n{END}{tail}", encoding="utf-8")
    print("README results table regenerated from numbers.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
