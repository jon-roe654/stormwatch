"""README table is built only from numbers.tex macros."""

from string import Formatter

from scripts import readme_results as rr


def test_macros_and_table(tmp_path):
    p = tmp_path / "n.tex"
    p.write_text(r"\newcommand{\cMondFalls}{84\%}" + "\n", encoding="utf-8")
    assert rr.macros(p) == {"cMondFalls": "84%"}
    names = {f for _, _, r in rr.ROWS for _, f, _, _ in Formatter().parse(r) if f}
    assert rr.table(dict.fromkeys(names, "X")).count("\n") == len(rr.ROWS) + 1


def test_real_numbers_cover_every_row():
    rr.table(rr.macros())  # KeyError if a row cites a macro paper_numbers.py does not make
