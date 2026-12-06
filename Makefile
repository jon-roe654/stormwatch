# StormWatch-BLR. On Windows run with `mingw32-make <target>`.
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
else
PY ?= .venv/bin/python
endif

.PHONY: venv data impact complaints storms falls test bench api web report paper lint fmt

venv:
	uv venv -p 3.11 .venv
	uv pip install --python $(PY) -e ".[osm,dev,api-test]"

data:
	$(PY) -m stormwatch.io.build_data
	$(PY) scripts/plot_ward_trees.py
	$(MAKE) impact complaints storms

impact:
	$(PY) -m stormwatch.graph.impact
	$(PY) scripts/plot_ward_criticality.py

complaints:  # SYNTHETIC complaints with ground truth (E6 / E7)
	$(PY) -m stormwatch.io.synth_complaints

falls:  # REAL reported falls from data/raw/falls_news.csv (skips if absent)
	$(PY) -m stormwatch.io.falls_news

storms:  # SYNTHETIC storms, falls and arborist ratings (E8 / E9, replay)
	$(PY) -m stormwatch.io.synth_storms

test:
	$(PY) -m pytest

bench:
	$(PY) bench/dijkstra_vs_alt.py
	$(PY) bench/maxflow.py
	$(PY) bench/e6_resolver.py
	$(PY) bench/e7_dedup.py
	$(PY) bench/e8_abstention.py
	$(PY) bench/e9_calibration.py
	$(PY) bench/e2_e3_planning.py
	$(PY) bench/e1_e4_e5_replay.py
	$(PY) bench/e10_scalability.py
	$(PY) bench/city_plan.py

api:
	$(PY) -m uvicorn stormwatch.api.main:app --port 8000

web:
	@echo "Dashboard: run make api, then open http://localhost:8000/"

report: bench
	$(PY) scripts/plot_architecture.py
	$(PY) scripts/plot_ward_trees.py
	$(PY) scripts/plot_ward_criticality.py
	$(MAKE) paper

paper:  # numbers come from bench/results/*.csv; needs a LaTeX install (MiKTeX / TeX Live)
	$(PY) scripts/paper_numbers.py
	$(PY) scripts/readme_results.py
	cd report/paper && pdflatex -interaction=nonstopmode stormwatch.tex && pdflatex -interaction=nonstopmode stormwatch.tex

lint:
	$(PY) -m ruff check stormwatch tests scripts bench

fmt:
	$(PY) -m black stormwatch tests scripts
