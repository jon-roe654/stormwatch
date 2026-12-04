# StormWatch-BLR. On Windows run with `mingw32-make <target>`.
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
else
PY ?= .venv/bin/python
endif

.PHONY: venv data impact test bench api web report lint fmt

venv:
	uv venv -p 3.11 .venv
	uv pip install --python $(PY) -e ".[osm,dev,api-test]"

data:
	$(PY) -m stormwatch.io.build_data
	$(PY) scripts/plot_ward_trees.py
	$(MAKE) impact

impact:
	$(PY) -m stormwatch.graph.impact
	$(PY) scripts/plot_ward_criticality.py

test:
	$(PY) -m pytest

bench:
	$(PY) bench/dijkstra_vs_alt.py
	$(PY) bench/maxflow.py

api:
	@echo "API is built in Phase 8."

web:
	@echo "Dashboard is built in Phase 8."

report: bench
	$(PY) scripts/plot_ward_trees.py
	$(PY) scripts/plot_ward_criticality.py

lint:
	$(PY) -m ruff check stormwatch tests scripts bench

fmt:
	$(PY) -m black stormwatch tests scripts
