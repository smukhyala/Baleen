PY := .venv/bin/python
ARM64_PY := $(HOME)/.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/bin/python3.12

.PHONY: setup test lint lexicon smoke exp01 exp02 exp03 exp04 exp05 report

setup:
	uv venv --python $(ARM64_PY) .venv
	uv pip install --python $(PY) -e ".[dev]"
	$(PY) -c "import platform; assert platform.machine() == 'arm64', platform.machine()"

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check src tests scripts

lexicon:
	$(PY) scripts/build_lexicon.py

smoke:
	$(PY) -m baleen.cli run configs/smoke.yaml

exp01:
	$(PY) -m baleen.cli run configs/exp01_static.yaml

exp02:
	$(PY) -m baleen.cli run configs/exp02_adaptive.yaml

exp03:
	$(PY) -m baleen.cli run configs/exp03_sysid.yaml

exp04:
	$(PY) scripts/run_structure_analysis.py

exp05:
	$(PY) -m baleen.cli run configs/exp05_h5.yaml

report:
	$(PY) scripts/make_report.py
