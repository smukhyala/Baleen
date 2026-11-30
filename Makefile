PY := .venv/bin/python
ARM64_PY := $(HOME)/.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/bin/python3.12
RUN := $(PY) -m baleen.cli run

EXP01 := exp01_f1_fuzzy exp01_f4_latent exp01_f1_strict exp01_f2_aliases exp01_f3_mixed exp01_f3_misspec
EXP02 := $(foreach f,f1_fuzzy f3_mixed f4_latent,$(foreach v,main nomodel nocontext hgb,exp02_$(f)_$(v)))
EXP05 := exp05_f3_mixed exp05_f1_fuzzy exp05_f4_latent
EXP01B := exp01b_f1_fuzzy exp01b_f3_mixed exp01b_f4_latent
EXP02B := exp02b_f1_fuzzy exp02b_f3_mixed exp02b_f4_latent

.PHONY: setup test lint lexicon smoke pilot exp01 exp02 exp03 exp04 exp05 exp01b exp02b analysis report report-v2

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
	$(RUN) configs/smoke.yaml --out results/smoke --overwrite

# Validation-only calibration gate and design pilot (never touches test splits).
pilot:
	$(PY) scripts/pilot.py calibration --partitions 2
	$(PY) scripts/pilot.py design --budget 2000 --seeds 8 --n-eval 16 --settings f1_fuzzy f2_aliases f3_mixed f4_p04 --radii 0 1 2

# Exp-1: static transfer. The PRE-REGISTERED primary endpoint uses exp01_f1_fuzzy and exp01_f4_latent.
exp01:
	$(foreach c,$(EXP01),$(RUN) configs/$(c).yaml --out results/$(c) &&) true

# Exp-2: adaptive deployment (exploratory).
exp02:
	$(foreach c,$(EXP02),$(RUN) configs/$(c).yaml --out results/$(c) &&) true

# Exp-3: system identification on held-out test environments.
exp03:
	$(PY) scripts/run_sysid.py --split test --partitions 3 --n-test 10

# Exp-4: structure analysis (H1), universal-string claims on test categories, f4 planted reference.
exp04:
	$(PY) scripts/run_structure_analysis.py
	$(PY) scripts/universal_on_test.py
	$(PY) scripts/f4_planted_reference.py

# Exploratory follow-ups designed after seeing Exp-1/Exp-2 (test split already used: not confirmatory).
exp05:
	$(foreach c,$(EXP05),$(RUN) configs/$(c).yaml --out results/$(c) &&) true

exp01b:
	$(foreach c,$(EXP01B),$(RUN) configs/$(c).yaml --out results/$(c) &&) true

exp02b:
	$(foreach c,$(EXP02B),$(RUN) configs/$(c).yaml --out results/$(c) &&) true

analysis:
	$(PY) scripts/analyze_exp01.py
	$(PY) scripts/diagnose_shrinkage.py
	$(PY) scripts/analyze_exp02.py
	$(PY) scripts/analyze_exp03.py
	$(PY) scripts/analyze_exploratory.py

report:
	$(PY) scripts/make_report.py

report-v2:
	PYTHONPATH=src $(PY) scripts/make_report_v2.py
