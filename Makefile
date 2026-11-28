PYTHON   ?= .venv/bin/python
# Tectonic from tools/bin/ if present, otherwise from PATH; override with an absolute path or a command name.
TECTONIC ?= $(if $(wildcard tools/bin/tectonic),$(CURDIR)/tools/bin/tectonic,tectonic)

.PHONY: all test analyze validate report paper replay figure
all: test report paper

# Conformance, analysis and reproduction tests. No model weights, no inference.
test:
	$(PYTHON) -m pytest tests -q

# Frozen registered analysis: results/collab/r4c_*.jsonl -> results/collab/r4_analysis.json
analyze:
	$(PYTHON) tools/r4_analyze.py

# Stricter log validation written after the campaign (record identities, cardinalities, denominators).
validate:
	$(PYTHON) tools/r4_validate.py

# Regenerate every macro, table and figure of the manuscript from the stored logs.
report:
	$(PYTHON) tools/retro_authority_amplification.py > /dev/null
	$(PYTHON) tools/retro_prompt_certification.py > /dev/null
	$(PYTHON) tools/report_capability.py > /dev/null
	$(PYTHON) tools/report_final.py
	$(PYTHON) tools/final_extra.py
	$(PYTHON) tools/final_robustness.py
	$(PYTHON) tools/followup_report.py
	$(PYTHON) tools/final_mutations.py
	$(PYTHON) tools/final_p1.py
	$(PYTHON) tools/final_f2f3.py
	$(PYTHON) tools/final_overview.py
	$(PYTHON) tools/final_hv.py

paper:
	mkdir -p build/paper
	cd paper && $(TECTONIC) --keep-logs --outdir ../build/paper main.tex
	@echo "PDF: build/paper/main.pdf"

# Concept figure (schematic; the PDF is committed). Needs cairosvg and the Liberation Sans / DejaVu Sans fonts.
figure:
	$(PYTHON) tools/make_concept_figure.py

# Cache-only replay of the registered runs (needs the model directories for prompt rendering; no generation).
replay:
	$(PYTHON) tools/replay_check.py --plan core
	$(PYTHON) tools/replay_check.py --plan rm
	$(PYTHON) tools/replay_check.py --plan rep --models mistral-7b gemma2-9b
	$(PYTHON) tools/replay_check.py --followup
