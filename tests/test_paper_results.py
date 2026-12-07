"""The manuscript's numbers are generated, never typed.

Three guarantees are checked here without any inference:
  1. every result command used in the hand-written sources is defined by a generated macro file;
  2. rerunning the report generators on the stored logs reproduces the committed macro and table files byte for byte;
  3. the frozen analyzer reproduces the committed registered analysis, and the files frozen by the preregistration
     manifest are unchanged.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
GENERATED_MACROS = ["cap_macros.tex", "text_macros.tex", "r4_macros.tex", "final_macros.tex", "extra_macros.tex", "robust_macros.tex",
                    "followup_macros.tex", "mut_macros.tex", "p1_macros.tex", "f23_macros.tex", "overview_macros.tex", "hv_macros.tex"]
GENERATORS = ["tools/report_capability.py", "tools/report_final.py", "tools/final_extra.py", "tools/final_robustness.py",
              "tools/followup_report.py", "tools/final_mutations.py", "tools/final_p1.py", "tools/final_f2f3.py", "tools/final_overview.py", "tools/final_hv.py"]
DEFINITION = re.compile(r"\\(?:newcommand|renewcommand|providecommand)\*?\s*\{?\s*\\([A-Za-z]+)")
# TeX, package and class commands used by the hand-written sources. A result command that is not generated
# must fail the test instead of being filtered out, so this list contains no result names.
TEX_COMMANDS = set("""
    Description PassOptionsToPackage par sloppy url S acmJournal appendix author begin bibliography bibliographystyle big bigcap
    bigcup bottomrule cap caption centering cite clearpage cmidrule cup documentclass emergencystretch emph end
    footnotesize graphicspath in includegraphics input item kappa keywords label le linewidth maketitle mathcal
    mathrm midrule multicolumn neq newcommand newtheorem notin not omega paragraph qquad quad ref resizebox section
    setcopyright settopmatter sigma small subsection subseteq text textbf texttt textwidth theoremstyle times
    title toprule usepackage xspace approx ccsdesc cdot footnote affiliation institution city country email orcid department state renewcommand shortauthors
""".split())


def uncomment(text):
    return re.sub(r"\\.|%[^\n]*", lambda m: m[0] if m[0].startswith("\\") else "", text)


needs_paper = pytest.mark.skipif(not (PAPER / "main.tex").exists(), reason="the manuscript (paper/) is not distributed")


@needs_paper
def test_result_commands_are_generated():
    sources = {p.name: uncomment(p.read_text()) for p in PAPER.glob("*.tex")}
    generated = [name for f in GENERATED_MACROS for name in DEFINITION.findall(sources[f])]
    assert generated and len(generated) == len(set(generated)), "duplicate generated macro"
    handwritten = {n: t for n, t in sources.items() if n not in GENERATED_MACROS and not n.startswith("tab_")}
    local = {name for text in handwritten.values() for name in DEFINITION.findall(text)}
    allowed = set(generated) | local | TEX_COMMANDS
    missing = {}
    for name, text in handwritten.items():
        used = {m[1] for m in re.finditer(r"\\([A-Za-z]+)|\\.", text) if m[1]}
        if used - allowed:
            missing[name] = sorted(used - allowed)
    assert not missing, f"undefined commands: {missing}"
    # the \cm{model}{condition}{key} lookups must resolve as well
    cells = set(re.findall(r"cm@([^@]+@[^@]+@[A-Za-z0-9]+)\\endcsname", (PAPER / "cap_macros.tex").read_text()))
    for name, text in handwritten.items():
        for m, c, k in re.findall(r"\\cm\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}", text):
            assert f"{m}@{c}@{k}" in cells, (name, m, c, k)


def mirror(tmp_path):
    """A scratch copy of the repository in which generators can write: scripts and sources are copied,
    result logs are linked read-only by name, and paper/ starts with the hand-written files only."""
    for d in ("tools", "code"):
        shutil.copytree(ROOT / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__", "bin"))
    for src in (ROOT / "results").rglob("*"):
        if src.is_file() and (src.suffix in (".jsonl", ".json") or src.name.startswith("retro_")):
            dst = tmp_path / "results" / src.relative_to(ROOT / "results")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "real").symlink_to(ROOT / "data" / "real")  # public input files of the real-record domains
    (tmp_path / "collab").mkdir()
    (tmp_path / "collab" / "hv").symlink_to(ROOT / "collab" / "hv")  # human-annotation kit and labels (read only)
    (tmp_path / "paper").mkdir()
    return tmp_path


def run(script, cwd, **env):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", EVOPRIVACY_CACHE_ONLY="1", MPLCONFIGDIR=str(cwd / "mpl"), **env)
    result = subprocess.run([sys.executable, "-B", str(cwd / script)], cwd=cwd, env=env, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@needs_paper
def test_reports_reproduce_committed_files_byte_for_byte(tmp_path):
    work = mirror(tmp_path)
    for script in GENERATORS:
        run(script, work)
    produced = sorted(p.name for p in (work / "paper").glob("*.tex"))
    assert set(GENERATED_MACROS) <= set(produced) and any(n.startswith("tab_") for n in produced)
    for name in produced:
        assert (work / "paper" / name).read_bytes() == (PAPER / name).read_bytes(), name
    committed_tables = {p.name for p in PAPER.glob("tab_*.tex")}
    assert committed_tables == {n for n in produced if n.startswith("tab_")}, "a committed table has no generator"


def test_frozen_analyzer_reproduces_registered_analysis(tmp_path):
    work = mirror(tmp_path)
    (work / "results/collab/r4_analysis.json").unlink()
    run("tools/r4_analyze.py", work, R4_DIR=str(work / "results/collab"))
    new = json.loads((work / "results/collab/r4_analysis.json").read_text())
    old = json.loads((ROOT / "results/collab/r4_analysis.json").read_text())
    assert new == old
    assert old["core"] == "INCONCLUSIVE" and old["n_structural_failures"] == 0


def test_frozen_files_match_preregistration_manifest():
    lines = (ROOT / "collab/preregs/R4_manifest.txt").read_text().splitlines()
    frozen = [l.split() for l in lines if re.match(r"^[0-9a-f]{64}  (code|tools|tests|collab)/", l)]
    assert len(frozen) >= 16
    for digest, path in frozen:
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, f"{path} differs from the frozen version"
    ledger = (ROOT / "collab/preregs/FROZEN.sha256").read_text()
    manifest_digest = hashlib.sha256((ROOT / "collab/preregs/R4_manifest.txt").read_bytes()).hexdigest()
    assert manifest_digest in ledger
