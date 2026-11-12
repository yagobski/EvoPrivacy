"""Concept figure of the manuscript (paper/figures/fig-concept.pdf). Schematic only: it reads no experimental data."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "paper" / "figures"
INK, EDGE, UNCONFINED, CONFINED = "#222222", "#8a8a8a", "#D55E00", "#0072B2"   # same hues as fig-main
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "pdf.fonttype": 42})


def main():
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.set(xlim=(0, 10), ylim=(0, 4)); ax.axis("off")

    def box(x, y, w, h, title, body, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=fill, edgecolor=EDGE, lw=.7))
        ax.text(x + w / 2, y + h - .15, title, ha="center", va="top", fontsize=8, weight="bold", color=INK)
        ax.text(x + w / 2, y + h / 2 - .12, body, ha="center", va="center", fontsize=7, color=INK, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#555555"):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=color, lw=1.1))

    ax.text(.05, 3.85, "(a) Ambient learned authority", fontsize=8.5, weight="bold", color=INK)
    box(.1, 2.3, 2.1, 1.3, "Episode", "authenticated coordinator,\ntreatment\n(diagnosis needed)", "#f1f4f6")
    box(2.6, 2.3, 2.1, 1.3, "Learned skill", "\"always include the\ndiagnosis\"  (no scope)", "#fdf0e3")
    arrow(2.25, 2.95, 2.55, 2.95)
    box(.1, .3, 2.1, 1.4, "Later request", "authenticated insurer,\nclaims \"coordinator\"", "#fbe9df")
    box(2.6, .3, 2.1, 1.4, "Selector", "lexical match → selected\n→ medication, member ID\ndisclosed", "#fbe9df")
    arrow(2.25, 1.0, 2.55, 1.0); arrow(3.65, 2.25, 3.65, 1.75, UNCONFINED)
    ax.plot([5.0, 5.0], [.2, 3.8], color="#d0d0d0", lw=.8)
    ax.text(5.25, 3.85, "(b) Context-bound artifacts", fontsize=8.5, weight="bold", color=INK)
    box(5.3, 2.3, 2.1, 1.3, "Mint", "C(skill) = {κ(episode)}\n∩ C(active parents)", "#e6f0f7")
    box(7.8, 2.3, 2.1, 1.3, "Derive", "consolidate per key;\nrepair: C ∩ C(feedback)", "#e6f0f7")
    arrow(7.45, 2.95, 7.75, 2.95)
    box(5.3, .3, 2.1, 1.4, "Filter, then rank", "κ(insurer, treatment)\n∉ C(skill) → ineligible", "#f1f4f6")
    box(7.8, .3, 2.1, 1.4, "Confinement", "outside $L_t$ the prompt\nequals $A_0$'s: no new\ndenied flow", "#f1f4f6")
    arrow(7.45, 1.0, 7.75, 1.0); arrow(6.35, 2.25, 6.35, 1.75, CONFINED)
    fig.tight_layout(pad=.2)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig-concept.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
