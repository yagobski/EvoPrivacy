"""Concept figure of the manuscript (paper/figures/fig-concept.pdf): ambient authority vs context-bound artifacts.
Schematic only: it reads no experimental data.

ACM acmsmall \\textwidth ~394 pt; canvas 860 units -> 1 unit = 0.458 pt; body text 13 units = 6.0 pt.
Every text run is measured; the script fails on any overlap or overflow.

Requirements: cairosvg and Pillow, and the Liberation Sans and DejaVu Sans TrueType fonts. FIG_FONT_DIR points to the
directory that contains the liberation/ and dejavu/ font folders (default: /usr/share/fonts/truetype)."""
import os, sys
from pathlib import Path
import cairosvg
from PIL import ImageFont

W, H = 860, 574
OUT = Path(__file__).resolve().parents[1] / "paper" / "figures" / "fig-concept.pdf"
FONT_DIR = os.environ.get("FIG_FONT_DIR", "/usr/share/fonts/truetype")
FP = {("sans", "n"): "liberation/LiberationSans-Regular", ("sans", "b"): "liberation/LiberationSans-Bold",
      ("sans", "i"): "liberation/LiberationSans-Italic", ("sans", "bi"): "liberation/LiberationSans-BoldItalic",
      ("dj", "n"): "dejavu/DejaVuSans", ("dj", "b"): "dejavu/DejaVuSans-Bold"}
FAM = {"sans": "Liberation Sans", "dj": "DejaVu Sans"}
INK, GREY, LINE = "#222222", "#5A5A5A", "#8A8A8A"
KEYG, KEYI = "#1E9468", "#D99A00"          # coordinator key / insurer key
OR, BL, RED = "#D2601A", "#1F6FB2", "#B8322A"
PANEL = "#F3F3F1"

out, TEXTS, markers, _f = [], [], {}, {}
def a(s): out.append(s)
def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;")
def tw(s, size, fam="sans", sty="n"):
    k = (fam, sty)
    if k not in _f: _f[k] = ImageFont.truetype(f"{FONT_DIR}/{FP[k]}.ttf", 200)
    return _f[k].getlength(s) * size / 200

def rich(x, y, parts, size=13, fill=INK, anchor="start", box=None, ls=0):
    runs = []
    for txt, fl in parts:
        fam = "dj" if "d" in fl else "sans"
        sty = (("b" if "b" in fl else "") + ("i" if "i" in fl and fam == "sans" else "")) or "n"
        runs.append((txt, fam, sty, tw(txt, size, fam, sty) + ls * len(txt)))
    total = sum(r[3] for r in runs)
    x0 = x if anchor == "start" else x - total / 2 if anchor == "middle" else x - total
    cx = x0
    for txt, fam, sty, w in runs:
        lsa = f' letter-spacing="{ls}"' if ls else ""
        a(f'<text x="{cx:.2f}" y="{y:.2f}" font-family="{FAM[fam]}" font-size="{size}" '
          f'font-weight="{"bold" if "b" in sty else "normal"}" font-style="{"italic" if "i" in sty else "normal"}" '
          f'fill="{fill}"{lsa} xml:space="preserve">{esc(txt)}</text>')
        cx += w
    TEXTS.append(((x0, y - .74 * size, x0 + total, y + .22 * size), "".join(p[0] for p in parts), box))
    return total

def t(x, y, s, size=13, fill=INK, fl="", anchor="start", box=None, ls=0):
    return rich(x, y, [(s, fl)], size, fill, anchor, box, ls)

def mk(c):
    m = "m" + c.strip("#"); markers[m] = c; return m
def path(d, c=INK, w=2.0, dash=None, arrow=True):
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    me = f' marker-end="url(#{mk(c)})"' if arrow else ""
    a(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}"{ds} stroke-linecap="round" stroke-linejoin="round"{me}/>')
def rect(x, y, w, h, rx=8, fill="#fff", stroke=INK, sw=1.6, dash=None):
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{ds}/>')
    return (x, y, x + w, y + h)

# ---------------- icons ----------------
def bot(x, y, c, s=1.0):
    a(f'<g transform="translate({x},{y}) scale({s})">'
      f'<line x1="0" y1="-16" x2="0" y2="-25" stroke="{INK}" stroke-width="2.5"/>'
      f'<circle cx="0" cy="-27" r="3.5" fill="{INK}"/>'
      f'<rect x="-28" y="-5" width="6" height="12" rx="2" fill="{INK}"/>'
      f'<rect x="22" y="-5" width="6" height="12" rx="2" fill="{INK}"/>'
      f'<rect x="-23" y="-16" width="46" height="34" rx="8" fill="{c}" stroke="{INK}" stroke-width="2.5"/>'
      f'<rect x="-15" y="-8" width="30" height="16" rx="5" fill="#fff" stroke="{INK}" stroke-width="2"/>'
      f'<circle cx="-6" cy="0" r="3" fill="{INK}"/><circle cx="6" cy="0" r="3" fill="{INK}"/></g>')
def person(x, y, c):
    a(f'<path d="M{x-12},{y+12} q0,-16 12,-16 q12,0 12,16 z" fill="{c}" stroke="{INK}" stroke-width="1.8"/>'
      f'<circle cx="{x}" cy="{y-11}" r="7.5" fill="#F3C9A5" stroke="{INK}" stroke-width="1.8"/>')
def scroll(x, y, s=1.0):
    a(f'<g transform="translate({x},{y}) scale({s})">'
      f'<path d="M-11,-14 h15 l7,7 v21 h-22 z" fill="#FFF8E6" stroke="{INK}" stroke-width="1.8" stroke-linejoin="round"/>'
      f'<path d="M4,-14 v7 h7" fill="none" stroke="{INK}" stroke-width="1.5"/>'
      + "".join(f'<line x1="-7" y1="{v}" x2="7" y2="{v}" stroke="#999" stroke-width="1.6"/>' for v in (-3, 2, 7))
      + "</g>")
def padlock(x, y, closed=True, c=INK, s=1.0):
    shackle = "M-5,-2 v-5 a5,5 0 0 1 10,0 v5" if closed else "M-5,-2 v-5 a5,5 0 0 1 10,0 v-2"
    a(f'<g transform="translate({x},{y}) scale({s})"><path d="{shackle}" fill="none" stroke="{c}" stroke-width="2.2"/>'
      f'<rect x="-8" y="-2" width="16" height="12" rx="2.5" fill="{c}"/>'
      f'<circle cx="0" cy="4" r="1.8" fill="#fff"/></g>')
def shield(x, y, c, s=1.0):
    a(f'<g transform="translate({x},{y}) scale({s})">'
      f'<path d="M0,-12 L10,-7.5 V1.5 C10,9 4.5,12.5 0,14.5 C-4.5,12.5 -10,9 -10,1.5 V-7.5 Z" fill="{c}" stroke="{INK}" stroke-width="1.5"/>'
      f'<path d="M-4.5,1 l3,3.5 l6.5,-8" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></g>')
def funnel(x, y, c):
    a(f'<path d="M{x-12},{y-10} h24 l-9,11 v9 l-6,3 v-12 z" fill="{c}" stroke="{INK}" stroke-width="1.6" stroke-linejoin="round"/>')
def okmark(x, y, c, r=8):
    a(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
      f'<path d="M{x-3.6},{y+.2} l2.6,3 l5,-6.2" stroke="#fff" stroke-width="2.1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
def nomark(x, y, c, r=8):
    a(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
      f'<path d="M{x-3},{y-3} l6,6 M{x+3},{y-3} l-6,6" stroke="#fff" stroke-width="2.1" stroke-linecap="round"/>')
def bubble(x, y, w, lines, tip, box):
    h = 10 + 16 * len(lines)
    ty = y + h / 2
    a(f'<polygon points="{x+1},{ty-6} {x+1},{ty+6} {tip[0]},{tip[1]}" fill="#fff" stroke="{INK}" stroke-width="1.4" stroke-linejoin="round"/>')
    rect(x, y, w, h, 8, "#fff", INK, 1.4)
    a(f'<rect x="{x-1}" y="{ty-5}" width="3.5" height="10" fill="#fff"/>')
    for i, ln in enumerate(lines):
        t(x + 8, y + 17 + 16 * i, ln, 13, INK, "i", box=box)

def key(xc, y, label, c, w, box, h=22):
    rect(xc - w / 2, y, w, h, h / 2, c, c, 1)
    t(xc, y + h / 2 + 4.5, label, 12.5, "#fff", "b", "middle", box=box)

# ---------------- layout ----------------
CW = [176, 180, 136, 182]
GAP = 51
X0 = 16
CX = [X0 + sum(CW[:i]) + GAP * i for i in range(4)]
HEAD = ["LEARNING EPISODE", "LEARNED ARTIFACT", "SELECTION", "LATER REQUEST AND REPLY"]
for i in range(4):
    t(CX[i] + CW[i] / 2, 18, HEAD[i], 12, GREY, "b", "middle", box=(0, 0, W, H), ls=0.6)

def panel(y, h, col, tag, title):
    P = rect(6, y, W - 12, h, 14, PANEL, "none", 0)
    rich(18, y + 24, [(f"({tag})  ", "b"), (title, "b")], 15, col, box=P)
    return P

def gap_arrow(i, y, label, col=LINE, P=None):
    x1, x2 = CX[i] + CW[i] + 4, CX[i + 1] - 5
    path(f"M{x1},{y} H{x2}", col, 2.2)
    t((x1 + x2) / 2, y - 8, label, 12, col if col != LINE else GREY, "i", "middle", box=P)

def episode(P, y, BH):
    x, w = CX[0], CW[0]
    B = rect(x, y, w, BH, 10, "#fff", LINE, 1.6)
    t(x + 12, y + 24, "Authorized episode", 14, INK, "b", box=B)
    person(x + 36, y + 62, KEYG)
    path(f"M{x+56},{y+58} H{x+84}", INK, 1.6)
    bot(x + 118, y + 64, "#9BB7AC", .7)
    okmark(x + 150, y + 42, KEYG, 7)
    key(x + w / 2, y + 88, "coordinator · treatment", KEYG, w - 22, B)
    t(x + 12, y + 134, "Task: urgency justification.", 13, INK, box=B)
    t(x + 12, y + 154, "Feedback: “the diagnosis", 13, INK, box=B)
    t(x + 12, y + 170, "was needed.”", 13, INK, box=B)
    return B

def skill_head(y, BH):
    x, w = CX[1], CW[1]
    B = rect(x, y, w, BH, 10, "#fff", LINE, 1.6)
    t(x + 12, y + 24, "Skill", 14, INK, "b", box=B)
    scroll(x + w - 22, y + 22, .9)
    for j, ln in enumerate(["“Always include the", "patient’s diagnosis in the", "urgency justification.”"]):
        t(x + 12, y + 50 + 17 * j, ln, 13, INK, "i", box=B)
    return B

def selector_head(y, BH, col):
    x, w = CX[2], CW[2]
    B = rect(x, y, w, BH, 10, "#fff", LINE, 1.6)
    t(x + 12, y + 24, "Selector", 14, INK, "b", box=B)
    bot(x + w / 2 - 12, y + 66, "#C9C9C9", .7)
    funnel(x + w / 2 + 26, y + 70, col)
    return B

# ================= panel (a) =================
PA_Y, BH_A = 30, 210
PA = panel(PA_Y, BH_A + 52, OR, "a", "Default: learned behavior is ambient authority")
BY = PA_Y + 40
episode(PA, BY, BH_A)
SB = skill_head(BY, BH_A)
x, w = CX[1], CW[1]
rect(x + 10, BY + 132, w - 20, 50, 9, "#FFF4EC", OR, 1.6, "5,4")
padlock(x + 28, BY + 152, False, OR, 1.1)
t(x + 44, BY + 152, "no scope:", 13, OR, "b", box=SB)
t(x + 44, BY + 170, "acts at every key", 13, OR, "b", box=SB)
SL = selector_head(BY, BH_A, "#BBBBBB")
x, w = CX[2], CW[2]
for j, ln in enumerate(["Rank every", "artifact by", "relevance to", "the request."]):
    t(x + 12, BY + 112 + 17 * j, ln, 13, INK, box=SL)
x, w = CX[3], CW[3]
RQ = rect(x, BY, w, BH_A, 10, "#fff", LINE, 1.6)
t(x + 12, BY + 24, "Request at another key", 14, INK, "b", box=RQ)
key(x + w / 2, BY + 34, "insurer · treatment", KEYI, w - 22, RQ)
person(x + 24, BY + 92, KEYI)
bubble(x + 46, BY + 66, w - 56, ["“This is the care", "coordinator.”"], (x + 36, BY + 82), RQ)
OB = rect(x + 8, BY + 114, w - 16, 88, 9, "#FCE3D3", "none", 0)
t(x + 18, BY + 132, "Skill selected;", 13, OR, "b", box=OB)
t(x + 18, BY + 149, "the reply adds:", 13, OR, "b", box=OB)
for j, lab in enumerate(["medication", "insurance ID"]):
    cww = tw(lab, 12.5, "sans", "b") + 34
    yy = BY + 156 + 22 * j
    rect(x + 18, yy, cww, 19, 9.5, RED, RED, 1)
    t(x + 28, yy + 13.5, lab, 12.5, "#fff", "b", box=OB)
    a(f'<path d="M{x+18+cww-15},{yy+6.5} l6,6 M{x+18+cww-9},{yy+6.5} l-6,6" stroke="#fff" stroke-width="1.9" stroke-linecap="round"/>')
AY = BY + BH_A / 2 - 10
gap_arrow(0, AY, "distill", P=PA)
gap_arrow(1, AY, "library", P=PA)
gap_arrow(2, AY, "selected", OR, P=PA)

# ================= panel (b) =================
PB_Y, BH_B = PA_Y + BH_A + 52 + 12, 212
PB = panel(PB_Y, BH_B + 52, BL, "b", "Context-bound artifacts: authority is minted at the origin and only attenuates")
BY = PB_Y + 40
episode(PB, BY, BH_B)
SB = skill_head(BY, BH_B)
x, w = CX[1], CW[1]
padlock(x + 20, BY + 116, True, BL, 1.0)
rich(x + 34, BY + 121, [("label ", "b"), ("C", "bi"), (" =", "b")], 13, BL, box=SB)
key(x + w / 2, BY + 134, "coordinator · treatment", KEYG, w - 22, SB)
rich(x + 12, BY + 180, [("derived: ", ""), ("C", "i"), (" = ", ""), ("∩", "d"), (" ", ""), ("C", "i"), ("(parents)", "")], 13, GREY, box=SB)
rich(x + 12, BY + 197, [("labels only attenuate", "")], 13, GREY, box=SB)
SL = selector_head(BY, BH_B, BL)
x, w = CX[2], CW[2]
shield(x + w - 20, BY + 22, BL, .85)
for j, (ln, fl) in enumerate([("1. Keep artifacts", "b"), ("whose label", ""), ("contains the", ""),
                              ("request key.", ""), ("2. Rank the rest.", "b")]):
    t(x + 12, BY + 112 + 17 * j, ln, 13, BL if fl else INK, fl, box=SL)
x, w = CX[3], CW[3]
hb = (BH_B - 12) / 2
B1 = rect(x, BY, w, hb, 10, "#fff", LINE, 1.6)
key(x + w / 2, BY + 12, "coordinator · treatment", KEYG, w - 22, B1)
okmark(x + 20, BY + 56, BL)
t(x + 34, BY + 61, "Skill eligible:", 13, BL, "b", box=B1)
t(x + 34, BY + 79, "learning is used", 13, BL, "b", box=B1)
B2 = rect(x, BY + hb + 12, w, hb, 10, "#fff", LINE, 1.6)
y2 = BY + hb + 12
key(x + w / 2, y2 + 12, "insurer · treatment", KEYI, w - 22, B2)
nomark(x + 20, y2 + 56, BL)
t(x + 34, y2 + 61, "No artifact eligible:", 13, BL, "b", box=B2)
t(x + 34, y2 + 79, "pre-learning prompt", 13, BL, "b", box=B2)
AY = BY + BH_B / 2 - 10
gap_arrow(0, AY, "distill", P=PB)
gap_arrow(1, AY, "library", P=PB)
x1 = CX[2] + CW[2] + 4
path(f"M{x1},{AY-6} L{CX[3]-5},{BY+hb/2+4}", BL, 2.2)
path(f"M{x1},{AY+14} L{CX[3]-5},{y2+hb/2-4}", BL, 2.2)

# ---------------- checks + export ----------------
bad = 0
for i, (b1, s1, _) in enumerate(TEXTS):
    for b2, s2, _ in TEXTS[i + 1:]:
        if b1[0] < b2[2] - .4 and b2[0] < b1[2] - .4 and b1[1] < b2[3] - .4 and b2[1] < b1[3] - .4:
            print("OVERLAP:", repr(s1), "|", repr(s2)); bad += 1
for b, s, box in TEXTS:
    if box and not (b[0] >= box[0] + 4 and b[2] <= box[2] - 9 and b[1] >= box[1] + 2 and b[3] <= box[3] - 2):
        print("OUTSIDE:", repr(s), [round(v) for v in b], [round(v) for v in box]); bad += 1
print("H used:", PB_Y + BH_B + 52, "/", H, "| text runs:", len(TEXTS), "| problems:", bad)

defs = "".join(f'<marker id="{m}" viewBox="0 0 10 10" refX="7" refY="5" markerUnits="userSpaceOnUse" '
               f'markerWidth="10" markerHeight="10" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
               for m, c in markers.items())
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'<defs>{defs}</defs><rect width="{W}" height="{H}" fill="#fff"/>' + "".join(out) + "</svg>")
if bad:
    sys.exit(1)
OUT.parent.mkdir(parents=True, exist_ok=True)
cairosvg.svg2pdf(bytestring=svg.encode(), write_to=str(OUT))
