"""Figuras do artigo ANA-ML 3.0 (diagramas UML desenhados em matplotlib; PDF vetorial + PNG).

    .venv/bin/python paper/anaml3/figures.py

Unidades isotrópicas: a largura do desenho tem 100 unidades = 6,8 in. Arestas ortogonais com
pontos de passagem explícitos, para que nenhuma linha atravesse uma caixa.
Paleta dos artigos anteriores (azul #2a78d6, laranja #eb6834, água #1baf7a); o núcleo ANA em cinza.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(__file__).parent / "figures"
INK, INK2, GRAY = "#0b0b0b", "#52514e", "#9a9893"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
FILL = {BLUE: "#eef4fc", ORANGE: "#fdf0ea", AQUA: "#e9f7f1", GRAY: "#f3f2ef"}
WIDTH_IN = 6.8
LINE_H = 1.5
FS_NAME, FS_ATTR, FS_STEREO, FS_LABEL, FS_NOTE = 6.2, 5.4, 5.2, 5.0, 5.3

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "figure.dpi": 300})

P = tuple[float, float]


@dataclass
class Box:
    x: float
    y: float  # topo
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def r(self) -> float:
        return self.x + self.w

    @property
    def b(self) -> float:
        return self.y - self.h

    def ym(self, f: float = 0.5) -> float:
        return self.y - f * self.h


class Diagram:
    def __init__(self, height: float) -> None:
        self.fig, self.ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * height / 100))
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, height)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.fig.subplots_adjust(0, 0, 1, 1)
        self._renderer = self.fig.canvas.get_renderer()
        self.rects: list[tuple[str, float, float, float, float]] = []  # caixas (nome, x0, y0, x1, y1)
        self.labels: list = []

    def tw(self, text: str, size: float, weight: str = "normal") -> float:
        """Largura do texto em unidades do desenho (medida pelo renderizador)."""
        t = self.ax.text(0, 0, text, fontsize=size, fontweight=weight)
        bb = t.get_window_extent(renderer=self._renderer)
        t.remove()
        inv = self.ax.transData.inverted()
        return inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]

    def size(self, name: str, attrs: tuple[str, ...] = (), stereo: str = "") -> float:
        widths = [self.tw(name, FS_NAME, "bold")] + [self.tw(a, FS_ATTR) for a in attrs]
        if stereo:
            widths.append(self.tw(f"«{stereo}»", FS_STEREO))
        return max(widths) + 1.6

    # --- molduras e caixas -----------------------------------------------------
    def frame(self, x: float, y: float, w: float, h: float, name: str, color: str) -> None:
        self.ax.add_patch(Rectangle((x, y - h), w, h, facecolor=FILL[color], edgecolor=color, linewidth=0.8,
                                    alpha=0.5, zorder=0))
        tab = len(name) * 0.95 + 2.2
        self.ax.add_patch(Rectangle((x, y), tab, 2.4, facecolor=FILL[color], edgecolor=color, linewidth=0.8, zorder=0))
        self.ax.text(x + 1.0, y + 1.2, name, va="center", fontsize=6.8, fontweight="bold", color=color)

    def cls(self, cx: float, y: float, name: str, attrs: tuple[str, ...] = (), stereo: str = "",
            color: str = BLUE, abstract: bool = False, core: bool = False, w: float | None = None) -> Box:
        w = max(w or 0, self.size(name, attrs, stereo))
        head = (2 if stereo else 1) * LINE_H + 0.6
        body = len(attrs) * LINE_H + 0.6 if attrs else 0.9
        box = Box(cx - w / 2, y, w, head + body)
        edge = GRAY if core else color
        self.ax.add_patch(Rectangle((box.x, box.b), w, box.h, facecolor="white", edgecolor=edge, linewidth=0.9,
                                    zorder=2))
        self.rects.append((name, box.x, box.b, box.r, box.y))
        self.ax.plot([box.x, box.r], [y - head, y - head], color=edge, linewidth=0.6, zorder=3)
        ty = y - 0.3 - LINE_H / 2
        if stereo:
            self.ax.text(cx, ty, f"«{stereo}»", ha="center", va="center", fontsize=FS_STEREO, color=INK2, zorder=4)
            ty -= LINE_H
        self.ax.text(cx, ty, name, ha="center", va="center", fontsize=FS_NAME, fontweight="bold",
                     fontstyle="italic" if abstract else "normal", color=INK, zorder=4)
        for i, a in enumerate(attrs):
            self.ax.text(box.x + 0.8, y - head - 0.3 - LINE_H * (i + 0.5), a, va="center", fontsize=FS_ATTR,
                         color=INK2, zorder=4)
        return box

    # --- arestas ---------------------------------------------------------------
    def route(self, pts: list[P], kind: str = "assoc", label: str = "", at: P | None = None,
              rot: float = 0, color: str = INK2) -> None:
        """Polilinha ortogonal; ``kind`` define o fim: assoc (seta aberta), gen (triângulo vazado),
        dep (tracejada), comp (losango na origem, sem seta), join (sem seta: junta-se a outra aresta)."""
        pts = [(float(x), float(y)) for x, y in pts]
        ls = "--" if kind == "dep" else "-"
        xs, ys = zip(*pts)
        if kind in ("join", "comp"):
            self.ax.plot(xs, ys, color=color, linewidth=0.7, linestyle=ls, zorder=1, solid_capstyle="butt")
        else:
            self.ax.plot(xs[:-1], ys[:-1], color=color, linewidth=0.7, linestyle=ls, zorder=1)
            style = "-|>" if kind in ("gen", "assoc", "dep") else "-"
            arrow = FancyArrowPatch(pts[-2], pts[-1], arrowstyle=style, mutation_scale=9 if kind == "gen" else 6,
                                    linewidth=0.7, color=color, linestyle=ls, shrinkA=0, shrinkB=0, zorder=1)
            if kind == "gen":
                arrow.set_facecolor("white")
            self.ax.add_patch(arrow)
        if kind == "comp":
            (x0, y0), (x1, y1) = pts[0], pts[1]
            dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
            s, t = 1.1, 0.55
            diamond = [(x0, y0), (x0 + dx * s - dy * t, y0 + dy * s + dx * t), (x0 + 2 * dx * s, y0 + 2 * dy * s),
                       (x0 + dx * s + dy * t, y0 + dy * s - dx * t)]
            self.ax.add_patch(Polygon(diamond, closed=True, facecolor=color, edgecolor=color, zorder=5))
        if label and at:
            t = self.ax.text(*at, label, ha="center", va="center", fontsize=FS_LABEL, color=INK2, rotation=rot,
                             zorder=6, bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none",
                                                 alpha=0.9))
            self.labels.append((label, t))

    def note(self, x: float, y: float, text: str, color: str) -> None:
        self.ax.text(x, y, text, fontsize=FS_NOTE, color=INK, va="top", ha="left", zorder=6, linespacing=1.4,
                     bbox=dict(boxstyle="round,pad=0.35", facecolor=FILL[color], edgecolor=color, linewidth=0.7))

    def check_layout(self, name: str) -> list[str]:
        """Rótulo sobre caixa, caixa sobre caixa e desenho fora da largura: problemas de layout."""
        problems = []
        inv = self.ax.transData.inverted()
        for label, t in self.labels:
            bb = t.get_window_extent(renderer=self._renderer)
            (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
            for rname, rx0, ry0, rx1, ry1 in self.rects:
                if x0 < rx1 - 0.15 and x1 > rx0 + 0.15 and y0 < ry1 - 0.15 and y1 > ry0 + 0.15:
                    problems.append(f"{name}: rótulo '{label}' sobre a caixa {rname}")
        for i, a in enumerate(self.rects):
            for b in self.rects[i + 1:]:
                if a[1] < b[3] and a[3] > b[1] and a[2] < b[4] and a[4] > b[2]:
                    problems.append(f"{name}: caixas {a[0]} e {b[0]} se sobrepõem")
            if a[1] < 0 or a[3] > 100:
                problems.append(f"{name}: caixa {a[0]} fora da largura ({a[1]:.1f}–{a[3]:.1f})")
        for t in self.ax.texts:
            bb = t.get_window_extent(renderer=self._renderer)
            x0, x1 = inv.transform((bb.x0, 0))[0], inv.transform((bb.x1, 0))[0]
            if x0 < -0.5 or x1 > 100.5:
                problems.append(f"{name}: texto fora da largura: {t.get_text()[:40]!r} ({x0:.1f}–{x1:.1f})")
        return problems

    def save(self, name: str) -> None:
        for problem in self.check_layout(name):
            print("LAYOUT:", problem)
        OUT.mkdir(exist_ok=True)
        for ext in ("pdf", "png"):
            self.fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
        plt.close(self.fig)


# ----------------------------------------------------------------------------
# Fig. 1 — pacotes
# ----------------------------------------------------------------------------
def packages() -> None:
    d = Diagram(52)
    boxes: dict[str, Box] = {}

    def pkg(x, y, w, h, name, color, body, req):
        d.ax.add_patch(Rectangle((x, y - h), w, h, facecolor=FILL[color], edgecolor=color, linewidth=0.9, zorder=2))
        tab = len(name) * 1.0 + 2.4
        d.ax.add_patch(Rectangle((x, y), tab, 2.6, facecolor=FILL[color], edgecolor=color, linewidth=0.9, zorder=2))
        d.ax.text(x + 1.0, y + 1.3, name, va="center", fontsize=7, fontweight="bold", color=color, zorder=3)
        d.ax.text(x + 1.0, y - 1.5, body, va="top", fontsize=5.8, color=INK2, linespacing=1.4, zorder=3)
        d.ax.text(x + w - 1.0, y - h + 1.0, req, ha="right", va="bottom", fontsize=5.6, color=color, zorder=3,
                  fontweight="bold")
        boxes[name] = Box(x, y, w, h)

    pkg(1, 47, 30, 11, "Cognitive", BLUE, "CognitiveComponent, LLMComponent,\nDeterministicComponent,\n"
        "PromptSpecification, Budget, Transcript", "R1 R2 R9")
    pkg(35, 47, 30, 11, "Epistemic", BLUE, "Evidence (provenance), Judgment,\nProbabilisticBelief, Calibrator,\n"
        "Choice, DecisionRule, Justification", "R3 R4 R5")
    pkg(69, 47, 30, 11, "Enforcement", ORANGE, "enforcement: regimented | regulated\nDetectionModel, Sanction,\n"
        "HarmPenalty, NormMonitor, Strategy", "R6")
    pkg(35, 29.5, 30, 12, "ANA core", GRAY, "Agent, Role, AgentGoal, Action, Plan\nNorm (addressee, deontic,\n"
        "activation, expiration, reward,\npunishment); Collect, Analyze,\nDecision, Effector", "ANA (2022), unchanged")
    pkg(1, 13, 30, 11, "Norm Governance", ORANGE, "NormRecommender, NormValidator,\nNormAuditor, NormChange,\n"
        "SafetyBound, HumanSupervisor", "R7 R8")
    pkg(35, 11.5, 30, 9.5, "Institutional", AQUA, "Institution, Role (missions,\nauthority), Mission, Scene", "R10")
    pkg(69, 13, 30, 11, "Open Population", AQUA, "AgentPopulation (openness),\nEntryProtocol, ExitProtocol,\n"
        "Reputation, TrustModel", "R11 R12")
    core = boxes["ANA core"]
    cog, epi, enf = boxes["Cognitive"], boxes["Epistemic"], boxes["Enforcement"]
    gov, inst, opn = boxes["Norm Governance"], boxes["Institutional"], boxes["Open Population"]
    d.route([(cog.cx, cog.b), (cog.cx, core.ym(0.25)), (core.x, core.ym(0.25))], "dep")
    d.route([(epi.x + 24, epi.b), (epi.x + 24, core.y)], "dep")
    d.route([(enf.cx, enf.b), (enf.cx, core.ym(0.25)), (core.r, core.ym(0.25))], "dep")
    d.route([(gov.cx, gov.y + 2.6), (gov.cx, core.ym(0.8)), (core.x, core.ym(0.8))], "dep")
    d.route([(inst.x + 24, inst.y), (inst.x + 24, core.b)], "dep")
    d.route([(opn.cx, opn.y + 2.6), (opn.cx, core.ym(0.8)), (core.r, core.ym(0.8))], "dep")
    d.route([(epi.x, epi.ym(0.5)), (cog.r, cog.ym(0.5))], "dep")
    d.route([(opn.x, inst.ym(0.5)), (inst.r, inst.ym(0.5))], "dep")
    d.route([(gov.x + 5, gov.y + 2.6), (gov.x + 5, cog.b)], "dep")
    d.ax.text(50, -0.8, "dashed arrows: «import» dependencies. Norm Governance uses Cognitive (its functions are "
              "realized by cognitive components); Open Population uses Institutional (agents enter its roles)",
              ha="center", fontsize=5.4, color=INK2)
    d.save("anaml3_packages")


# ----------------------------------------------------------------------------
# Fig. 2 — Cognitive + Epistemic
# ----------------------------------------------------------------------------
def cognitive_epistemic() -> None:
    d = Diagram(66)
    d.frame(1, 62.5, 44, 57, "Cognitive", BLUE)
    d.frame(48, 62.5, 51, 57, "Epistemic", BLUE)
    cc = d.cls(21.5, 58, "CognitiveComponent", ("stage: Stage",), abstract=True)
    det = d.cls(12, 46, "DeterministicComponent", ("inputs: Concept[*]",))
    llm = d.cls(36.5, 46, "LLMComponent", ("model: String", "effort: String"), w=13)
    prompt = d.cls(36.5, 33, "PromptSpecification", ("roleStatement: String", "inputs: Concept[*]",
                                                       "outputSchema: Schema"))
    trans = d.cls(36.5, 20, "Transcript", ("prompt, output, cost",))
    budget = d.cls(12.5, 33, "Budget", ("maxCost: Real", "maxCalls: Integer", "onExhausted: fallback|abstain"))
    d.cls(9.5, 20, "Stage", ("Collect", "Analyze", "Decision", "Effector", "Governance"), "enumeration")
    d.route([(det.cx, det.y), (det.cx, 50.5), (cc.cx, 50.5)], "join")
    d.route([(llm.cx, llm.y), (llm.cx, 50.5), (cc.cx, 50.5), (cc.cx, cc.b)], "gen")
    d.route([(llm.x, llm.ym(0.55)), (det.r, llm.ym(0.55))], "assoc", "fallback 1", ((llm.x + det.r) / 2, llm.ym(0.55) + 1.0))
    d.route([(llm.cx, llm.b), (llm.cx, prompt.y)], "comp", "1", (llm.cx + 1.4, (llm.b + prompt.y) / 2))
    d.route([(llm.x + 2.5, llm.b), (llm.x + 2.5, 37), (budget.cx, 37), (budget.cx, budget.y)], "assoc",
            "budget 1", ((llm.x + budget.cx) / 2, 37.9))
    d.route([(prompt.cx, prompt.b), (prompt.cx, trans.y)], "line", "records *", (prompt.cx + 3.6, (prompt.b + trans.y) / 2))

    ev = d.cls(60.5, 58, "Evidence", ("provenance: Provenance", "time: Integer"))
    judg = d.cls(86, 58, "Judgment", ("proposition: String",), "Analyze")
    cal = d.cls(60.5, 46, "Calibrator", ("method: String",))
    bel = d.cls(86, 46, "ProbabilisticBelief", ("probability: Real [0,1]",))
    d.cls(60.5, 33, "Provenance", ("confirmedOutcome", "agentVerdict", "observation"), "enumeration")
    ch = d.cls(86, 33, "Choice", ("outcome: comply|violate",), "Decision")
    just = d.cls(60.5, 20, "Justification", ("text: String",))
    rule = d.cls(86, 20, "DecisionRule", ("kind: expectedValue|strategy|llm",))
    d.route([(judg.cx, judg.b), (judg.cx, bel.y)], "assoc", "produces 1", (judg.cx + 4.6, (judg.b + bel.y) / 2))
    d.route([(ch.cx, ch.y), (ch.cx, bel.b)], "assoc", "uses 0..1", (ch.cx + 4.2, (ch.y + bel.b) / 2))
    d.route([(ch.cx, ch.b), (ch.cx, rule.y)], "assoc", "applies 1", (ch.cx + 4.2, (ch.b + rule.y) / 2))
    d.route([(bel.x, bel.ym()), (cal.r, bel.ym())], "assoc", "calibratedBy 0..1", ((bel.x + cal.r) / 2, bel.ym() + 1.0))
    d.route([(cal.cx, cal.y), (cal.cx, ev.b)], "assoc", "trainingSet *", (cal.cx + 4.4, (cal.y + ev.b) / 2))
    d.route([(ch.x, ch.ym(0.55)), (72, ch.ym(0.55)), (72, just.ym()), (just.r, just.ym())], "assoc",
            "justifiedBy 0..1", (72, (ch.ym(0.55) + just.ym()) / 2 - 0.5), rot=90)
    d.route([(ch.r, ch.ym(0.55)), (97.6, ch.ym(0.55)), (97.6, 60.5), (judg.cx, 60.5)], "join")
    d.route([(judg.cx, judg.y), (judg.cx, 60.5), (cc.cx, 60.5), (cc.cx, cc.y)], "assoc", "realizedBy 1",
            (60, 60.5))
    d.route([(llm.r, llm.ym(0.3)), (46.5, llm.ym(0.3)), (46.5, ev.ym(0.35)), (ev.x, ev.ym(0.35))], "assoc",
            "evidence *", (46.5, 50), rot=90)
    d.note(1.5, 4.3, "C1 fallback.stage = stage     C2 a Judgment realized by an LLM excludes Reward, Sanction, "
           "DetectionModel, HarmPenalty from its prompt     C3 an LLM belief used\nby a Choice is calibrated     "
           "C4 calibrators are trained on confirmed outcomes     C9 every LLMComponent has a Budget     "
           "C12 evidence in a prompt declares its provenance", BLUE)
    d.save("anaml3_cognitive_epistemic")


# ----------------------------------------------------------------------------
# Fig. 3 — Enforcement + Norm Governance
# ----------------------------------------------------------------------------
def enforcement_governance() -> None:
    d = Diagram(62)
    d.frame(1, 58.5, 45, 52, "Enforcement", ORANGE)
    d.frame(49, 58.5, 50, 52, "Norm Governance", ORANGE)
    norm = d.cls(23, 54, "Norm", ("deontic, addressee, activation", "enforcement: Enforcement",
                                  "adaptable: Boolean"), "ANA core", core=True)
    mon = d.cls(9.2, 38, "NormMonitor", ("confirms outcomes", "applies sanctions"), color=ORANGE)
    det = d.cls(23.8, 38, "DetectionModel", ("p: Real [0,1]",), color=ORANGE)
    sanc = d.cls(38.2, 38, "Sanction", ("size: Real", "scale k: Real"), color=ORANGE)
    d.cls(8.5, 26, "Enforcement", ("regimented", "regulated"), "enumeration", color=ORANGE)
    d.cls(23.8, 26, "HarmPenalty", ("H: Real",), color=ORANGE)
    d.cls(24, 15, "ComplianceStrategy", ("Social | Rebellious | Selfish |", "Pressured | Opportunistic"),
          "DecisionRule", color=ORANGE)
    d.route([(mon.cx, mon.y), (mon.cx, norm.ym(0.55)), (norm.x, norm.ym(0.55))], "assoc", "monitors *",
            (mon.cx, norm.ym(0.55) + 1.0))
    d.route([(det.cx, norm.b), (det.cx, det.y)], "assoc", "detection 0..1", (det.cx - 5.0, (norm.b + det.y) / 2))
    d.route([(norm.r, norm.ym(0.8)), (sanc.cx, norm.ym(0.8)), (sanc.cx, sanc.y)], "assoc", "sanction 0..1",
            (sanc.cx + 3.6, (norm.ym(0.8) + sanc.y) / 2 - 0.6))

    rec = d.cls(58, 54, "NormRecommender", (), "Governance", color=ORANGE)
    val = d.cls(74, 54, "NormValidator", (), "Governance", color=ORANGE)
    aud = d.cls(90, 54, "NormAuditor", ("reports: AuditReport",), "Governance", color=ORANGE)
    chg = d.cls(64, 40, "NormChange", ("parameters, rationale", "status: proposed|applied|rejected"), color=ORANGE)
    bnd = d.cls(90, 40, "SafetyBound", ("parameter: String", "low, high: Real"), "deterministic", color=ORANGE)
    ver = d.cls(62, 26, "NormVersion", ("version: Integer",), color=ORANGE)
    sup = d.cls(90, 26, "HumanSupervisor", ("automated: Boolean",), color=ORANGE)
    cf = d.cls(74, 13, "CounterfactualAudit", ("same evidence, other incentives",), color=ORANGE)
    d.route([(rec.cx, rec.b), (rec.cx, chg.y)], "assoc", "proposes *", (rec.cx + 4.4, (rec.b + chg.y) / 2))
    d.route([(val.cx, val.b), (val.cx, chg.y)], "assoc", "checks", (val.cx + 3.2, (val.b + chg.y) / 2))
    yb = bnd.ym(0.6)
    d.route([(chg.r, yb), (bnd.x, yb)], "assoc", "checkedBy 1..*", ((chg.r + bnd.x) / 2, yb + 1.0))
    xa = chg.r - 2.0
    d.route([(xa, chg.b), (xa, sup.ym()), (sup.x, sup.ym())], "assoc", "approvedBy 1",
            ((xa + sup.x) / 2, sup.ym() + 1.0))
    d.route([(ver.cx, chg.b), (ver.cx, ver.y)], "assoc", "produces 0..1", (ver.cx - 4.6, (chg.b + ver.y) / 2))
    d.route([(ver.x, ver.ym()), (47.5, ver.ym()), (47.5, 56.2), (norm.cx, 56.2), (norm.cx, norm.y)], "assoc",
            "version of 1", (36, 56.2))
    d.route([(aud.r, aud.ym()), (98.2, aud.ym()), (98.2, cf.ym()), (cf.r, cf.ym())], "assoc", "performs *",
            ((98.2 + cf.r) / 2, cf.ym() + 1.0))
    d.note(1.5, 4.3, "C5 regimented norms are not deliberated     C6 regulated norms declare a DetectionModel and a "
           "Sanction     C7 applied changes pass a SafetyBound and a HumanSupervisor\nC8 an LLM choice to violate "
           "carries a Justification     Recommender, Validator and Auditor are each realized by a "
           "CognitiveComponent (LLM or deterministic)", ORANGE)
    d.save("anaml3_enforcement_governance")


# ----------------------------------------------------------------------------
# Fig. 4 — Institutional + Open Population
# ----------------------------------------------------------------------------
def organization() -> None:
    d = Diagram(47)
    d.frame(1, 42.5, 53, 37, "Institutional", AQUA)
    d.frame(57, 42.5, 42, 37, "Open Population", AQUA)
    inst = d.cls(10.5, 38, "Institution", ("name: String",), color=AQUA)
    role = d.cls(28, 38, "Role", ("maxMembers: Integer",), "ANA core", core=True)
    mis = d.cls(46, 38, "Mission", ("goal: AgentGoal",), color=AQUA)
    auth = d.cls(28, 24, "Authority", ("norms: Norm[*]", "parameters: String[*]"), color=AQUA)
    scene = d.cls(10.5, 24, "Scene", ("norms: Norm[*]",), color=AQUA)
    y = role.ym(0.6)
    d.route([(inst.r, y), (role.x, y)], "comp", "*", (role.x - 1.2, y + 0.9))
    d.route([(role.r, y), (mis.x, y)], "assoc", "*", (mis.x - 1.2, y + 0.9))
    d.route([(role.cx, role.b), (role.cx, auth.y)], "comp", "authority 0..1", (role.cx + 5.0, (role.b + auth.y) / 2))
    d.route([(inst.cx, inst.b), (inst.cx, scene.y)], "comp", "scenes *", (inst.cx + 3.6, (inst.b + scene.y) / 2))

    pop = d.cls(68, 38, "AgentPopulation", ("openness: closed|open",), color=AQUA)
    trust = d.cls(90, 38, "TrustModel", ("direct experience", "+ reputation"), color=AQUA)
    entry = d.cls(67, 24, "EntryProtocol", ("assigns role, missions", "norm awareness"), color=AQUA)
    rep = d.cls(90, 24, "Reputation", ("beta model over", "detected NormEvents"), color=AQUA)
    ext = d.cls(67, 12, "ExitProtocol", ("open designated obligations", "become violations"), color=AQUA)
    d.route([(pop.r, pop.ym(0.35)), (trust.x, pop.ym(0.35))], "assoc", "0..1", ((pop.r + trust.x) / 2, pop.ym(0.35) + 0.9))
    d.route([(trust.cx, trust.b), (trust.cx, rep.y)], "assoc", "1", (trust.cx + 1.4, (trust.b + rep.y) / 2))
    d.route([(pop.cx - 1, pop.b), (pop.cx - 1, entry.y)], "comp", "entry 0..1", (pop.cx - 5.6, (pop.b + entry.y) / 2))
    d.route([(pop.r, pop.ym(0.8)), (78, pop.ym(0.8)), (78, ext.ym()), (ext.r, ext.ym())], "comp", "exit 0..1",
            (78, 20), rot=90)
    d.route([(entry.x, entry.ym()), (55.5, entry.ym()), (55.5, 40.6), (inst.cx, 40.6), (inst.cx, inst.y)], "assoc",
            "admits into", (33, 40.6))
    d.note(1.5, 3.3, "C10 a NormChange is approved only by a supervisor whose Role has Authority over the norm and its "
           "parameters     C11 an open population declares an EntryProtocol", AQUA)
    d.save("anaml3_organization")


# ----------------------------------------------------------------------------
# Fig. 5 — perfil UML aplicado: Estudo 2 × Estudo 3 recalibrado
# ----------------------------------------------------------------------------
def profile_example() -> None:
    d = Diagram(47)
    d.frame(1, 43, 47, 41, "Study 2: one LLM call (ill-formed)", ORANGE)
    d.frame(51, 43, 48, 41, "Study 3 with recalibration (well-formed)", BLUE)
    ag = d.cls(13, 39, "alertingAgent", ("inputs = {Vitals, Findings,", "Reward, Sanction, Detection,",
                                         "Harm, NormativeRecord}"), "LLMComponent", color=ORANGE)
    ju = d.cls(37, 39, "judgeAlarm", (), "Judgment", color=ORANGE)
    be = d.cls(37, 28, "statedBelief", ("calibratedBy = ∅",), "ProbabilisticBelief", color=ORANGE)
    ch = d.cls(13, 22, "complyOrViolate", ("rule = llm", "justification = yes"), "Choice", color=ORANGE)
    no = d.cls(37, 14, "ICU-SPO2-LOW …", ("p = 0.3, s = 5",), "Regulated", core=True)
    d.route([(ju.x, ju.ym(0.5)), (ag.r, ju.ym(0.5))], "assoc", "realizedBy", ((ju.x + ag.r) / 2, ju.ym(0.5) + 1.0))
    d.route([(ch.cx, ch.y), (ch.cx, ag.b)], "assoc", "realizedBy", (ch.cx + 4.0, (ch.y + ag.b) / 2))
    d.route([(ju.cx, ju.b), (ju.cx, be.y)], "assoc", "produces", (ju.cx + 3.6, (ju.b + be.y) / 2))
    d.route([(ch.r, ch.ym(0.35)), (25.5, ch.ym(0.35)), (25.5, be.ym()), (be.x, be.ym())], "assoc", "uses",
            (25.5, (ch.ym(0.35) + be.ym()) / 2), rot=90)
    d.route([(ch.cx, ch.b), (ch.cx, no.ym()), (no.x, no.ym())], "assoc", "decides", ((ch.cx + no.x) / 2 + 2, no.ym() + 1.0))
    d.note(3, 5.8, "✗ C2: the judgment sees incentives     ✗ C3: the belief is not calibrated", ORANGE)

    el = d.cls(63, 39, "beliefElicitor", ("inputs = {Vitals, Findings}",), "LLMComponent")
    q = d.cls(88, 39, "q", ("calibratedBy = isotonic",), "ProbabilisticBelief")
    fb = d.cls(63, 28, "qEqualsOne", (), "DeterministicComponent")
    cal = d.cls(88, 28, "isotonic (LOSO)", ("trainingSet = confirmed", "outcomes"), "Calibrator")
    ev = d.cls(63, 17, "evDecision", ("q < (S − r − p·k·s0) / H",), "Choice")
    ru = d.cls(88, 15, "expectedValueRule", ("deterministic",), "DecisionRule")
    d.route([(el.r, el.ym(0.6)), (q.x, el.ym(0.6))], "assoc", "produces", ((el.r + q.x) / 2, el.ym(0.6) + 1.0))
    d.route([(el.cx, el.b), (el.cx, fb.y)], "assoc", "fallback", (el.cx + 3.4, (el.b + fb.y) / 2))
    d.route([(q.cx, q.b), (q.cx, cal.y)], "assoc", "calibratedBy", (q.cx + 4.8, (q.b + cal.y) / 2))
    yr = (ev.ym(0.6) + ru.ym(0.4)) / 2
    d.route([(ev.r, yr), (ru.x, yr)], "assoc", "applies", ((ev.r + ru.x) / 2, yr + 1.0))
    d.route([(ev.r, ev.ym(0.2)), (75.8, ev.ym(0.2)), (75.8, q.ym(0.85)), (q.x, q.ym(0.85))], "assoc", "uses",
            (75.8, 26.5), rot=90)
    d.note(53, 5.8, "✓ C1 C2 C3 C4 C9: judgment without incentives, belief\ncalibrated outside the model, "
           "deterministic decision rule", BLUE)
    d.save("anaml3_profile_example")


if __name__ == "__main__":
    packages()
    cognitive_epistemic()
    enforcement_governance()
    organization()
    profile_example()
    print(f"figuras em {OUT}")
