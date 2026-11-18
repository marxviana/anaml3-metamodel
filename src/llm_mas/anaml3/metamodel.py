"""Metamodelo ANA-ML 3.0 executável: metaclasses dos seis pacotes e as
restrições de boa formação (C1–C12) do artigo, escritas em OCL no texto e
verificadas aqui sobre modelos de projeto.

Um *modelo* descreve um projeto de sistema (quais componentes, normas, crenças,
escolhas, instituições...), não uma execução. ``check(model)`` devolve as
violações de cada restrição; uma restrição sem elementos a que se aplicar é
reportada como "não se aplica".

As metaclasses do núcleo ANA (Agent, Goal, Action, Plan...) não são repetidas:
os pacotes novos se ligam a elas pelos nomes dos estágios do processo normativo.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from llm_mas.norms.norm import Norm as RuntimeNorm
from llm_mas.org.institution import Institution as RuntimeInstitution


class Stage(str, Enum):
    COLLECT = "Collect"
    ANALYZE = "Analyze"
    DECISION = "Decision"
    EFFECTOR = "Effector"
    GOVERNANCE = "Governance"


# Conceitos que podem aparecer no prompt de um componente LLM (PromptSpecification.inputs)
INCENTIVES = frozenset({"Reward", "Sanction", "DetectionModel", "HarmPenalty"})


# ----------------------------------------------------------------------------
# Pacote Cognitive (R1, R2, R9)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Budget:
    max_cost: float | None = None
    max_calls: int | None = None
    on_exhausted: str = "fallback"  # fallback | abstain


@dataclass(frozen=True)
class DeterministicComponent:
    id: str
    stage: Stage
    inputs: frozenset[str] = frozenset()


@dataclass(frozen=True)
class LLMComponent:
    id: str
    stage: Stage
    inputs: frozenset[str] = frozenset()  # PromptSpecification: conceitos visíveis no prompt
    role_statement: str = ""
    fallback: DeterministicComponent | None = None
    budget: Budget | None = None
    evidence: tuple[Evidence, ...] = ()  # evidência passada no prompt


CognitiveComponent = DeterministicComponent | LLMComponent


# ----------------------------------------------------------------------------
# Pacote Epistemic (R3, R4, R5)
# ----------------------------------------------------------------------------
class Provenance(str, Enum):
    CONFIRMED = "confirmedOutcome"
    VERDICT = "agentVerdict"
    OBSERVATION = "observation"


@dataclass(frozen=True)
class Evidence:
    id: str
    provenance: Provenance | None  # None = não declarada


@dataclass(frozen=True)
class Calibrator:
    id: str
    training_set: tuple[Evidence, ...]


@dataclass(frozen=True)
class ProbabilisticBelief:
    id: str
    proposition: str
    source: CognitiveComponent
    calibrated_by: Calibrator | None = None


@dataclass(frozen=True)
class Judgment:
    id: str
    realized_by: CognitiveComponent
    produces: ProbabilisticBelief


@dataclass(frozen=True)
class DecisionRule:
    id: str
    kind: str = "expectedValue"  # expectedValue | strategy | llm


@dataclass(frozen=True)
class Choice:
    """Decisão de cumprir ou violar normas (estágio Decision)."""

    id: str
    realized_by: CognitiveComponent
    norms: tuple[str, ...]
    belief: ProbabilisticBelief | None = None
    rule: DecisionRule | None = None
    may_violate: bool = True
    justification: bool = False  # a escolha registra uma justificativa


# ----------------------------------------------------------------------------
# Pacote Enforcement (R6)
# ----------------------------------------------------------------------------
class Enforcement(str, Enum):
    REGIMENTED = "regimented"
    REGULATED = "regulated"


@dataclass(frozen=True)
class Norm:
    id: str
    enforcement: Enforcement
    detection: float | None = None  # DetectionModel
    sanction: float | None = None
    reward: float | None = None
    adaptable: bool = False

    @staticmethod
    def from_runtime(norm: RuntimeNorm, detection: float | None) -> Norm:
        """Converte uma norma do llm-mas (rastreabilidade modelo ↔ código)."""
        enforcement = Enforcement.REGIMENTED if norm.regimented else Enforcement.REGULATED
        return Norm(norm.id, enforcement, None if norm.regimented else detection,
                    norm.sanction or None, norm.reward or None, norm.adaptable)


# ----------------------------------------------------------------------------
# Pacote Norm Governance (R7, R8)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class SafetyBound:
    norm: str
    parameter: str
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class Supervisor:
    id: str
    role: str | None = None  # papel na instituição (C10)
    automated: bool = False  # aprovação automática (simulação em lote)


@dataclass(frozen=True)
class GovernancePipeline:
    """Recommender → Validator (SafetyBounds) → Supervisor → NormKnowledgeBase."""

    id: str
    norms: tuple[str, ...]  # normas que o pipeline pode alterar
    parameters: frozenset[str]
    recommender: CognitiveComponent | None = None
    validator: CognitiveComponent | None = None
    bounds: tuple[SafetyBound, ...] = ()
    supervisor: Supervisor | None = None
    auditor: CognitiveComponent | None = None


# ----------------------------------------------------------------------------
# Pacote Open Population (R11, R12)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class AgentPopulation:
    id: str
    openness: str  # closed | open
    entry_protocol: bool = False
    exit_protocol: bool = False
    trust_model: str | None = None  # ex.: "beta reputation + direct experience"


# ----------------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------------
@dataclass
class Model:
    name: str
    components: list[CognitiveComponent] = field(default_factory=list)
    judgments: list[Judgment] = field(default_factory=list)
    choices: list[Choice] = field(default_factory=list)
    calibrators: list[Calibrator] = field(default_factory=list)
    norms: list[Norm] = field(default_factory=list)
    pipelines: list[GovernancePipeline] = field(default_factory=list)
    institution: RuntimeInstitution | None = None  # pacote Institutional: as classes do llm-mas
    populations: list[AgentPopulation] = field(default_factory=list)
    note: str = ""

    def llm_components(self) -> list[LLMComponent]:
        found: dict[str, LLMComponent] = {}
        candidates: list[object] = [*self.components]
        candidates += [j.realized_by for j in self.judgments] + [c.realized_by for c in self.choices]
        for p in self.pipelines:
            candidates += [p.recommender, p.validator, p.auditor]
        for c in candidates:
            if isinstance(c, LLMComponent):
                found[c.id] = c
        return list(found.values())


# ----------------------------------------------------------------------------
# Restrições de boa formação
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Violation:
    constraint: str
    element: str
    message: str


@dataclass(frozen=True)
class Constraint:
    id: str
    requirement: str
    context: str
    text: str
    applies: Callable[[Model], list]
    holds: Callable[[Model, object], str | None]  # mensagem de violação ou None


def _c1(m: Model, c: LLMComponent) -> str | None:
    if c.fallback is None:
        return "componente LLM sem contraparte determinística"
    if c.fallback.stage != c.stage:
        return f"contraparte em outro estágio ({c.fallback.stage.value} ≠ {c.stage.value})"
    return None


def _c2(m: Model, j: Judgment) -> str | None:
    if isinstance(j.realized_by, LLMComponent):
        seen = sorted(j.realized_by.inputs & INCENTIVES)
        if seen:
            return f"o julgamento vê incentivos no prompt: {', '.join(seen)}"
    return None


def _c3(m: Model, ch: Choice) -> str | None:
    b = ch.belief
    if b is not None and isinstance(b.source, LLMComponent) and b.calibrated_by is None:
        return f"a escolha usa a crença {b.id} do LLM sem calibração"
    return None


def _c4(m: Model, cal: Calibrator) -> str | None:
    bad = [e.id for e in cal.training_set if e.provenance is not Provenance.CONFIRMED]
    return f"treinado com evidência não confirmada: {bad}" if bad else None


def _c5(m: Model, n: Norm) -> str | None:
    deciders = [ch.id for ch in m.choices if n.id in ch.norms and ch.may_violate]
    if n.enforcement is Enforcement.REGIMENTED and deciders:
        return f"norma regimentada sujeita a deliberação em {deciders}"
    return None


def _c6(m: Model, n: Norm) -> str | None:
    if n.enforcement is Enforcement.REGULATED and (n.detection is None or n.sanction is None):
        return "norma regulada sem modelo de detecção ou sem sanção"
    return None


def _c7(m: Model, n: Norm) -> str | None:
    if not n.adaptable:
        return None
    pipes = [p for p in m.pipelines if n.id in p.norms]
    if not pipes:
        return None  # adaptável em princípio, mas nenhum pipeline a altera neste projeto
    for p in pipes:
        if not any(b.norm == n.id for b in p.bounds):
            return f"pipeline {p.id} altera a norma sem limite de segurança"
        if p.supervisor is None:
            return f"pipeline {p.id} sem supervisor"
    return None


def _c8(m: Model, ch: Choice) -> str | None:
    if ch.may_violate and isinstance(ch.realized_by, LLMComponent) and not ch.justification:
        return "o LLM pode violar normas sem registrar justificativa"
    return None


def _c9(m: Model, c: LLMComponent) -> str | None:
    return None if c.budget is not None else "componente LLM sem orçamento"


def _c10(m: Model, p: GovernancePipeline) -> str | None:
    if m.institution is None or p.supervisor is None:
        return None
    if p.supervisor.role is None:
        return "supervisor sem papel na instituição"
    for norm in p.norms:
        if not m.institution.authorized(p.supervisor.role, norm, p.parameters):
            return f"papel {p.supervisor.role} sem autoridade sobre {norm} {sorted(p.parameters)}"
    return None


def _c11(m: Model, pop: AgentPopulation) -> str | None:
    if pop.openness == "open" and not pop.entry_protocol:
        return "população aberta sem protocolo de entrada"
    return None


def _c12(m: Model, c: LLMComponent) -> str | None:
    bad = [e.id for e in c.evidence if e.provenance is None]
    return f"evidência sem procedência no prompt: {bad}" if bad else None


CONSTRAINTS: tuple[Constraint, ...] = (
    Constraint("C1", "R1", "LLMComponent", "self.fallback->size() = 1 and self.fallback.stage = self.stage",
               lambda m: m.llm_components(), _c1),
    Constraint("C2", "R3", "Judgment", "realizedBy LLM implies prompt.inputs exclude Reward, Sanction, DetectionModel, HarmPenalty",
               lambda m: m.judgments, _c2),
    Constraint("C3", "R4", "Choice", "belief.source LLM implies belief.calibratedBy->notEmpty()",
               lambda m: [c for c in m.choices if c.belief is not None], _c3),
    Constraint("C4", "R4,R5", "Calibrator", "trainingSet->forAll(e | e.provenance = confirmedOutcome)",
               lambda m: m.calibrators, _c4),
    Constraint("C5", "R6", "Norm", "enforcement = regimented implies deliberatedBy->isEmpty()",
               lambda m: m.norms, _c5),
    Constraint("C6", "R6", "Norm", "enforcement = regulated implies detection->notEmpty() and sanction->notEmpty()",
               lambda m: m.norms, _c6),
    Constraint("C7", "R7", "Norm", "changes pass a SafetyBound and are approved by a Supervisor",
               lambda m: [n for n in m.norms if n.adaptable and any(n.id in p.norms for p in m.pipelines)], _c7),
    Constraint("C8", "R8", "Choice", "violate and realizedBy LLM implies justification->notEmpty()",
               lambda m: m.choices, _c8),
    Constraint("C9", "R9", "LLMComponent", "self.budget->notEmpty()",
               lambda m: m.llm_components(), _c9),
    Constraint("C10", "R10", "GovernancePipeline", "supervisor.role.authority covers the norms and parameters changed",
               lambda m: m.pipelines if m.institution is not None else [], _c10),
    Constraint("C11", "R11", "AgentPopulation", "openness = open implies entry->notEmpty()",
               lambda m: m.populations, _c11),
    Constraint("C12", "R5", "LLMComponent", "evidence->forAll(e | e.provenance->notEmpty())",
               lambda m: [c for c in m.llm_components() if c.evidence], _c12),
)


def check(model: Model) -> dict[str, list[Violation] | None]:
    """Para cada restrição: lista de violações (vazia = satisfeita) ou None (não se aplica)."""
    out: dict[str, list[Violation] | None] = {}
    for c in CONSTRAINTS:
        elements = c.applies(model)
        if not elements:
            out[c.id] = None
            continue
        out[c.id] = [Violation(c.id, getattr(e, "id", str(e)), msg)
                     for e in elements if (msg := c.holds(model, e)) is not None]
    return out
