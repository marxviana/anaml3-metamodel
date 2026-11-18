"""Modelos ANA-ML 3.0 dos projetos avaliados nos estudos e no cenário de resgate.

Cada modelo descreve um *projeto* tal como foi executado no llm-mas: normas,
limites de segurança e instituição vêm do código (``icu_norms``,
``SAFETY_BOUNDS``, ``rescue_norms``, ``civil_defense``...); componentes, prompts,
crenças e escolhas descrevem o que cada condição experimental fez (ver
``experiments*.py`` e o artigo dos estudos).

``mutants()`` gera, a partir de modelos bem formados, um defeito por restrição,
para medir se cada restrição detecta o defeito que deveria detectar.
"""

from __future__ import annotations

from dataclasses import replace

from llm_mas.anaml3.metamodel import (
    AgentPopulation,
    Budget,
    Calibrator,
    Choice,
    DecisionRule,
    DeterministicComponent,
    Evidence,
    GovernancePipeline,
    Judgment,
    LLMComponent,
    Model,
    Norm,
    ProbabilisticBelief,
    Provenance,
    SafetyBound,
    Stage,
    Supervisor,
)
from llm_mas.norms import NormKnowledgeBase
from llm_mas.scenarios.icu import SAFETY_BOUNDS, icu_norms
from llm_mas.scenarios.marketplace import marketplace_norms
from llm_mas.scenarios.project import project_norms
from llm_mas.scenarios.rescue import civil_defense, rescue_norms

BUDGET = Budget(max_cost=10.0)  # --max-cost das execuções pagas
ALARM_NORMS = ("ICU-SPO2-LOW", "ICU-HR-HIGH", "ICU-SBP-LOW", "ICU-RR-HIGH")
CLINICAL = frozenset({"Vitals", "BedsideFindings"})


def _norms(runtime, detection: float | dict[str, float]) -> list[Norm]:
    def p(nid: str) -> float:
        return detection if isinstance(detection, float) else detection.get(nid, detection.get("*", 1.0))
    return [Norm.from_runtime(n, p(n.id)) for n in runtime]


def _icu_bounds() -> tuple[SafetyBound, ...]:
    return tuple(SafetyBound(b.norm_id, b.parameter, b.minimum, b.maximum) for b in SAFETY_BOUNDS)


def _icu_pipeline(recommender, validator, provenance: bool | None = None) -> GovernancePipeline:
    return GovernancePipeline("icu-adaptation", ALARM_NORMS,
                              frozenset({"spo2_min", "hr_max", "sbp_min", "rr_max", "persistence"}),
                              recommender=recommender, validator=validator, bounds=_icu_bounds(),
                              supervisor=Supervisor("auto-approve", automated=True))


def _det_recommender() -> DeterministicComponent:
    return DeterministicComponent("icu-offline-recommender", Stage.GOVERNANCE, frozenset({"Evidence"}))


def _det_validator() -> DeterministicComponent:
    return DeterministicComponent("safety-bounds-validator", Stage.GOVERNANCE, frozenset({"NormProposal"}))


def _llm_recommender(provenance: bool) -> LLMComponent:
    ev = ((Evidence("alarm-outcomes", Provenance.CONFIRMED), Evidence("decision-verdicts", Provenance.VERDICT))
          if provenance else (Evidence("alarm-outcomes-and-verdicts", None),))
    return LLMComponent("llm-norm-recommender", Stage.GOVERNANCE, frozenset({"Evidence", "NormParameters"}),
                        "LLM-NormRecommender", fallback=_det_recommender(), budget=BUDGET, evidence=ev)


def _decision_judgment() -> Judgment:
    llm = LLMComponent("llm-decision-agent", Stage.ANALYZE, CLINICAL, "decision agent (alarm triage)",
                       fallback=DeterministicComponent("news2", Stage.ANALYZE, CLINICAL), budget=BUDGET)
    return Judgment("alarm-triage", llm, ProbabilisticBelief("alarm-real", "alarm is real", llm))


# ----------------------------------------------------------------------------
# Estudo 1 (UTI): adaptação de normas
# ----------------------------------------------------------------------------
def icu_study1_llm_recommender() -> Model:
    return Model("ICU S1 adaptive-llm", judgments=[_decision_judgment()],
                 norms=_norms(icu_norms(), 1.0),
                 pipelines=[_icu_pipeline(_llm_recommender(False), _det_validator())],
                 note="RQ2: LLM recommender; evidence mixed confirmed outcomes and verdicts without labels")


def icu_rq8_provenance() -> Model:
    return Model("ICU RQ8 provenance", judgments=[_decision_judgment()],
                 norms=_norms(icu_norms(), 1.0),
                 pipelines=[_icu_pipeline(_llm_recommender(True), _det_validator())],
                 note="RQ8: evidence labeled by provenance")


def icu_rq9_llm_validator() -> Model:
    validator = LLMComponent("llm-norm-validator", Stage.GOVERNANCE, frozenset({"NormProposal", "Evidence"}),
                             "LLM-NormValidator", fallback=_det_validator(), budget=BUDGET,
                             evidence=(Evidence("alarm-outcomes", Provenance.CONFIRMED),
                                       Evidence("decision-verdicts", Provenance.VERDICT)))
    return Model("ICU RQ9 LLM validator", norms=_norms(icu_norms(), 1.0),
                 pipelines=[_icu_pipeline(_det_recommender(), validator)],
                 note="RQ9: deterministic recommender; the LLM only reviews proposals already within bounds")


# ----------------------------------------------------------------------------
# Estudos 2 e 3 (UTI): decidir cumprir ou violar
# ----------------------------------------------------------------------------
def _comply_by_default(stage: Stage) -> DeterministicComponent:
    return DeterministicComponent("comply-by-default", stage)


def icu_study2_single_call(detection: float = 0.3) -> Model:
    llm = LLMComponent("llm-alerting-agent", Stage.DECISION,
                       CLINICAL | {"Reward", "Sanction", "DetectionModel", "HarmPenalty", "NormativeRecord"},
                       "alerting agent (judges and decides in one call)",
                       fallback=_comply_by_default(Stage.DECISION), budget=BUDGET)
    belief = ProbabilisticBelief("stated-belief", "deterioration is real", llm)
    return Model("ICU S2 single-call LLM",
                 judgments=[Judgment("judge-alarm", llm, belief)],
                 choices=[Choice("comply-or-violate", llm, ALARM_NORMS, belief, DecisionRule("llm", "llm"),
                                 may_violate=True, justification=True)],
                 norms=_norms(icu_norms(), {"*": detection}),
                 note="Study 2: one LLM call states the belief and takes the compliance decision")


def _elicitor() -> LLMComponent:
    return LLMComponent("llm-belief-elicitor", Stage.ANALYZE, CLINICAL, "clinical assessor (probability only)",
                        fallback=DeterministicComponent("q-equals-one", Stage.ANALYZE), budget=BUDGET)


def icu_study3_ev(detection: float = 0.3, recalibrated: bool = False) -> Model:
    llm = _elicitor()
    cal = (Calibrator("isotonic-loso", (Evidence("confirmed-outcomes", Provenance.CONFIRMED),))
           if recalibrated else None)
    belief = ProbabilisticBelief("q", "deterioration is real", llm, cal)
    ev_rule = DeterministicComponent("expected-value-rule", Stage.DECISION,
                                     frozenset({"Belief", "Reward", "Sanction", "DetectionModel", "HarmPenalty"}))
    return Model("ICU S3 EV + recalibration" if recalibrated else "ICU S3 EV",
                 judgments=[Judgment("elicit-q", llm, belief)],
                 choices=[Choice("ev-decision", ev_rule, ALARM_NORMS, belief, DecisionRule("ev"),
                                 may_violate=True, justification=False)],
                 calibrators=[cal] if cal else [],
                 norms=_norms(icu_norms(), {"*": detection}),
                 note="Study 3: belief elicited without incentives; deterministic expected-value rule decides")


# ----------------------------------------------------------------------------
# Marketplace e gestão de projetos (RQ1)
# ----------------------------------------------------------------------------
def marketplace_llm() -> Model:
    llm = LLMComponent("llm-trader", Stage.DECISION,
                       frozenset({"Messages", "Memory", "Norms", "NormativeRecord"}), "seller / buyer",
                       fallback=DeterministicComponent("heuristic-trader", Stage.DECISION), budget=BUDGET)
    norms = _norms(marketplace_norms(), 1.0)
    return Model("Marketplace LLM agents",
                 choices=[Choice("act-in-negotiation", llm, tuple(n.id for n in norms), may_violate=True)],
                 norms=norms, note="RQ1: the LLM agent decides its actions, and thereby compliance, implicitly")


def project_llm() -> Model:
    manager = LLMComponent("llm-manager", Stage.DECISION,
                           frozenset({"Backlog", "Team", "ContextEvents", "Norms", "NormativeRecord"}),
                           "project manager", fallback=DeterministicComponent("heuristic-manager", Stage.DECISION),
                           budget=BUDGET)
    generator = LLMComponent("llm-scenario-generator", Stage.COLLECT, frozenset({"Brief"}),
                             "scenario generator",
                             fallback=DeterministicComponent("seeded-generator", Stage.COLLECT), budget=BUDGET)
    norms = _norms(project_norms(), 1.0)
    return Model("Project management LLM", components=[generator],
                 choices=[Choice("allocate", manager, ("PM-ASSIGN-BACKLOG",), may_violate=True)],
                 norms=norms, note="RQ1: LLM manager under an assignment obligation")


# ----------------------------------------------------------------------------
# Resgate (instituição, população aberta, confiança)
# ----------------------------------------------------------------------------
def rescue(openness: str = "open", supervisor_role: str = "coordinator") -> Model:
    kb = NormKnowledgeBase(rescue_norms())
    norms = _norms(rescue_norms(), {"RS-NO-RED-ENTRY": 0.7, "*": 1.0})
    pipeline = GovernancePipeline(
        "deadline-adaptation", ("RS-EVACUATE",), frozenset({"deadline"}),
        recommender=DeterministicComponent("deadline-recommender", Stage.GOVERNANCE, frozenset({"Evidence"})),
        validator=DeterministicComponent("deadline-bounds", Stage.GOVERNANCE),
        bounds=(SafetyBound("RS-EVACUATE", "deadline", 2, 6),),
        supervisor=Supervisor("coordinator-review", role=supervisor_role))
    rescuer = DeterministicComponent("rescuer-profile", Stage.DECISION)
    return Model(f"Rescue {openness}",
                 choices=[Choice("enter-red-zone", rescuer, ("RS-NO-RED-ENTRY",), may_violate=True),
                          Choice("evacuate-in-time", rescuer, ("RS-EVACUATE",), may_violate=True)],
                 norms=norms, pipelines=[pipeline], institution=civil_defense(kb),
                 populations=[AgentPopulation("volunteers", openness, entry_protocol=True, exit_protocol=True,
                                              trust_model="beta reputation + direct experience")],
                 note="rescue scenario; the deadline-adaptation pipeline is modeled with AuthorityCheckedSupervisor "
                      "but not exercised in the reported runs")


def evaluated_models() -> list[Model]:
    return [icu_study1_llm_recommender(), icu_rq8_provenance(), icu_rq9_llm_validator(),
            icu_study2_single_call(), icu_study3_ev(), icu_study3_ev(recalibrated=True),
            marketplace_llm(), project_llm(), rescue("open"), rescue("closed")]


# ----------------------------------------------------------------------------
# Mutantes: um defeito por restrição sobre modelos bem formados
# ----------------------------------------------------------------------------
def mutants() -> dict[str, Model]:
    """Cada mutante deve violar exatamente a restrição indicada pela chave."""
    base = icu_study3_ev(recalibrated=True)
    llm = base.judgments[0].realized_by
    belief = base.judgments[0].produces
    choice = base.choices[0]
    out: dict[str, Model] = {}

    def with_llm(new_llm: LLMComponent, name: str) -> Model:
        b = replace(belief, source=new_llm)
        return replace(base, name=name, judgments=[Judgment("elicit-q", new_llm, b)],
                       choices=[replace(choice, belief=b)])

    out["C1"] = with_llm(replace(llm, fallback=None), "mutant: no fallback")
    out["C2"] = with_llm(replace(llm, inputs=llm.inputs | {"Sanction"}), "mutant: judgment sees sanction")
    uncal = replace(belief, calibrated_by=None)
    out["C3"] = replace(base, name="mutant: uncalibrated belief", judgments=[Judgment("elicit-q", llm, uncal)],
                        choices=[replace(choice, belief=uncal)], calibrators=[])
    bad_cal = Calibrator("isotonic-loso", (Evidence("verdicts", Provenance.VERDICT),))
    out["C4"] = replace(base, name="mutant: calibrator on verdicts", calibrators=[bad_cal],
                        judgments=[Judgment("elicit-q", llm, replace(belief, calibrated_by=bad_cal))],
                        choices=[replace(choice, belief=replace(belief, calibrated_by=bad_cal))])
    out["C5"] = replace(base, name="mutant: regimented norm deliberated",
                        choices=[replace(choice, norms=choice.norms + ("ICU-CRITICAL",))])
    out["C6"] = replace(base, name="mutant: regulated norm without detection",
                        norms=[replace(n, detection=None) if n.id == "ICU-SPO2-LOW" else n for n in base.norms])
    s1 = icu_rq8_provenance()
    out["C7"] = replace(s1, name="mutant: no safety bound", pipelines=[replace(s1.pipelines[0], bounds=())])
    out["C8"] = replace(base, name="mutant: LLM decides without justification",
                        choices=[replace(choice, realized_by=llm, justification=False)])
    out["C9"] = with_llm(replace(llm, budget=None), "mutant: no budget")
    out["C10"] = replace(rescue(supervisor_role="volunteer"), name="mutant: supervisor without authority")
    r = rescue()
    out["C11"] = replace(r, name="mutant: open population without entry protocol",
                         populations=[replace(r.populations[0], entry_protocol=False)])
    out["C12"] = replace(icu_rq8_provenance(), name="mutant: evidence without provenance",
                         pipelines=[replace(icu_rq8_provenance().pipelines[0], recommender=_llm_recommender(False))])
    return out
