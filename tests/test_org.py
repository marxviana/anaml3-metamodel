"""Camada organizacional do ANA-ML 3.0: instituição, população aberta, confiança
e o cenário de resgate em áreas de risco."""

import pytest

from llm_mas.core import Simulation
from llm_mas.core.agent import Agent, Perception
from llm_mas.core.environment import Environment
from llm_mas.core.messages import Action
from llm_mas.norms import (
    AutoApprove,
    Condition,
    Deontic,
    Norm,
    NormEvent,
    NormKnowledgeBase,
    NormProposal,
    ValidationResult,
)
from llm_mas.org import (
    AgentPopulation,
    Authority,
    AuthorityCheckedSupervisor,
    Institution,
    Mission,
    Openness,
    Reputation,
    RoleSpec,
    Scene,
    TrustModel,
)
from llm_mas.scenarios.rescue import CONDITIONS, RescueEnvironment, Resident, build_rescue, run_rescue


class Idle(Agent):
    def analyze_and_plan(self, perception: Perception) -> list[Action]:
        return []


class Doer(Agent):
    """Retira o sujeito que lhe for designado no fato ``task``."""

    def analyze_and_plan(self, perception: Perception) -> list[Action]:
        env = self.env
        if env.state.get("task", {}).get("assignee") == self.id:
            return [Action(self.id, "do", {"subject": "task", "executed": True})]
        return []


def designated_norm() -> Norm:
    return Norm("N-DO", "Quem foi designado faz a tarefa.", Deontic.OBLIGATION, "@assignee",
                target=Condition.all(("type", "==", "do")), activation=Condition.all(("status", "==", "open")),
                deadline=2, sanction=3, reward=1)


class TaskEnv(Environment):
    def facts(self):
        task = self.state.get("task")
        return [task] if task else []


def institution(kb=None) -> Institution:
    kb = kb or NormKnowledgeBase([designated_norm()])
    return Institution("I", [
        RoleSpec("boss", (Mission("M1", "Garantir que as tarefas sejam feitas."),),
                 Authority(frozenset({"N-DO"}), frozenset({"deadline"})), max_members=1),
        RoleSpec("worker", (Mission("M2", "Fazer as tarefas designadas."),), max_members=2),
    ], kb, [Scene("work", "trabalho", frozenset({"N-DO"}))])


# --- instituição -----------------------------------------------------------------
def test_authority_covers_base_norm_and_listed_parameters_only():
    a = Authority(frozenset({"N-DO"}), frozenset({"deadline"}))
    assert a.covers("N-DO", {"deadline"}) and a.covers("N-DO@P1", {"deadline"})
    assert not a.covers("N-DO", {"deadline", "sanction"}) and not a.covers("N-OTHER")
    assert Authority(frozenset({"N-DO"})).covers("N-DO", {"anything"})


def test_scene_must_reference_existing_norms():
    with pytest.raises(ValueError):
        Institution("I", [], NormKnowledgeBase(), [Scene("s", "x", frozenset({"N-MISSING"}))])


def test_authority_checked_supervisor_enforces_c10():
    inst = institution()
    ok = ValidationResult(True)
    allowed = NormProposal("N-DO", {"deadline": 3})
    forbidden = NormProposal("N-DO", {"sanction": 0})
    boss = AuthorityCheckedSupervisor(inst, "boss", AutoApprove())
    worker = AuthorityCheckedSupervisor(inst, "worker", AutoApprove())
    assert boss.review(allowed, ok).approved
    assert not boss.review(forbidden, ok).approved
    assert not worker.review(allowed, ok).approved
    with pytest.raises(KeyError):
        AuthorityCheckedSupervisor(inst, "nobody", AutoApprove())


# --- obrigações designadas -----------------------------------------------------------
def test_designated_obligation_binds_only_the_designee():
    env = TaskEnv(seed=0)
    env.use_norms(NormKnowledgeBase([designated_norm()]))
    for name in ("A", "B"):
        env.register(Idle(name, "worker"))
    env.state["task"] = {"id": "task", "status": "open", "assignee": "A"}
    result = Simulation(env, 4).run()
    violators = {e.agent for e in result.violations}
    assert violators == {"A"}  # B não responde pela obrigação de A


def test_designated_obligation_fulfilled_by_designee_not_by_others():
    env = TaskEnv(seed=0)
    env.use_norms(NormKnowledgeBase([designated_norm()]))
    env.register(Doer("A", "worker"))
    env.register(Doer("B", "worker"))
    env.state["task"] = {"id": "task", "status": "open", "assignee": "B"}
    result = Simulation(env, 3).run()
    assert [(e.kind, e.agent) for e in result.norm_events] == [("fulfillment", "B")]


def test_no_obligation_without_designee():
    env = TaskEnv(seed=0)
    env.use_norms(NormKnowledgeBase([designated_norm()]))
    env.register(Idle("A", "worker"))
    env.state["task"] = {"id": "task", "status": "open", "assignee": None}
    assert Simulation(env, 4).run().norm_events == []


# --- população aberta ---------------------------------------------------------------
def test_entry_protocol_gives_role_missions_and_norm_awareness():
    env = TaskEnv(seed=0)
    inst = institution()
    env.use_norms(inst.norms)
    pop = AgentPopulation(inst, env, Openness.OPEN)
    a = Idle("A", "worker")
    record = pop.admit(a, 5)
    assert record.admitted and "A" in env.agents
    assert "Fazer as tarefas designadas." in a.knowledge.goals
    assert any("[N-DO]" in m.content for m in a.knowledge.recent(kind="norma"))


def test_entry_refused_when_role_is_full_or_norms_rejected():
    env = TaskEnv(seed=0)
    inst = institution()
    env.use_norms(inst.norms)
    pop = AgentPopulation(inst, env, Openness.OPEN)
    assert pop.admit(Idle("A", "worker"), 1).admitted and pop.admit(Idle("B", "worker"), 1).admitted
    full = pop.admit(Idle("C", "worker"), 1)
    assert not full.admitted and full.reason == "papel sem vagas" and "C" not in env.agents

    class Refuser(Idle):
        def accepts_norms(self, norms):
            return False

    refused = pop.admit(Refuser("D", "boss"), 1)
    assert not refused.admitted and refused.reason == "recusou as normas"


def test_closed_population_rejects_entries_and_exits():
    env = TaskEnv(seed=0)
    inst = institution()
    env.use_norms(inst.norms)
    pop = AgentPopulation(inst, env, Openness.CLOSED)
    pop.found(Idle("A", "worker"))
    with pytest.raises(RuntimeError):
        pop.admit(Idle("B", "worker"), 1)
    with pytest.raises(RuntimeError):
        pop.depart("A", 1)


def test_exit_protocol_turns_open_designated_obligations_into_abandonment():
    env = TaskEnv(seed=0)
    inst = institution()
    env.use_norms(inst.norms)
    pop = AgentPopulation(inst, env, Openness.OPEN)
    a, b = Idle("A", "worker"), Idle("B", "worker")
    pop.admit(a, 0)
    pop.admit(b, 0)
    env.state["task"] = {"id": "task", "status": "open", "assignee": "A"}
    env.monitor.open(1, env.facts())
    record = pop.depart("A", 2, "saída voluntária")
    assert record.abandoned == 1 and "A" not in env.agents
    assert [(e.kind, e.agent) for e in env.monitor.events] == [("violation", "A")]
    assert "abandonada" in env.monitor.events[0].detail and a.score == -3
    assert env.monitor.open_obligations == []


def test_unregister_drops_pending_messages():
    env = Environment(seed=0)
    env.register(Idle("A", "x"))
    env.register(Idle("B", "x"))
    env.apply(Action.send("A", "B", "oi"))
    env.unregister("B")
    env.deliver()
    assert env.collect("B") == []


# --- confiança e reputação -------------------------------------------------------------
def ev(kind, agent, detected=True):
    return NormEvent(kind, "N", agent, 1, 0.0, detected=detected)


def test_reputation_is_beta_over_detected_events_only():
    rep = Reputation()
    assert rep.score("new") == 0.5
    for e in (ev("fulfillment", "A"), ev("fulfillment", "A"), ev("violation", "A"), ev("violation", "A", False)):
        rep.observe(e)
    assert rep.score("A") == pytest.approx(3 / 5) and rep.evidence("A") == 3


def test_reputation_forgetting_weights_recent_events():
    rep = Reputation(forgetting=0.5)
    for kind in ("violation", "violation", "fulfillment", "fulfillment"):
        rep.observe(ev(kind, "A"))
    assert rep.score("A") > 0.5


def test_trust_moves_from_reputation_to_direct_experience():
    rep = Reputation()
    for _ in range(4):
        rep.observe(ev("violation", "A"))
    trust = TrustModel(rep, saturation=2.0)
    assert trust.trust("A") == pytest.approx(rep.score("A"))
    for _ in range(20):
        trust.direct.record("A", True)
    assert trust.trust("A") > 0.8


# --- cenário de resgate ------------------------------------------------------------------
def test_red_zone_assignment_to_volunteer_is_regimented():
    env = build_rescue(seed=0)
    volunteer = next(a for a in env.agents.values() if a.role == "volunteer")
    env.zones["Z0"] = "red"
    env.residents = {"RX": Resident("RX", "Z0", 0)}
    action = Action("coord", "assign", {"subject": "RX", "rescuer": volunteer.id}, iteration=1)
    env.iteration = 1
    env.apply_round([action])
    assert action.data["executed"] is False and env.residents["RX"].status == "waiting"
    env.monitor.check(1, [action], env.agents)
    assert not [e for e in env.monitor.events if e.norm_id == "RS-RED-FIREFIGHTER"]


def test_rescue_is_deterministic_and_conserves_residents():
    a = run_rescue(3, 60, assignment="trust").metrics
    b = run_rescue(3, 60, assignment="trust").metrics
    assert a == b
    assert a["evacuated"] + a["harmed"] + a["pending"] == a["residents"]


def test_rescue_conditions_share_exogenous_events():
    """Pareamento: a política do coordenador não muda zonas, moradores, chegadas nem perfis."""
    envs = {name: build_rescue(5, **cfg) for name, cfg in CONDITIONS.items() if cfg["openness"] == "open"}
    for env in envs.values():
        Simulation(env, 60, parallel=False).run()
    residents = {n: [(r.id, r.zone, r.appeared) for r in e.residents.values()] for n, e in envs.items()}
    assert len({tuple(v) for v in residents.values()}) == 1
    arrivals = {n: [(x.agent, x.iteration) for x in e.population.entries] for n, e in envs.items()}
    assert arrivals["open-blind"] == arrivals["open-trust"]


def test_closed_rescue_has_no_entries_or_exits():
    m = run_rescue(0, 60, openness="closed").metrics
    assert m["entries"] == 0 and m["exits"] == {} and m["evacuation_abandoned"] == 0


def test_trust_assignment_avoids_unreliable_volunteers():
    seeds = range(5)
    blind = [run_rescue(s, 80, assignment="blind").metrics for s in seeds]
    trust = [run_rescue(s, 80, assignment="trust").metrics for s in seeds]
    share = lambda ms: sum(m["share_assigned_to_unreliable_or_reckless"] for m in ms)
    expired = lambda ms: sum(m["evacuation_expired"] for m in ms)
    assert share(trust) < share(blind)
    assert expired(trust) < expired(blind)


def test_expulsion_removes_only_low_reputation_volunteers():
    env = build_rescue(0, assignment="trust", expel_below=0.35)
    Simulation(env, 80, parallel=False).run()
    expelled = [x.agent for x in env.population.exits if x.reason.startswith("expulso")]
    assert expelled and all(env.profiles[a] != "reliable" for a in expelled)
    assert all(env.reputation.score(a) < 0.35 for a in expelled)


# --- correções da revisão independente -----------------------------------------------
def lapsing_norm() -> Norm:
    n = designated_norm()
    return Norm(n.id, n.description, n.deontic, n.addressee, n.target, n.activation,
                deadline=3, sanction=3, reward=1, lapses=True)


def test_designated_prohibition_is_rejected():
    with pytest.raises(ValueError):
        Norm("P", "x", Deontic.PROHIBITION, "@assignee", target=Condition.all(("type", "==", "x")))


def test_changing_designee_while_active_opens_obligation_for_new_one():
    env = TaskEnv(seed=0)
    env.use_norms(NormKnowledgeBase([lapsing_norm()]))
    for name in ("A", "B"):
        env.register(Idle(name, "worker"))
    m = env.monitor
    env.state["task"] = {"id": "task", "status": "open", "assignee": "A"}
    m.check(1, [], env.agents, env.facts()); m.open(1, env.facts())
    env.state["task"] = {"id": "task", "status": "open", "assignee": "B"}  # redesignação sem desativar
    m.check(2, [], env.agents, env.facts()); m.open(2, env.facts())
    assert [o.addressee for o in m.open_obligations] == ["B"]
    assert [o.addressee for o in m.lapsed_obligations] == ["A"] and m.events == []
    env.state["task"] = {"id": "task", "status": "open", "assignee": "A"}  # volta para A: nova obrigação
    m.check(3, [], env.agents, env.facts()); m.open(3, env.facts())
    assert [o.addressee for o in m.open_obligations] == ["A"]


def test_reassignment_right_after_expiry_opens_new_obligation_without_lapses():
    """Erro 1 da revisão: a trava não incluía o designado."""
    env = TaskEnv(seed=0)
    env.use_norms(NormKnowledgeBase([designated_norm()]))  # sem lapses, deadline 2
    for name in ("A", "B"):
        env.register(Idle(name, "worker"))
    m = env.monitor
    env.state["task"] = {"id": "task", "status": "open", "assignee": "A"}
    for t in (1, 2, 3):
        m.check(t, [], env.agents, env.facts()); m.open(t, env.facts())
    assert [(e.kind, e.agent) for e in m.events] == [("violation", "A")]
    env.state["task"]["assignee"] = "B"
    m.check(4, [], env.agents, env.facts()); m.open(4, env.facts())
    assert [o.addressee for o in m.open_obligations] == ["B"]


def test_obligation_lapses_without_violation_when_subject_is_resolved():
    """Erro 2 da revisão: dano com morador atribuído virava 'prazo expirado'."""
    env = TaskEnv(seed=0)
    env.use_norms(NormKnowledgeBase([lapsing_norm()]))
    env.register(Idle("A", "worker"))
    env.state["task"] = {"id": "task", "status": "open", "assignee": "A"}
    env.monitor.open(1, env.facts())
    env.state.pop("task")
    for t in range(2, 6):
        env.monitor.check(t, [], env.agents, env.facts())
    assert env.monitor.events == [] and len(env.monitor.lapsed_obligations) == 1


def test_fulfillment_takes_precedence_over_lapse_in_the_same_round():
    env = TaskEnv(seed=0)
    env.use_norms(NormKnowledgeBase([lapsing_norm()]))
    env.register(Idle("A", "worker"))
    env.state["task"] = {"id": "task", "status": "open", "assignee": "A"}
    env.monitor.open(1, env.facts())
    env.state.pop("task")  # a ação da rodada resolveu o sujeito
    env.monitor.check(2, [Action("A", "do", {"subject": "task"}, 2)], env.agents, env.facts())
    assert [(e.kind, e.agent) for e in env.monitor.events] == [("fulfillment", "A")]


def test_absent_designee_still_answers_for_expired_obligation():
    env = TaskEnv(seed=0)
    env.use_norms(NormKnowledgeBase([designated_norm()]))
    env.register(Idle("A", "worker"))
    env.state["task"] = {"id": "task", "status": "open", "assignee": "GONE"}
    env.monitor.open(1, env.facts())
    env.monitor.check(3, [], env.agents, env.facts())
    assert [(e.kind, e.agent) for e in env.monitor.events] == [("violation", "GONE")]


@pytest.mark.parametrize("name", list(CONDITIONS))
def test_every_executed_assignment_opens_one_evacuation_obligation(name):
    for seed in range(3):
        env = build_rescue(seed, **CONDITIONS[name])
        Simulation(env, 80, parallel=False).run()
        m = env.monitor
        obs = [o for o in m.open_obligations + m.closed_obligations + m.lapsed_obligations
               if o.norm.id == "RS-EVACUATE"]
        assert len(obs) == sum(env.executed_assignments.values())
        # nenhuma violação por prazo sobre morador que sofreu dano enquanto atribuído
        harmed = {r.id for r in env.residents.values() if r.status == "harmed"}
        expired = [e for e in m.events if e.norm_id == "RS-EVACUATE" and "prazo expirado" in e.detail]
        assert all(e.subject not in harmed or env.residents[e.subject].resolved_at > e.iteration for e in expired)


def test_rescue_pairing_covers_zones_profiles_and_closed_condition():
    envs = {name: build_rescue(7, **cfg) for name, cfg in CONDITIONS.items()}
    for env in envs.values():
        Simulation(env, 60, parallel=False).run()
    zones = {tuple(sorted(e.zones.items())) for e in envs.values()}
    residents = {tuple((r.id, r.zone, r.appeared) for r in e.residents.values()) for e in envs.values()}
    assert len(zones) == 1 and len(residents) == 1
    opened = [n for n in envs if CONDITIONS[n]["openness"] == "open"]
    profiles = {n: {a: p for a, p in envs[n].profiles.items()} for n in opened}
    assert len({tuple(sorted(p.items())) for p in profiles.values()}) == 1


def test_trust_auc_uses_only_observed_admitted_volunteers():
    m = run_rescue(0, 80, assignment="trust").metrics
    assert m["trust_observed_volunteers"] <= m["admitted_volunteers"]


def test_redesignating_same_agent_with_new_designation_opens_new_obligation():
    env = TaskEnv(seed=0)
    env.use_norms(NormKnowledgeBase([designated_norm()]))
    env.register(Idle("A", "worker"))
    m = env.monitor
    env.state["task"] = {"id": "task", "status": "open", "assignee": "A", "designation": 1}
    for t in (1, 2, 3):
        m.check(t, [], env.agents, env.facts()); m.open(t, env.facts())
    assert m.open_obligations == []  # venceu em t=3 e não reabre para a mesma designação
    env.state["task"]["designation"] = 4
    m.check(4, [], env.agents, env.facts()); m.open(4, env.facts())
    assert [o.addressee for o in m.open_obligations] == ["A"]
