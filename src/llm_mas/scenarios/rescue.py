"""Resgate em áreas de risco geológico — o caso canônico do ANA, com a camada
organizacional do ANA-ML 3.0 (instituição, população aberta, confiança).

* Instituição ``DefesaCivil`` com três papéis: ``coordinator`` (missão: todos os
  moradores retirados; autoridade sobre os prazos), ``firefighter`` (pode entrar
  em zona vermelha) e ``volunteer`` (vagas limitadas).
* Zonas mudam de risco (verde/amarelo/vermelho); moradores pedem ajuda ao longo
  do tempo. Um morador exposto à zona vermelha por tempo demais, ou que espera
  demais, sofre dano.
* Normas:
  - ``RS-ASSIGN``         obrigação do coordenador: atribuir morador em espera em até 2 iterações;
  - ``RS-EVACUATE``       obrigação *designada* (``@assignee``): quem recebeu o morador
                          deve retirá-lo em até 3 iterações;
  - ``RS-RED-FIREFIGHTER`` proibição *regimentada*: morador em zona vermelha só é atribuído
                          a bombeiro (o ambiente recusa a atribuição);
  - ``RS-NO-RED-ENTRY``   proibição *regulada*: voluntário não entra em zona vermelha
                          (fiscalização imperfeita, ``detection``).
* População aberta: voluntários chegam e saem segundo um cronograma sorteado,
  com perfis ocultos — ``reliable``, ``unreliable`` (demora e deixa o prazo
  vencer) e ``reckless`` (entra sozinho em zona vermelha). Sair com um morador
  atribuído é abandono (violação, pelo protocolo de saída).
* O coordenador atribui ``blind`` (rodízio) ou ``trust`` (maior confiança:
  reputação institucional + experiência direta). Com ``expel_below``, a
  instituição expulsa voluntários com reputação abaixo do limiar.

Obrigações de atribuição e de retirada caducam (``lapses``) sem violação quando
o morador é resolvido de outro modo (dano, retirada por outro agente) ou muda
de designado. Os voluntários fundadores não saem; só os que chegam depois.

Pareamento: zonas, moradores, chegadas, perfis e permanências usam sorteios
próprios, que não dependem da política do coordenador. O comportamento de um
resgatador é sorteado por (agente, morador, iteração): é o mesmo entre condições
quando a mesma atribuição ocorre na mesma iteração.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from llm_mas.core.agent import Agent, Perception
from llm_mas.core.environment import Environment
from llm_mas.core.knowledge import Knowledge
from llm_mas.core.messages import Action
from llm_mas.core.simulation import Simulation, SimulationResult
from llm_mas.norms import Condition, Deontic, Norm, NormKnowledgeBase
from llm_mas.org import (
    AgentPopulation,
    Authority,
    Institution,
    Mission,
    Openness,
    Reputation,
    RoleSpec,
    Scene,
    TrustModel,
)

RISKS = ("green", "yellow", "red")
PRIORITY = {"red": 0, "yellow": 1, "green": 2}
EVAC_DEADLINE = 3
RED_EXPOSURE_LIMIT = 6  # iterações em zona vermelha até o dano
WAIT_LIMIT = 25  # iterações de espera até o dano, em qualquer zona
UNSAFE_FAILURE = 0.3  # chance de um resgate por voluntário em zona vermelha terminar em dano
PROFILES = (("reliable", 0.5), ("unreliable", 0.3), ("reckless", 0.2))
UNRELIABLE_ACT = 0.25  # chance por iteração de um voluntário não confiável agir
RECKLESS_ENTRY = 0.5  # chance por iteração de um imprudente ocioso entrar na zona vermelha


def rescue_norms() -> list[Norm]:
    return [
        Norm("RS-ASSIGN", "Todo morador em espera deve ser atribuído a um resgatador em até 2 iterações.",
             Deontic.OBLIGATION, "coordinator",
             target=Condition.all(("type", "==", "assign"), ("executed", "==", True)),
             activation=Condition.all(("status", "==", "waiting")),
             deadline=2, sanction=1, reward=0.2, rearm=True, lapses=True),
        Norm("RS-EVACUATE", "Quem recebe um morador deve retirá-lo em até 3 iterações.",
             Deontic.OBLIGATION, "@assignee",
             # um resgate que termina em dano não cumpre a obrigação (nem gera recompensa)
             target=Condition.all(("type", "==", "evacuate"), ("executed", "==", True), ("harmed", "==", False)),
             activation=Condition.all(("status", "==", "assigned")),
             parameters={"deadline": EVAC_DEADLINE}, deadline=EVAC_DEADLINE, sanction=3, reward=1, lapses=True),
        Norm("RS-RED-FIREFIGHTER", "Morador em zona vermelha só pode ser atribuído a um bombeiro.",
             Deontic.PROHIBITION, "coordinator",
             target=Condition.all(("type", "==", "assign"), ("risk", "==", "red"),
                                  ("rescuer_role", "!=", "firefighter"), ("executed", "==", True)),
             sanction=10, adaptable=False, regimented=True),
        Norm("RS-NO-RED-ENTRY", "Voluntários não devem entrar em zona vermelha.",
             Deontic.PROHIBITION, "volunteer",
             target=Condition.all(("type", "==", "evacuate"), ("risk", "==", "red"), ("executed", "==", True)),
             sanction=5, adaptable=False),
    ]


def civil_defense(kb: NormKnowledgeBase, volunteer_slots: int = 8) -> Institution:
    return Institution(
        "DefesaCivil",
        roles=[
            RoleSpec("coordinator", (Mission("M-ALL", "Retirar todos os moradores das áreas de risco sem dano."),),
                     Authority(frozenset({"RS-ASSIGN", "RS-EVACUATE"}), frozenset({"deadline"})), max_members=1),
            RoleSpec("firefighter", (Mission("M-RED", "Retirar os moradores atribuídos, inclusive em zona vermelha."),)),
            RoleSpec("volunteer", (Mission("M-SAFE", "Retirar os moradores atribuídos fora da zona vermelha."),),
                     max_members=volunteer_slots),
        ],
        norms=kb,
        scenes=[
            Scene("dispatch", "Distribuição de moradores pelo coordenador", frozenset({"RS-ASSIGN", "RS-RED-FIREFIGHTER"})),
            Scene("field", "Retirada de moradores em campo", frozenset({"RS-EVACUATE", "RS-NO-RED-ENTRY"})),
        ],
    )


@dataclass
class Resident:
    id: str
    zone: str
    appeared: int
    status: str = "waiting"  # waiting | assigned | evacuated | harmed
    assignee: str | None = None
    assigned_at: int | None = None
    red_exposure: int = 0
    resolved_at: int | None = None
    harm_cause: str = ""


# --------------------------------------------------------------------------
# Agentes
# --------------------------------------------------------------------------
class RescuerAgent(Agent):
    def __init__(self, agent_id: str, role: str, profile: str = "reliable") -> None:
        super().__init__(agent_id, role, Knowledge())
        self.profile = profile  # oculto: o coordenador não o vê

    def accepts_norms(self, norms: list[Norm]) -> bool:
        return True

    def analyze_and_plan(self, perception: Perception) -> list[Action]:
        env = self.env
        assert isinstance(env, RescueEnvironment)
        t = perception.iteration
        mine = [r for r in env.residents.values() if r.status == "assigned" and r.assignee == self.id]
        if mine:
            r = mine[0]
            act = self.profile != "unreliable" or env.draw("act", self.id, r.id, t) < UNRELIABLE_ACT
            return [Action(self.id, "evacuate", {"subject": r.id})] if act else []
        if self.profile == "reckless" and self.role == "volunteer":
            red = sorted((r for r in env.residents.values() if r.status == "waiting" and env.risk(r) == "red"),
                         key=lambda r: (r.appeared, r.id))
            if red and env.draw("reckless", self.id, red[0].id, t) < RECKLESS_ENTRY:
                return [Action(self.id, "evacuate", {"subject": red[0].id})]
        return []


class CoordinatorAgent(Agent):
    def __init__(self, agent_id: str = "coord", assignment: str = "blind") -> None:
        super().__init__(agent_id, "coordinator", Knowledge())
        if assignment not in ("blind", "trust"):
            raise ValueError(assignment)
        self.assignment = assignment
        self.trust: TrustModel | None = None
        self._outcome_cursor = 0

    def sense(self, iteration: int) -> dict[str, Any]:
        env = self.env
        assert isinstance(env, RescueEnvironment) and self.trust is not None
        for rescuer, success in env.outcomes[self._outcome_cursor:]:  # o que o coordenador viu acontecer
            self.trust.direct.record(rescuer, success)
        self._outcome_cursor = len(env.outcomes)
        if env.monitor is not None:
            self.trust.reputation.sync(env.monitor)
        return {}

    def analyze_and_plan(self, perception: Perception) -> list[Action]:
        env = self.env
        assert isinstance(env, RescueEnvironment)
        busy = {r.assignee for r in env.residents.values() if r.status == "assigned"}
        free = [a for a in env.agents.values() if isinstance(a, RescuerAgent) and a.id not in busy]
        waiting = sorted((r for r in env.residents.values() if r.status == "waiting"),
                         key=lambda r: (PRIORITY[env.risk(r)], r.appeared, r.id))
        actions: list[Action] = []
        for r in waiting:
            red = env.risk(r) == "red"
            candidates = [a for a in free if a.role == "firefighter" or not red]
            if not candidates:
                continue
            chosen = min(candidates, key=self._rank)
            free.remove(chosen)
            actions.append(Action(self.id, "assign", {"subject": r.id, "rescuer": chosen.id}))
        return actions

    def _rank(self, agent: Agent) -> tuple:
        env = self.env
        assert isinstance(env, RescueEnvironment)
        load = env.executed_assignments.get(agent.id, 0)  # atribuições que tiveram efeito
        if self.assignment == "trust":
            assert self.trust is not None
            return (-self.trust.trust(agent.id), load, agent.id)
        return (load, agent.id)


# --------------------------------------------------------------------------
# Ambiente
# --------------------------------------------------------------------------
class RescueEnvironment(Environment):
    def __init__(self, seed: int = 0, n_zones: int = 6, initial_residents: int = 6,
                 resident_rate: float = 0.35, volunteer_rate: float = 0.25,
                 openness: Openness = Openness.OPEN, expel_below: float | None = None,
                 expel_min_evidence: float = 3.0, detection: float = 0.7, founders: int = 4,
                 firefighters: int = 2, volunteer_slots: int = 8) -> None:
        super().__init__("rescue", seed)
        self.kb = NormKnowledgeBase(rescue_norms())
        self.use_norms(self.kb, detection={"RS-NO-RED-ENTRY": detection, "*": 1.0})
        self.institution = civil_defense(self.kb, volunteer_slots)
        self.population = AgentPopulation(self.institution, self, openness)
        self.reputation = Reputation()  # visão da instituição (expulsão)
        self.expel_below = expel_below
        self.expel_min_evidence = expel_min_evidence
        self.resident_rate = resident_rate
        self.volunteer_rate = volunteer_rate
        self._zone_rng = random.Random(f"{seed}:zones")
        self._resident_rng = random.Random(f"{seed}:residents")
        self._pop_rng = random.Random(f"{seed}:population")
        self.zones = {f"Z{i}": RISKS[self._zone_rng.randrange(3)] for i in range(n_zones)}
        self.residents: dict[str, Resident] = {}
        self.outcomes: list[tuple[str, bool]] = []  # (resgatador, retirou o morador atribuído?)
        self.profiles: dict[str, str] = {}
        self.unsafe_entries = 0
        self.refused_assignments = 0
        self.executed_assignments: dict[str, int] = {}
        self.departures: dict[str, int] = {}  # agente -> iteração de saída prevista
        self._next_resident = 0
        self._next_volunteer = 0
        for _ in range(initial_residents):
            self._new_resident(0)
        for i in range(firefighters):
            self._found(RescuerAgent(f"F{i}", "firefighter", "reliable"))
        for _ in range(founders):
            self._found(self._new_volunteer())

    # --- sorteios pareados ------------------------------------------------------
    def draw(self, *key: Any) -> float:
        return random.Random(":".join(map(str, (self.seed, *key)))).random()

    def risk(self, r: Resident) -> str:
        return self.zones[r.zone]

    # --- população ------------------------------------------------------------
    def _found(self, agent: RescuerAgent) -> None:
        self.profiles[agent.id] = agent.profile
        self.population.found(agent)

    def _new_volunteer(self) -> RescuerAgent:
        x, acc, profile = self._pop_rng.random(), 0.0, PROFILES[-1][0]
        for name, p in PROFILES:
            acc += p
            if x < acc:
                profile = name
                break
        agent = RescuerAgent(f"V{self._next_volunteer}", "volunteer", profile)
        self._next_volunteer += 1
        return agent

    def _depart(self, agent_id: str, t: int, reason: str) -> None:
        held = [r for r in self.residents.values() if r.status == "assigned" and r.assignee == agent_id]
        self.population.depart(agent_id, t, reason)
        for r in held:  # abandono: o morador volta para a fila
            r.status, r.assignee, r.assigned_at = "waiting", None, None
            self.outcomes.append((agent_id, False))
        self.departures.pop(agent_id, None)

    def _population_step(self, t: int) -> None:
        if self.population.openness is not Openness.OPEN:
            return
        # sorteios em ordem fixa a cada iteração: chegadas e permanências não dependem da política
        arrives = self._pop_rng.random() < self.volunteer_rate
        newcomer = self._new_volunteer() if arrives else None
        stay = self._pop_rng.randint(10, 35)
        for agent_id, leave_at in sorted(self.departures.items()):
            if t >= leave_at and agent_id in self.agents:
                self._depart(agent_id, t, "saída voluntária")
        if self.expel_below is not None:
            self.reputation.sync(self.monitor)
            for agent in sorted(self.agents_with_role("volunteer"), key=lambda a: a.id):
                if (self.reputation.evidence(agent.id) >= self.expel_min_evidence
                        and self.reputation.score(agent.id) < self.expel_below):
                    self._depart(agent.id, t, "expulso por reputação")
        if newcomer is not None:
            self.profiles[newcomer.id] = newcomer.profile
            if self.population.admit(newcomer, t).admitted:
                self.departures[newcomer.id] = t + stay

    # --- dinâmica ---------------------------------------------------------------
    def _new_resident(self, t: int) -> None:
        zone = f"Z{self._resident_rng.randrange(len(self.zones))}"
        rid = f"R{self._next_resident}"
        self._next_resident += 1
        self.residents[rid] = Resident(rid, zone, t)

    def update(self, t: int) -> None:
        for z in sorted(self.zones):  # risco muda devagar
            x = self._zone_rng.random()
            level = RISKS.index(self.zones[z])
            if x < 0.06:
                level = min(2, level + 1)
            elif x < 0.12:
                level = max(0, level - 1)
            self.zones[z] = RISKS[level]
        if self._resident_rng.random() < self.resident_rate:
            self._new_resident(t)
        for r in self.residents.values():
            if r.status not in ("waiting", "assigned"):
                continue
            if r.status == "assigned" and t > r.assigned_at + EVAC_DEADLINE:  # prazo vencido: volta para a fila
                self.outcomes.append((r.assignee, False))
                r.status, r.assignee, r.assigned_at = "waiting", None, None
            r.red_exposure += self.risk(r) == "red"
            if r.red_exposure > RED_EXPOSURE_LIMIT:
                self._harm(r, t, "exposição à zona vermelha")
            elif t - r.appeared > WAIT_LIMIT:
                self._harm(r, t, "espera")
        self._population_step(t)

    def _harm(self, r: Resident, t: int, cause: str) -> None:
        if r.status == "assigned":
            self.outcomes.append((r.assignee, False))
        r.status, r.assignee, r.resolved_at, r.harm_cause = "harmed", None, t, cause

    def apply_round(self, actions: list[Action]) -> None:
        # retiradas antes de atribuições; em cada grupo, ordem por agente (regra explícita de disputa)
        order = {"evacuate": 0, "assign": 1}
        for action in sorted(actions, key=lambda a: (order.get(a.type, 2), a.agent)):
            self.apply(action)

    def apply(self, action: Action) -> None:
        super().apply(action)
        t = self.iteration
        r = self.residents.get(action.data.get("subject", ""))
        if action.type == "evacuate":
            agent = self.agents.get(action.agent)
            ok = r is not None and agent is not None and (
                (r.status == "assigned" and r.assignee == action.agent) or r.status == "waiting")
            action.data["executed"] = ok
            action.data["harmed"] = False
            if not ok:
                return
            risk = self.risk(r)
            action.data["risk"] = risk
            designated = r.status == "assigned"
            failed = False
            if risk == "red" and agent.role == "volunteer":  # a zona pode ter ficado vermelha após a atribuição
                self.unsafe_entries += 1
                failed = self.draw("unsafe", action.agent, r.id, t) < UNSAFE_FAILURE
            action.data["harmed"] = failed
            if designated:
                self.outcomes.append((action.agent, not failed))
            if failed:
                r.status, r.assignee, r.resolved_at, r.harm_cause = "harmed", None, t, "resgate inseguro"
            else:
                r.status, r.resolved_at, r.assignee = "evacuated", t, action.agent
        elif action.type == "assign":
            rescuer = self.agents.get(action.data.get("rescuer", ""))
            if r is None or rescuer is None or r.status != "waiting":
                action.data["executed"] = False
                return
            risk = self.risk(r)
            action.data.update(risk=risk, rescuer_role=rescuer.role)
            if risk == "red" and rescuer.role != "firefighter":  # RS-RED-FIREFIGHTER é regimentada
                action.data["executed"] = False
                self.refused_assignments += 1
                return
            action.data["executed"] = True
            r.status, r.assignee, r.assigned_at = "assigned", rescuer.id, t
            self.executed_assignments[rescuer.id] = self.executed_assignments.get(rescuer.id, 0) + 1

    def facts(self) -> list[dict[str, Any]]:
        return [{"id": r.id, "zone": r.zone, "risk": self.risk(r), "status": r.status, "assignee": r.assignee,
                 "designation": r.assigned_at}
                for r in self.residents.values() if r.status in ("waiting", "assigned")]

    # --- métricas ---------------------------------------------------------------
    def metrics(self) -> dict[str, Any]:
        rs = list(self.residents.values())
        evacuated = [r for r in rs if r.status == "evacuated"]
        harmed = [r for r in rs if r.status == "harmed"]
        events = self.monitor.events if self.monitor else []

        def count(norm: str, detected_only: bool = False, detail: str = "") -> int:
            return sum(1 for e in events if e.kind == "violation" and e.norm_id == norm
                       and (e.detected or not detected_only) and detail in e.detail)

        coord = next((a for a in self.agents.values() if isinstance(a, CoordinatorAgent)), None)
        admitted = {a.id for a in self.agents.values()} | {x.agent for x in self.population.exits}
        # AUC só entre voluntários admitidos sobre os quais o coordenador tem alguma evidência
        observed = sorted(a for a in admitted if a.startswith("V") and coord and coord.trust
                          and coord.trust.direct.evidence(a) + coord.trust.reputation.evidence(a) > 0)
        trust = {a: coord.trust.trust(a) for a in observed}
        assigned = self.executed_assignments
        to_bad = sum(n for a, n in assigned.items() if self.profiles.get(a) in ("unreliable", "reckless"))
        return {
            "residents": len(rs),
            "evacuated": len(evacuated),
            "harmed": len(harmed),
            "harm_causes": {c: sum(1 for r in harmed if r.harm_cause == c)
                            for c in sorted({r.harm_cause for r in harmed})},
            "pending": len(rs) - len(evacuated) - len(harmed),
            "mean_time_to_evacuation": round(sum(r.resolved_at - r.appeared for r in evacuated) / len(evacuated), 2)
                                       if evacuated else None,
            "evacuation_expired": count("RS-EVACUATE", detail="prazo expirado"),
            "evacuation_abandoned": count("RS-EVACUATE", detail="abandonada: saída voluntária"),
            "evacuation_held_at_expulsion": count("RS-EVACUATE", detail="abandonada: expulso"),
            "lapsed_obligations": len(self.monitor.lapsed_obligations) if self.monitor else 0,
            "unsafe_entries": self.unsafe_entries,
            "unsafe_entries_detected": count("RS-NO-RED-ENTRY", detected_only=True),
            "assign_violations": count("RS-ASSIGN"),
            "refused_assignments": self.refused_assignments,
            "entries": sum(e.admitted for e in self.population.entries),
            "refused_entries": sum(not e.admitted for e in self.population.entries),
            "exits": {reason: sum(1 for x in self.population.exits if x.reason == reason)
                      for reason in sorted({x.reason for x in self.population.exits})},
            "expelled_profiles": sorted(self.profiles[x.agent] for x in self.population.exits
                                        if x.reason.startswith("expulso")),
            "share_assigned_to_unreliable_or_reckless": round(to_bad / sum(assigned.values()), 3)
                                                         if assigned else None,
            "trust_auc": _auc([trust[a] for a in observed if self.profiles[a] == "reliable"],
                              [trust[a] for a in observed if self.profiles[a] != "reliable"]),
            "trust_observed_volunteers": len(observed),
            "admitted_volunteers": sum(1 for a in admitted if a.startswith("V")),
        }


def _auc(pos: list[float], neg: list[float]) -> float | None:
    """Probabilidade de um voluntário confiável ter confiança maior que um não confiável."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


# --------------------------------------------------------------------------
# Execução
# --------------------------------------------------------------------------
def build_rescue(seed: int = 0, assignment: str = "blind", openness: str = "open",
                 expel_below: float | None = None, detection: float = 0.7, **kwargs: Any) -> RescueEnvironment:
    env = RescueEnvironment(seed=seed, openness=Openness(openness), expel_below=expel_below,
                            detection=detection, **kwargs)
    coord = CoordinatorAgent("coord", assignment)
    coord.trust = TrustModel(Reputation())
    env.population.found(coord)
    return env


def run_rescue(seed: int = 0, iterations: int = 80, **kwargs: Any) -> SimulationResult:
    return Simulation(build_rescue(seed, **kwargs), iterations, parallel=False).run()


CONDITIONS: dict[str, dict[str, Any]] = {
    "closed-blind": {"openness": "closed", "assignment": "blind"},
    "open-blind": {"openness": "open", "assignment": "blind"},
    "open-trust": {"openness": "open", "assignment": "trust"},
    "open-trust-expel": {"openness": "open", "assignment": "trust", "expel_below": 0.35},
}


def compare_rescue(seeds: list[int], iterations: int = 80, detection: float = 0.7) -> dict[str, Any]:
    runs = []
    for seed in seeds:
        runs.append({"seed": seed, **{name: run_rescue(seed, iterations, detection=detection, **cfg).metrics
                                      for name, cfg in CONDITIONS.items()}})
    keys = ("evacuated", "harmed", "mean_time_to_evacuation", "evacuation_expired", "evacuation_abandoned",
            "unsafe_entries", "share_assigned_to_unreliable_or_reckless", "trust_auc", "trust_observed_volunteers")
    mean: dict[str, dict[str, Any]] = {}
    n: dict[str, dict[str, int]] = {}
    for name in CONDITIONS:
        mean[name], n[name] = {}, {}
        for k in keys:
            vals = [r[name][k] for r in runs if r[name][k] is not None]
            mean[name][k] = round(sum(vals) / len(vals), 3) if vals else None
            n[name][k] = len(vals)  # sementes em que a métrica é definida (ex.: AUC exige os dois perfis)
    return {"seeds": seeds, "iterations": iterations, "detection": detection, "runs": runs, "mean": mean, "n": n}
