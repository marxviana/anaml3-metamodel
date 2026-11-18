"""Pacote Open Population do ANA-ML 3.0 (requisito R11).

``AgentPopulation`` administra a entrada e a saída de agentes em um ambiente
normativo ligado a uma ``Institution``:

* ``EntryProtocol`` — o recém-chegado recebe um papel, as missões do papel
  (como objetivos) e as normas que valem para ele (consciência normativa, a
  primeira etapa do processo normativo do ANA). A entrada é recusada se o papel
  estiver cheio ou se o agente não aceitar as normas (``accepts_norms``).
* ``ExitProtocol``  — ao sair, as obrigações designadas ao agente que ficaram
  abertas são encerradas como violações (``NormMonitor.abandon``).

Em uma população fechada (``openness="closed"``) admit e depart falham:
o conjunto de agentes é o do início da execução.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from llm_mas.org.institution import Institution

if TYPE_CHECKING:
    from llm_mas.core.agent import Agent
    from llm_mas.core.environment import Environment
    from llm_mas.norms.monitor import NormEvent


class Openness(str, Enum):
    CLOSED = "closed"
    OPEN = "open"


@dataclass(frozen=True)
class EntryRecord:
    iteration: int
    agent: str
    role: str
    admitted: bool
    reason: str = ""


@dataclass(frozen=True)
class ExitRecord:
    iteration: int
    agent: str
    role: str
    abandoned: int  # obrigações designadas que ficaram abertas
    reason: str = "saída voluntária"


class EntryProtocol:
    def admit(self, institution: Institution, env: Environment, agent: Agent, iteration: int) -> EntryRecord:
        spec = institution.role(agent.role)
        members = len(env.agents_with_role(agent.role))
        if spec.max_members is not None and members >= spec.max_members:
            return EntryRecord(iteration, agent.id, agent.role, False, "papel sem vagas")
        norms = institution.norms_for_role(agent.role)
        accepts = getattr(agent, "accepts_norms", None)
        if accepts is not None and not accepts(norms):
            return EntryRecord(iteration, agent.id, agent.role, False, "recusou as normas")
        for mission in spec.missions:
            if mission.description not in agent.knowledge.goals:
                agent.knowledge.goals.append(mission.description)
        for norm in norms:  # consciência normativa
            agent.knowledge.remember(iteration, "norma", f"[{norm.id}] {norm.description}")
        env.register(agent)
        return EntryRecord(iteration, agent.id, agent.role, True)


class ExitProtocol:
    def depart(self, env: Environment, agent_id: str, iteration: int,
               reason: str = "saída voluntária") -> tuple[ExitRecord, list[NormEvent]]:
        agent = env.agents[agent_id]
        events = env.monitor.abandon(agent, iteration, reason) if env.monitor is not None else []
        env.unregister(agent_id)
        return ExitRecord(iteration, agent_id, agent.role, len(events), reason), events


@dataclass
class AgentPopulation:
    institution: Institution
    env: Environment
    openness: Openness = Openness.OPEN
    entry: EntryProtocol = field(default_factory=EntryProtocol)
    exit: ExitProtocol = field(default_factory=ExitProtocol)
    entries: list[EntryRecord] = field(default_factory=list)
    exits: list[ExitRecord] = field(default_factory=list)

    def found(self, agent: Agent) -> EntryRecord:
        """Membro fundador (antes da 1ª iteração): passa pelo protocolo de entrada
        em qualquer população, aberta ou fechada."""
        record = self.entry.admit(self.institution, self.env, agent, 0)
        if not record.admitted:
            raise ValueError(f"fundador {agent.id} não admitido: {record.reason}")
        return record

    def admit(self, agent: Agent, iteration: int) -> EntryRecord:
        if self.openness is not Openness.OPEN:
            raise RuntimeError("população fechada não admite novos agentes")
        record = self.entry.admit(self.institution, self.env, agent, iteration)
        self.entries.append(record)
        return record

    def depart(self, agent_id: str, iteration: int, reason: str = "saída voluntária") -> ExitRecord:
        """Saída voluntária ou expulsão pela instituição (``reason``)."""
        if self.openness is not Openness.OPEN:
            raise RuntimeError("população fechada: agentes não saem")
        record, _ = self.exit.depart(self.env, agent_id, iteration, reason)
        self.exits.append(record)
        return record
