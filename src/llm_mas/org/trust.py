"""Confiança e reputação (ANA-ML 3.0, pacote Open Population, requisito R12).

O registro normativo na memória de um agente não funcionou como sinal de
aprendizado nos nossos estudos; confiança é modelada aqui como um componente
próprio, separado de ``Knowledge``:

* ``Reputation``  — visão institucional, calculada dos ``NormEvent``s
  *detectados* (a instituição não sabe das violações que não detectou), com um
  modelo beta: (cumprimentos + 1) / (cumprimentos + violações + 2), com
  esquecimento opcional. Um recém-chegado começa em 0,5.
* ``DirectExperience`` — o que um agente observou pessoalmente das interações
  com outro (ex.: o coordenador vendo se a tarefa que atribuiu foi concluída).
* ``TrustModel``  — combina as duas, no espírito do FIRE (Huynh et al., 2006):
  a experiência direta pesa mais à medida que se acumula.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_mas.norms.monitor import NormEvent, NormMonitor


@dataclass
class _Beta:
    positive: float = 0.0
    negative: float = 0.0

    def decay(self, factor: float) -> None:
        self.positive *= factor
        self.negative *= factor

    @property
    def score(self) -> float:
        return (self.positive + 1.0) / (self.positive + self.negative + 2.0)

    @property
    def evidence(self) -> float:
        return self.positive + self.negative


@dataclass
class Reputation:
    forgetting: float = 1.0  # 1.0 = sem esquecimento; aplicado a cada evento novo do agente
    _records: dict[str, _Beta] = field(default_factory=lambda: defaultdict(_Beta))
    _cursor: int = 0

    def observe(self, event: NormEvent) -> None:
        if not event.detected:
            return
        rec = self._records[event.agent]
        rec.decay(self.forgetting)
        if event.kind == "fulfillment":
            rec.positive += 1.0
        else:
            rec.negative += 1.0

    def sync(self, monitor: NormMonitor) -> None:
        """Incorpora os eventos do monitor ainda não vistos."""
        for event in monitor.events[self._cursor:]:
            self.observe(event)
        self._cursor = len(monitor.events)

    def score(self, agent: str) -> float:
        return self._records[agent].score if agent in self._records else 0.5

    def evidence(self, agent: str) -> float:
        return self._records[agent].evidence if agent in self._records else 0.0


@dataclass
class DirectExperience:
    _records: dict[str, _Beta] = field(default_factory=lambda: defaultdict(_Beta))

    def record(self, agent: str, success: bool) -> None:
        rec = self._records[agent]
        if success:
            rec.positive += 1.0
        else:
            rec.negative += 1.0

    def score(self, agent: str) -> float:
        return self._records[agent].score if agent in self._records else 0.5

    def evidence(self, agent: str) -> float:
        return self._records[agent].evidence if agent in self._records else 0.0


@dataclass
class TrustModel:
    reputation: Reputation
    direct: DirectExperience = field(default_factory=DirectExperience)
    saturation: float = 5.0  # interações diretas para a experiência direta pesar 50%

    def trust(self, agent: str) -> float:
        n = self.direct.evidence(agent)
        w = n / (n + self.saturation)
        return w * self.direct.score(agent) + (1.0 - w) * self.reputation.score(agent)
