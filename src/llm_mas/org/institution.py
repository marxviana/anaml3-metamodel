"""Pacote Institutional do ANA-ML 3.0 (requisito R10).

No ANA, papéis só aparecem como destinatários de normas. Aqui uma
``Institution`` é dona das normas e dos papéis:

* ``RoleSpec``  — papel com ``Mission``s (objetivos a que o papel se compromete),
                  limite de membros e ``Authority`` (normas e parâmetros que quem
                  ocupa o papel pode alterar ou aprovar);
* ``Scene``     — contexto de interação em que um subconjunto das normas vale;
* ``AuthorityCheckedSupervisor`` — impõe a restrição C10: uma mudança de norma só
                  é aprovada por um revisor cujo papel tem autoridade sobre ela.

O vocabulário segue OperA (papéis, cenas) e Moise+ (missões), sem pretender
reproduzi-los por inteiro.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from llm_mas.norms.adaptation import HumanSupervisor, ReviewDecision
from llm_mas.norms.knowledge_base import NormKnowledgeBase
from llm_mas.norms.norm import Norm

if TYPE_CHECKING:
    from llm_mas.norms.llm_components import NormProposal, ValidationResult


@dataclass(frozen=True)
class Mission:
    id: str
    description: str


@dataclass(frozen=True)
class Authority:
    """Normas (ids das normas gerais) e parâmetros que o papel pode alterar.
    ``parameters=None`` autoriza todos os parâmetros dessas normas."""

    norms: frozenset[str] = frozenset()
    parameters: frozenset[str] | None = None

    def covers(self, norm_id: str, parameters: set[str] | frozenset[str] = frozenset()) -> bool:
        base = norm_id.split("@")[0]  # normas específicas herdam a autoridade sobre a geral
        if base not in self.norms:
            return False
        return self.parameters is None or set(parameters) <= self.parameters


@dataclass(frozen=True)
class RoleSpec:
    name: str
    missions: tuple[Mission, ...] = ()
    authority: Authority = field(default_factory=Authority)
    max_members: int | None = None


@dataclass(frozen=True)
class Scene:
    id: str
    description: str
    norms: frozenset[str]


class Institution:
    def __init__(self, name: str, roles: list[RoleSpec], norms: NormKnowledgeBase,
                 scenes: list[Scene] | None = None) -> None:
        self.name = name
        self.roles: dict[str, RoleSpec] = {r.name: r for r in roles}
        self.norms = norms
        self.scenes: dict[str, Scene] = {s.id: s for s in scenes or []}
        for scene in self.scenes.values():
            unknown = [n for n in scene.norms if norms.get(n) is None]
            if unknown:
                raise ValueError(f"cena {scene.id} refere normas inexistentes: {unknown}")

    def role(self, name: str) -> RoleSpec:
        if name not in self.roles:
            raise KeyError(f"papel {name!r} não existe na instituição {self.name}")
        return self.roles[name]

    def norms_for_role(self, role: str, scene: str | None = None) -> list[Norm]:
        """Normas que um ocupante de ``role`` precisa conhecer (na cena, se dada)."""
        allowed = self.scenes[scene].norms if scene else None
        return [n for n in self.norms
                if (n.addressee in ("*", role) or n.addressee.startswith("@"))
                and (allowed is None or n.id.split("@")[0] in allowed)]

    def authorized(self, role: str, norm_id: str, parameters: set[str] | frozenset[str] = frozenset()) -> bool:
        return role in self.roles and self.roles[role].authority.covers(norm_id, parameters)


class AuthorityCheckedSupervisor:
    """Envolve um supervisor: antes de consultá-lo, rejeita propostas sobre normas
    ou parâmetros fora da autoridade do papel do revisor (restrição C10)."""

    def __init__(self, institution: Institution, reviewer_role: str, inner: HumanSupervisor) -> None:
        institution.role(reviewer_role)  # falha cedo se o papel não existir
        self.institution = institution
        self.reviewer_role = reviewer_role
        self.inner = inner

    def review(self, proposal: NormProposal, validation: ValidationResult) -> ReviewDecision:
        params = set(proposal.parameters)
        if proposal.persistence is not None:
            params.add("persistence")
        if not self.institution.authorized(self.reviewer_role, proposal.base_norm_id, params):
            return ReviewDecision(False, self.reviewer_role,
                                  f"papel {self.reviewer_role} sem autoridade sobre {proposal.base_norm_id} {sorted(params)}")
        decision = self.inner.review(proposal, validation)
        return ReviewDecision(decision.approved, f"{self.reviewer_role}:{decision.reviewer}", decision.notes)
