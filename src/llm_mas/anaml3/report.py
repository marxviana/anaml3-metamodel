"""Relatório de verificação: matriz modelo × restrição e sensibilidade (mutantes)."""

from __future__ import annotations

from typing import Any

from llm_mas.anaml3.metamodel import CONSTRAINTS, check
from llm_mas.anaml3.models import evaluated_models, mutants


def report() -> dict[str, Any]:
    matrix = []
    for model in evaluated_models():
        result = check(model)
        matrix.append({
            "model": model.name,
            "note": model.note,
            "status": {cid: ("n/a" if v is None else ("ok" if not v else "violated")) for cid, v in result.items()},
            "violations": [{"constraint": x.constraint, "element": x.element, "message": x.message}
                           for v in result.values() if v for x in v],
        })
    sensitivity = {}
    for cid, model in mutants().items():
        result = check(model)
        violated = sorted((c for c, v in result.items() if v), key=lambda c: int(c[1:]))
        sensitivity[cid] = {"model": model.name, "violated": violated, "detected_only_target": violated == [cid]}
    return {
        "constraints": [{"id": c.id, "requirement": c.requirement, "context": c.context, "ocl": c.text}
                        for c in CONSTRAINTS],
        "matrix": matrix,
        "sensitivity": sensitivity,
    }


def render(rep: dict[str, Any]) -> str:
    ids = [c["id"] for c in rep["constraints"]]
    mark = {"ok": "ok", "violated": "X", "n/a": "-"}
    lines = [f"{'modelo':<30}" + "".join(f"{i:>5}" for i in ids)]
    for row in rep["matrix"]:
        lines.append(f"{row['model']:<30}" + "".join(f"{mark[row['status'][i]]:>5}" for i in ids))
    lines.append("")
    for row in rep["matrix"]:
        for v in row["violations"]:
            lines.append(f"{row['model']}: {v['constraint']} [{v['element']}] {v['message']}")
    lines.append("")
    lines.append("Sensibilidade (um defeito por restrição):")
    for cid, s in rep["sensitivity"].items():
        lines.append(f"  {cid:<4} {s['model']:<48} violadas: {', '.join(s['violated']) or '-'}"
                     f"{'' if s['detected_only_target'] else '  <-- inesperado'}")
    return "\n".join(lines)
