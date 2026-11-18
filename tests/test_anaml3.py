"""Metamodelo ANA-ML 3.0 executável: restrições C1–C12 e modelos dos projetos."""

import pytest

from llm_mas.anaml3.metamodel import CONSTRAINTS, Enforcement, Norm, check
from llm_mas.anaml3.models import evaluated_models, icu_study2_single_call, icu_study3_ev, mutants, rescue
from llm_mas.anaml3.report import report
from llm_mas.scenarios.icu import icu_norms


def status(model):
    return {cid: ("n/a" if v is None else ("ok" if not v else "violated")) for cid, v in check(model).items()}


def test_constraint_ids_are_c1_to_c12():
    assert [c.id for c in CONSTRAINTS] == [f"C{i}" for i in range(1, 13)]


@pytest.mark.parametrize("cid", [f"C{i}" for i in range(1, 13)])
def test_each_mutant_violates_exactly_its_constraint(cid):
    violated = [c for c, v in check(mutants()[cid]).items() if v]
    assert violated == [cid]


def test_study2_single_call_violates_separation_and_calibration():
    s = status(icu_study2_single_call())
    assert s["C2"] == "violated" and s["C3"] == "violated" and s["C8"] == "ok"


def test_study3_needs_recalibration_to_be_well_formed():
    assert status(icu_study3_ev())["C3"] == "violated"
    assert all(v != "violated" for v in status(icu_study3_ev(recalibrated=True)).values())


def test_rescue_supervisor_authority_comes_from_the_runtime_institution():
    assert status(rescue())["C10"] == "ok"
    assert status(rescue(supervisor_role="volunteer"))["C10"] == "violated"


def test_norms_are_traced_from_runtime_code():
    runtime = {n.id: n for n in icu_norms()}
    model = {n.id: n for n in icu_study2_single_call().norms}
    assert model.keys() == runtime.keys()
    assert model["ICU-CRITICAL"].enforcement is Enforcement.REGIMENTED and model["ICU-CRITICAL"].detection is None
    assert model["ICU-SPO2-LOW"].sanction == runtime["ICU-SPO2-LOW"].sanction


def test_not_applicable_is_distinguished_from_satisfied():
    m = rescue()
    assert check(m)["C1"] is None  # sem componentes LLM
    assert check(m)["C11"] == []


def test_report_is_complete():
    rep = report()
    assert len(rep["matrix"]) == len(evaluated_models())
    assert all(s["detected_only_target"] for s in rep["sensitivity"].values())


def test_regulated_norm_from_runtime_without_detection_is_flagged():
    n = Norm.from_runtime(icu_norms()[0], None)
    assert n.enforcement is Enforcement.REGULATED and n.detection is None
