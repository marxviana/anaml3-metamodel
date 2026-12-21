# anaml3-metamodel

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25501360.svg)](https://doi.org/10.5281/zenodo.25501360)

Executable metamodel and implementation for the article

> M. Viana, E. Cirilo, P. Alencar, D. Cowan and C. Lucena,
> **"ANA-ML 3.0: An Evidence-Driven Metamodel for Adaptive Normative Multi-Agent Systems with Large Language Models, Institutions and Open Populations"** (in preparation).

ANA-ML 3.0 extends the ANA metamodel for adaptive normative agents with six packages: Cognitive, Epistemic, Enforcement, Norm Governance, Institutional and Open Population. It adds 35 metaclasses and twelve well-formedness constraints (C1–C12). This repository contains:

* **an executable form of the metamodel** (`src/llm_mas/anaml3/`): the metaclasses, the constraints C1–C12 as checks, the ten design models evaluated in the article, and one seeded defect (mutant) per constraint;
* **the Institutional and Open Population packages** (`src/llm_mas/org/`): roles with missions and authority, institutions, entry and exit protocols, beta reputation and direct-experience trust;
* **the rescue scenario** (`src/llm_mas/scenarios/rescue.py`): a civil-defense institution with volunteers who enter and leave, designated obligations that lapse, and regimented and regulated norms;
* **the `llm-mas` platform** these build on: agents, norm monitor, LLM components with deterministic counterparts, and the ICU, marketplace and project scenarios. The platform was used in the empirical studies of [marxviana/mas-llm-studies](https://github.com/marxviana/mas-llm-studies) and [marxviana/mas-anaml-llm](https://github.com/marxviana/mas-anaml-llm).

Nothing in this repository calls an LLM. All results below are deterministic and free to reproduce.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest            # 163 tests
```

## Reproducing the evaluation

| Article | Command | Output |
|---|---|---|
| Constraint check of the ten design models and mutation analysis | `llm-mas anaml3-check --json results/anaml3-check.json` | `results/anaml3-check.json` |
| Rescue scenario (five seeds, 80 iterations) | `llm-mas rescue --seeds 0 1 2 3 4 --json results/rescue.json` | `results/rescue.json` |
| UML diagrams of the metamodel | `.venv/bin/pip install matplotlib && .venv/bin/python analysis/uml_figures.py` | `analysis/figures/` |

Expected output of `anaml3-check`:

* violations in five design models: S1 adaptive LLM recommender (C12), S2 single-call LLM deliberation (C2, C3), S3 without recalibration (C3), marketplace (C8) and project (C8);
* each of the twelve mutants is detected by its own constraint and by no other.

## Traceability

| Package | Implementation |
|---|---|
| Cognitive, Epistemic | `norms/llm_components.py`, `scenarios/icu.py`, `experiments_ext.py`, `anaml3/metamodel.py` |
| Enforcement | `norms/norm.py`, `norms/monitor.py` (regimented and regulated norms, designated and lapsing obligations) |
| Norm Governance | `norms/adaptation.py` (deterministic safety bounds, supervisors), `org/institution.py` (authority check) |
| Institutional | `org/institution.py` |
| Open Population | `org/population.py`, `org/trust.py`, `scenarios/rescue.py` |

All paths are under `src/llm_mas/`.

## Related repositories

Each article of this line of work has its own repository (DOIs cover all versions):

| Repository | Article | DOI |
|---|---|---|
| [mas-anaml-llm](https://github.com/marxviana/mas-anaml-llm) | Workshop paper *Trustworthy LLM Agent Autonomy Through Normative Governance: Norm Deviation versus Norm Adaptation* (IEEE BigData 2026 workshop) | — |
| [mas-llm-studies](https://github.com/marxviana/mas-llm-studies) | *Do Large Language Models Improve Adaptive Normative Agents?* (submitted to IEEE Access) | [10.5281/zenodo.25492697](https://doi.org/10.5281/zenodo.25492697) |
| [anaml2-clinical-pathways](https://github.com/marxviana/anaml2-clinical-pathways) | *Governed LLM-Assisted Adaptation of Clinical Alarm Pathways: The ANA-ML 2.0 Modelling Language and Framework* (submitted to Discover Artificial Intelligence) | [10.5281/zenodo.25503190](https://doi.org/10.5281/zenodo.25503190) |
| **anaml3-metamodel** (this repository) | *ANA-ML 3.0: An Evidence-Driven Metamodel for Adaptive Normative Multi-Agent Systems with Large Language Models, Institutions and Open Populations* (in preparation) | [10.5281/zenodo.25501360](https://doi.org/10.5281/zenodo.25501360) |

## License and citation

Source code (`src/`, `analysis/`, `tests/`) is released under the [MIT License](LICENSE). Results (`results/`) are released under [CC BY 4.0](LICENSE-DATA). The repository is archived on Zenodo: DOI [10.5281/zenodo.25501360](https://doi.org/10.5281/zenodo.25501360) (all versions; version 1.0.0 is [10.5281/zenodo.25501361](https://doi.org/10.5281/zenodo.25501361)). To cite it, use the metadata in [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).
