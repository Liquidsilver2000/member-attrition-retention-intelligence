# Member Attrition & Retention Intelligence

An independent Streamlit survival-analysis workbench for synthetic credit-union member relationships. It models time-to-attrition with censoring, surfaces early-warning signals, and ranks an illustrative human-review queue.

## Executive summary and business problem

This project extends a generic churn score into member relationship intelligence: when may a synthetic relationship become inactive, and which cases merit a human check-in? It does not estimate the causal effect of an intervention.

## Objectives and methodology

- Generate seeded synthetic member histories with observed attrition and right-censoring.
- Fit a Cox proportional-hazards model and show Kaplan-Meier cohort context.
- Split at member level before fitting and report held-out concordance.
- Estimate horizon-specific risk and combine it with a synthetic relationship-value index for a configurable review queue.

## Architecture and workflow

See [architecture.mmd](assets/diagrams/architecture.mmd). `app.py` supplies controls, Plotly visualizations, and CSV downloads; `src/model.py` generates data, fits the survival model, and scores the cohort.

## Technology stack

Python 3.11–3.13, Streamlit, pandas, NumPy, lifelines, scikit-learn, and Plotly.

## Application screenshot

![Application screenshot](assets/screenshots/application.png)

*Overview: synthetic member-retention controls, key metrics, and churn-risk analysis.*

![Survival analysis](assets/screenshots/02_analytical_workflow.png)

*Survival analysis: compares synthetic member-retention patterns across time.*

## Repository structure

`app.py` contains the Streamlit interface; `src/model.py` contains synthetic generation and survival evaluation; `tests/` contains focused tests; `docs/` holds the data dictionary, technical documentation, model card, and user guide; `assets/` contains architecture and screenshots.

## Installation and local execution

Create an isolated environment with Python 3.11–3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Synthetic-data methodology and evaluation

Synthetic attrition times are generated from behavioral signals; observation is truncated by a simulated follow-up window to create right-censoring. The Cox model is fitted on a member-level training split. Concordance and scores are computed at runtime; no production result is claimed.

## Limitations and responsible use

This is not a real member prediction, retention intervention, causal uplift estimate, or permission to contact a member. Proportional-hazards assumptions, calibration, contact preferences, and human review matter in any real application.

## Testing and quality checks

Run `pytest -q`, `ruff check .`, and `pip-audit -r requirements.txt`.

## Future enhancements

Add time-varying covariates, external validation, intervention-effect experiments, calibration monitoring, and member-preference safeguards.

Author: Sital Nayee
