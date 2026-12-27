# Technical documentation

Synthetic event time depends on generated engagement covariates; an independent follow-up time creates right-censored observations. Members are split before the Cox model is fit. Held-out concordance uses predicted partial hazard with event/censoring indicators. The complete generated cohort is scored only after model fitting for the illustrative queue.

The app separately fits a Kaplan-Meier curve for cohort context. Runtime dependencies are listed in `requirements.txt`; tests and linting use the development requirements. Run locally with `streamlit run app.py`.

See [architecture.mmd](../assets/diagrams/architecture.mmd). No external API or production data is used.
