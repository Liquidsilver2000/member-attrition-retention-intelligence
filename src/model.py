"""Synthetic, censored member histories and survival-model evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import train_test_split

FEATURES = (
    "login_recency_days",
    "monthly_balance_trend",
    "product_relationship_count",
    "unresolved_service_contacts",
    "direct_deposit_active",
    "member_tenure_years",
)
DURATION = "observed_months"
EVENT = "attrition_observed"


def generate_member_history(n_members: int = 1_200, random_state: int = 42) -> pd.DataFrame:
    """Generate fictional member histories with right-censored follow-up."""
    if n_members < 200:
        raise ValueError("n_members must be at least 200 for a held-out survival cohort.")

    rng = np.random.default_rng(random_state)
    login_recency = rng.gamma(2.0, 12.0, n_members).clip(0.0, 120.0)
    balance_trend = rng.normal(0.0, 0.12, n_members).clip(-0.5, 0.5)
    products = rng.integers(1, 7, n_members)
    service_contacts = rng.poisson(0.7, n_members)
    direct_deposit = rng.binomial(1, 0.58, n_members)
    tenure = rng.uniform(0.2, 25.0, n_members)
    relationship_value = rng.lognormal(8.0, 0.55, n_members) * (1.0 + 0.15 * products)

    log_hazard = (
        -0.018 * (login_recency - 30.0)
        - 1.1 * balance_trend
        - 0.16 * (products - 1)
        + 0.24 * service_contacts
        - 0.48 * direct_deposit
        - 0.025 * tenure
    )
    attrition_time = rng.exponential(scale=18.0 / np.exp(log_hazard))
    censor_time = rng.uniform(8.0, 36.0, n_members)
    observed = attrition_time <= censor_time
    duration = np.minimum(attrition_time, censor_time).clip(0.2, 36.0)

    return pd.DataFrame(
        {
            "login_recency_days": login_recency.round(1),
            "monthly_balance_trend": balance_trend.round(3),
            "product_relationship_count": products,
            "unresolved_service_contacts": service_contacts,
            "direct_deposit_active": direct_deposit,
            "member_tenure_years": tenure.round(1),
            "relationship_value_index": relationship_value.round(0),
            DURATION: duration.round(2),
            EVENT: observed.astype(int),
        }
    )


def fit_survival_model(
    data: pd.DataFrame, horizon_months: int = 12, random_state: int = 42
) -> dict[str, Any]:
    """Fit a Cox model on one member-level split and score held-out members."""
    if horizon_months < 1:
        raise ValueError("horizon_months must be positive.")
    required = set((*FEATURES, DURATION, EVENT, "relationship_value_index"))
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    train, test = train_test_split(data, test_size=0.25, random_state=random_state)
    model = CoxPHFitter(penalizer=0.08)
    model.fit(train[[*FEATURES, DURATION, EVENT]], duration_col=DURATION, event_col=EVENT)
    test_hazard = model.predict_partial_hazard(test.loc[:, FEATURES]).to_numpy().ravel()
    c_index = float(
        concordance_index(
            test[DURATION].to_numpy(),
            -test_hazard,
            test[EVENT].to_numpy(),
        )
    )

    scored = data.copy()
    scored["relative_hazard"] = (
        model.predict_partial_hazard(data.loc[:, FEATURES]).to_numpy().ravel()
    )
    survival = model.predict_survival_function(data.loc[:, FEATURES], times=[float(horizon_months)])
    scored["attrition_risk_at_horizon"] = 1.0 - survival.iloc[0].to_numpy()
    scored["intervention_priority"] = scored["attrition_risk_at_horizon"] * np.log1p(
        scored["relationship_value_index"]
    )
    scored = scored.sort_values("intervention_priority", ascending=False, ignore_index=True)

    return {
        "model": model,
        "c_index": c_index,
        "scored_data": scored,
        "test_data": test,
        "event_rate": float(data[EVENT].mean()),
        "horizon_months": horizon_months,
    }
