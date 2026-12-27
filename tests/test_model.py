from src.model import fit_survival_model, generate_member_history


def test_member_history_is_reproducible_and_includes_censoring():
    first = generate_member_history(300, random_state=7)
    second = generate_member_history(300, random_state=7)
    assert first.equals(second)
    assert set(first["attrition_observed"].unique()) <= {0, 1}
    assert (first["observed_months"] > 0).all()


def test_survival_model_scores_a_held_out_cohort():
    history = generate_member_history(500, random_state=13)
    result = fit_survival_model(history, horizon_months=12, random_state=13)
    assert 0.0 <= result["c_index"] <= 1.0
    assert result["scored_data"]["attrition_risk_at_horizon"].between(0, 1).all()
    assert result["scored_data"]["intervention_priority"].is_monotonic_decreasing
