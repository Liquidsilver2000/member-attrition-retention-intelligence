# Model card

## Intended use

Demonstrate survival analysis and human-led review prioritization on fictional member histories.

## Inappropriate use

Do not use for real member contact, closure predictions, marketing eligibility, financial advice, or automated intervention.

## Data and evaluation

Seeded synthetic behavioral signals, event times, and right-censoring. Cox proportional-hazards fit on a member-level training split; concordance is measured on held-out members.

## Limitations and ethics

The synthetic event process does not model real member behavior. Proportional hazards, temporal drift, contact consent, and intervention effects are not established. The priority score is not uplift or causality.
