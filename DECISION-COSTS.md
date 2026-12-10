# What changes when a miss costs more?

On ten **invented** held-out windows, changing the cost of a missed case relative to a false alert did not give this fitted scorer an advantage over the fixed rule. With FP:FN weights of 1:1, 1:5 and 5:1, the best validation cutoff was about 0.52454 each time. The fitted rule and the fixed ten-failure rule each made two false alerts and two misses in the test set. Costs under those assumptions were 4, 12 and 12 for each. The fitted **average precision was 0.7278**, against 0.50 positive prevalence. This concerns ranking over invented labels, not a population calibration or operational recommendation.

## Derivation you can check by hand

Scores [0.8, 0.8, 0.3, 0.1] with labels [1, 0, 1, 0] must admit the two tied 0.8 cases together. After those cases: precision 1/2 and recall 1/2. At 0.3: precision 2/3 and recall 1. Stepwise average precision is (1/2)(1/2) + (1/2)(2/3) = **7/12**, not a trapezoid drawn through ranked points. No positive labels means AP is undefined. The no-alert policy is a valid candidate, including when a score is exactly one.

The model fits only 16 training windows. On the eight validation rows, the script evaluates every attainable cutoff and the no-alert policy, minimizes FP_cost × FP + FN_cost × FN, and favors fewer alerts on ties. Only then does it evaluate the ten test windows. Neither threshold search nor training sees test labels. The main branch used five fixed candidate cutoffs; this branch deliberately searches all distinct validation scores. These are unitless illustrative costs, not observed harm.

Run `python decision_costs.py` and `python -m unittest -v`. The fixed rule is not re-tuned. No live traffic, credentials, or account access.
