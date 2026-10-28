# Model card and exercises

## Intended use

Learning calculus, beginner Python, defensive triage evaluation, and MATLAB. This is not a production detector or an automatic account-blocking system. The program has no network access or account-changing behavior.

The fixture is manually authored. The splits are disjoint scenario IDs, not a random sample of real events. Repeated feature patterns across scenarios are possible. Labels are deliberately imperfectly separable by two counts, because legitimate retries and suspicious low-volume activity can overlap. The ten test labels are visible for teaching, so repeated human tuning would contaminate them even though the code keeps them out of fitting.

All windows are fixed at five minutes. No overlapping-window or cross-host aggregation is performed. A practical system would have to define and validate event deduplication, clock handling, source identity, service/account grouping and context before modeling.

## Held-out scenario meanings

| ID | Authored scenario | Label |
| --- | --- | ---: |
| test01 | No failures observed | 0 |
| test02 | A few ordinary mistakes on two accounts | 0 |
| test03 | One legitimate user repeatedly retries an old password | 0 |
| test04 | Two legitimate service accounts retain stale credentials | 0 |
| test05 | Low-volume guessing spread across five accounts | 1 |
| test06 | Repeated attempts across six accounts | 1 |
| test07 | Concentrated guessing against three accounts | 1 |
| test08 | High-volume attempts against eight accounts | 1 |
| test09 | A suspicious low-rate sequence identified by external context | 1 |
| test10 | A legitimate coordinated password reset creates many retries | 0 |

The external context used to author test09 and test10 is absent from the features. A scoring rule based only on these counts cannot recover missing context reliably.

## Calculus derivation

For one observation, d(log(1+exp(z))-yz)/dz=sigmoid(z)-y. Apply the chain rule dz/dw_j=x_j and average. The regularizer contributes alpha*w_j.

The Hessian is (1/N) sum p_i(1-p_i) x_i x_i^T + alpha*I. For any nonzero vector v, its quadratic form is a sum of nonnegative squares plus alpha*||v||². With alpha>0 this is strictly positive. The regularized loss is strictly convex and coercive, hence has a unique minimizer. Five hundred finite updates only approximate that minimizer; decreasing loss alone does not prove convergence to it.

## Experiments

1. Manually compute the first update using two training rows, then write a separate two-row test.
2. Implement the 2x2 Hessian using loops. Check symmetry and compare against finite differences of the gradient.
3. Try step sizes .01, .1 and 1 on the training set. Report loss and gradient norm, not only accuracy. Do not choose a setting using test labels.
4. Compare confusion matrices at .2, .5 and .8 on validation rows. Explain the tradeoff and why the cost function has jumps.
5. Change the assumed miss cost from 5 to 2 or 10. Select a threshold again using validation only. State that these are assumed costs, not monetary estimates.
6. Construct a fresh scenario set before measuring a changed model. Record the design of scenarios and do not claim broad real-world performance from a tiny hand-made set.

## Limits worth explaining in a portfolio

Missing success events, device/context information and baseline behavior; sensitivity to aggregation choices and feature scale; no calibrated probability; tiny synthetic sample; a fixed intercept; possible negative weights if the dataset changes; absence of concept-drift monitoring; no operational security deployment. Being able to explain these limits is part of the project.
