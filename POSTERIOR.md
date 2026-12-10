# A grid posterior, not a compromise probability

For an invented window with 10 failures and 3 accounts, a grid over the two logistic weights gives a mean model score of **0.3558 with prior SD 1**, **0.4727 with SD 2**, and **0.5236 with SD 3**. All three use the same 16 fictional training rows, coefficient bounds −8 to +8, and 61 nodes per axis. No actual incidents or posterior predictive calibration data are involved. The range shows how much the answer to this teaching exercise depends on a modeling choice.

### Method

The intercept is fixed at −3. Features are failures/10 and accounts/5. Before observing the labels the two weights have independent zero-mean normal priors with the same stated standard deviation. On the square [−B, B]² the posterior density is proportional to the Bernoulli likelihood times the Gaussian prior density. The code adds stable log likelihoods, subtracts the largest log weight before exponentiation, applies tensor-product trapezoidal weights (half on an edge, quarter in a corner), then divides all masses by their sum. A constant grid-cell area cancels on normalization. The reported synthetic score is the posterior average of the logistic score, not the logistic score evaluated at the posterior mean.

With prior SD 2, using [−4,4]² instead of [−8,8]² drops the example score to **0.4547**. The narrow-grid estimate puts about **7.1% of its normalized mass** at nodes in the outer 10% of the square along either axis. This is a truncation diagnostic **inside** the chosen domain, not an estimate or upper bound on omitted mass. Refining the wider grid from 61 to 101 nodes per axis leaves the score at 0.4727 to four decimals. Grid convergence alone does not establish the adequacy of the likelihood, synthetic labels, or chosen bounds.

### Reproduce

Run `python posterior_grid.py` and `python -m unittest -v`. The tests include an independent midpoint integration with direct likelihoods and a deliberately unidentifiable design: if the two feature columns coincide, only the sum of the weights enters the likelihood. Equal marginal means then reflect the symmetric prior, not independent evidence for each coefficient. A case with no informative features recovers the symmetric truncated prior. No data or network services are accessed beyond the bundled fixture.
