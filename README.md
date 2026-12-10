# Login Risk Lab

An offline defensive-learning experiment with synthetic login-window counts. Fit a two-weight logistic model using explicit Python loops, derive its gradient, compare it with a simple rule, and inspect the mistakes. MATLAB implements the same calculation and plots its loss surface.

![Loss surface and gradient descent](images/loss.png)

**Held-out finding: the fitted model tied the simple rule.** Both made six correct decisions on ten fictional windows. They were both right on five, both wrong on three, and each alone was right once. Run `python paired_errors.py` for the four groups and the synthetic row IDs. This is not evidence of a production detection advantage.

## Branches & Major Variants

| Experiment | Finding on the synthetic fixture |
|---|---|
| [Decision costs](https://github.com/Matt-xyl/login-risk-lab/tree/variant/decision-costs) | Three cost ratios select the same validation cutoff; each model/rule pair ties on held-out cost. |
| [Posterior grid](https://github.com/Matt-xyl/login-risk-lab/tree/variant/posterior-grid) | Changing prior SD from 1 to 3 shifts a fixed example's mean model score from 0.3558 to 0.5236. |


## Run

Use Python 3.11 or newer. No packages are required for the calculation:

```sh
python run_lab.py
python -m unittest -v
```

On Windows, `py` can replace `python`. The demo writes `outputs/report.json`, `outputs/training.csv`, and `outputs/test_predictions.csv`. Re-running replaces these generated reports. The supplied data path can be changed with `--data`, but this project is designed for the small synthetic fixture, not production logs.

Optional plots in a virtual environment:

```sh
python -m pip install -r requirements-plot.txt
python plot_lab.py
```

In MATLAB, run `matlab/run_lab.m`. It reads the same fixture, trains the same model, chooses the threshold on validation rows, and asserts agreement with the saved Python results. Base MATLAB is sufficient. The MATLAB version was reviewed but not executed in the preparation environment; its parity assertions still need a MATLAB run.

## The security question

Repeated failed logins and many targeted accounts can help prioritize investigation. Here each row represents one **invented five-minute window for one hypothetical source and service**. `failures` counts failures; `accounts` counts distinct target accounts among those failures. No addresses, usernames, credentials, network calls, scanning, or live account actions are involved.

The labels are authored scenario labels, not observed compromises. Label 1 means the fictional scenario warrants investigation. Some normal scenarios have high counts and some suspicious ones have low counts. The task illustrates both false alarms and misses. Counts alone cannot establish a compromise, distinguish every tactic, or reliably detect distributed/slow attacks.

This complements a rule-based log parser: it studies the **mathematics and evaluation of a scoring rule**, not parsing of raw SSH messages. See the [model card and threat limits](docs/model-card.md).

## Where multivariable calculus enters

Use scaled features x1=failures/10 and x2=accounts/5. The intercept is fixed at -3 so the experiment has exactly two trainable parameters:

$$z=-3+w_1x_1+w_2x_2,\qquad p=\frac{1}{1+e^{-z}}.$$

With alpha=0.02, minimize

$$J(w_1,w_2)=\frac1N\sum_i[\log(1+e^{z_i})-y_i z_i]+\frac{\alpha}{2}(w_1^2+w_2^2).$$

Its partial derivatives are

$$\frac{\partial J}{\partial w_j}=\frac1N\sum_i(p_i-y_i)x_{ij}+\alpha w_j.$$

The code computes both derivatives and takes 500 gradient-descent updates with step size 0.1, starting from (0,0). It uses stable exponential formulas. This step size is an experimental setting for this bounded fixture; it is not guaranteed for arbitrary rescaled data.

The score is **not a calibrated probability of compromise**. Thresholded predictions and FP+5FN cost are discrete quantities; the program chooses among five thresholds on validation data. Do not differentiate that staircase cost as though it were the smooth training loss.

## Reproducible result

There are 16 training rows, 8 validation rows and 10 test rows. Scales, regularization, step size, and candidate thresholds are fixed teaching choices. Test data is used after fitting and threshold selection.

- Initial loss: 1.36108735; final loss: 0.28271042.
- Weights: (1.37913023, 2.13286368); chosen threshold: 0.50.

| Held-out result | Fitted model | Rule failures >= 10 |
| --- | ---: | ---: |
| True positives | 3 | 3 |
| False positives | 2 | 2 |
| True negatives | 3 | 3 |
| False negatives | 2 | 2 |
| Precision | 0.60 | 0.60 |
| Recall | 0.60 | 0.60 |
| FP + 5 FN | 12 | 12 |

The fitted model **does not beat the baseline on these test totals**. It also flags different individual rows, so compare the prediction CSV. This is a small teaching fixture, not a benchmark estimate for a population. Avoid tuning against these test results; make a fresh held-out scenario set for a later experiment.

## Read and change

1. Trace `features`, `sigmoid`, and `score` on one row.
2. Derive `loss_gradient` by hand, then run the finite-difference test.
3. Trace one iteration of `fit` before running all 500.
4. Inspect threshold selection and the train/validation/test separation.
5. Explain two false positives and two misses in the supplied scenario guide.
6. Translate one function to MATLAB yourself before reading its counterpart.

Tests cover finite-difference gradients, extreme sigmoid inputs, reproducible optimization, hand-counted confusion matrices, undefined metrics, threshold equality and malformed CSV input. They do not validate this as a real detector.

## Learning ownership and references

Prepared with AI assistance as a learning scaffold. Explain and modify it independently before treating it as evidence of your own coding or security expertise.

- [MITRE ATT&CK Password Guessing](https://attack.mitre.org/techniques/T1110/001/) — context for authentication-failure investigation; a model alert alone is not an ATT&CK attribution.
- [MIT OCW multivariable calculus](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) — gradients and optimization.
- [Python tutorial](https://docs.python.org/3/tutorial/) — language basics.

MIT license. All supplied observations are synthetic.
