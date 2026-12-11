# Login Risk Lab

The fitted model and the simple rule missed the same two windows labeled for review. Where they disagreed, the fixture labeled both windows “no review.”

![Ten fictional test windows: both methods right on five, only the model right on one, only the rule right on one, and both wrong on three. Both disagreements carried the no-review label.](images/held-out-windows.svg)

| Outcome on a fictional window | Review label | No-review label | Windows |
|---|---:|---:|---:|
| Both right | 3 | 2 | 5 |
| Only the fitted model right | 0 | 1 | 1 |
| Only the simple rule right | 0 | 1 | 1 |
| Both wrong | 2 | 1 | 3 |
| Total | 5 | 5 | 10 |

Each mark represents one test window. “Right” means the decision matches the author's synthetic label. [Check the confusion matrices](#reproducible-result) for each method's true positives, false positives, true negatives and misses.

On the held-out data, the fitted model and the simple rule each got six of ten fictional windows right. Both were right on five windows, both were wrong on three, and each got one right that the other missed. Run `python paired_errors.py` to see the four groups and their synthetic row IDs. The tie tells us nothing about an advantage on production data.

## Branches & Major Variants

| Experiment | Finding on the synthetic fixture |
|---|---|
| [Decision costs](https://github.com/Matt-xyl/login-risk-lab/tree/variant/decision-costs) | Three cost ratios select the same validation cutoff; each model/rule pair ties on held-out cost. |
| [Posterior grid](https://github.com/Matt-xyl/login-risk-lab/tree/variant/posterior-grid) | Changing prior SD from 1 to 3 shifts a fixed example's mean model score from 0.3558 to 0.5236. |


## Run

Use Python 3.11 or newer. The calculation needs only the standard library:

```sh
python run_lab.py
python -m unittest -v
```

On Windows, use `py` in place of `python`. Each run replaces `outputs/report.json`, `outputs/training.csv`, and `outputs/test_predictions.csv`. Use `--data` to change the fixture path. The program is intended for small synthetic examples; keep production logs out of it.

Optional plots in a virtual environment:

```sh
python -m pip install -r requirements-plot.txt
python plot_lab.py
```

In MATLAB, run `matlab/run_lab.m`. The script reads the same fixture, fits the model, selects a threshold on the validation rows and checks the results against Python’s saved output. It needs only base MATLAB. The script has been reviewed; the parity assertions still need to be run in MATLAB.

## What the counts can tell you

A reviewer might prioritize a burst of failed logins involving many accounts. Here each row is an invented five-minute window for one hypothetical source and service. `failures` counts failed attempts; `accounts` counts the distinct accounts involved. The fixture has no addresses, usernames or credentials. The lab makes no network calls, performs no scans and takes no action on accounts.

The author assigned each scenario a label. Label 1 means the fictional window warrants investigation. High counts can occur in a normal scenario and low counts in a suspicious one, so the model makes both false alarms and misses. Counts alone cannot establish a compromise, distinguish every tactic or reliably detect distributed or slow attempts.

A rule-based parser would read raw SSH messages. This lab starts with the counts and tests the mathematics of a scoring rule. See the [model card and threat limits](docs/model-card.md).

## Loss and gradient

When does a fitted model disagree with a simple rule for reviewing failed logins? This offline experiment uses synthetic counts. The Python code fits a two-weight logistic model with explicit loops, so you can follow the gradient calculation. MATLAB implements the same calculation and plots the loss surface.

![Loss surface and gradient descent](images/loss.png)

Use scaled features x1=failures/10 and x2=accounts/5. The intercept is fixed at -3 so the experiment has exactly two trainable parameters:

$$z=-3+w_1x_1+w_2x_2,\qquad p=\frac{1}{1+e^{-z}}.$$

With alpha=0.02, minimize

$$J(w_1,w_2)=\frac1N\sum_i[\log(1+e^{z_i})-y_i z_i]+\frac{\alpha}{2}(w_1^2+w_2^2).$$

Its partial derivatives are

$$\frac{\partial J}{\partial w_j}=\frac1N\sum_i(p_i-y_i)x_{ij}+\alpha w_j.$$

The code evaluates both derivatives using stable exponential formulas. It takes 500 gradient-descent steps of size 0.1, starting from (0,0). Rescaling the data changes the optimization problem; this fixture’s step size has no guarantee on other scales.

The score has no calibration as a probability of compromise. Thresholding makes the FP+5FN cost change in discrete steps. The program compares five thresholds on validation data; it takes derivatives only of the smooth training loss.

## Reproducible result

The fixture has 16 training rows, 8 validation rows and 10 test rows. The feature scales, regularization, step size and candidate thresholds are fixed for the exercise. The test rows stay out of fitting and threshold selection.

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

Run `python render_window_comparison.py --check` to verify the graphic against the tracked prediction CSV and both stored confusion matrices. Use `--build` to regenerate the SVG without fitting a model or contacting a service.

The totals hide disagreements you can see in the prediction CSV. This small teaching fixture cannot estimate performance in a population. If you change the model, make a fresh held-out scenario set so you do not tune it to these results.

## Read and change

1. Trace `features`, `sigmoid`, and `score` on one row.
2. Derive `loss_gradient` by hand, then run the finite-difference test.
3. Trace one iteration of `fit` before running all 500.
4. Inspect threshold selection and the train/validation/test separation.
5. Explain two false positives and two misses in the supplied scenario guide.
6. Translate one function to MATLAB yourself before reading its counterpart.

The tests check finite-difference gradients, extreme sigmoid inputs and whether optimization reproduces the same result. They also check hand-counted confusion matrices, undefined metrics, threshold equality and malformed CSV input. None tests the model as a real detector.

## Credits and references

This exercise was prepared with AI assistance. Before using it to demonstrate your own coding or security work, make a change you can explain independently.

- [MITRE ATT&CK Password Guessing](https://attack.mitre.org/techniques/T1110/001/) gives context for investigating authentication failures. A model alert alone cannot establish the technique.
- [MIT OCW multivariable calculus](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) covers gradients and optimization.
- [Python tutorial](https://docs.python.org/3/tutorial/) covers the language basics.

MIT license. All supplied observations are synthetic.
