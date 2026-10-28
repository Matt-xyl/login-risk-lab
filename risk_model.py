"""Two-weight logistic model for a small, synthetic defensive-learning lab."""
import csv
import math


def load_rows(path):
    rows = []
    ids = set()
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        expected = ["id", "split", "failures", "accounts", "label"]
        if reader.fieldnames != expected:
            raise ValueError("CSV header must be: " + ",".join(expected))
        for number, row in enumerate(reader, 2):
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Wrong number of columns")
                if not row["id"] or row["id"] in ids:
                    raise ValueError("Missing or duplicate id")
                if row["split"] not in ("train", "validation", "test"):
                    raise ValueError("Unknown split")
                failures = int(row["failures"])
                accounts = int(row["accounts"])
                label = int(row["label"])
                if not 0 <= failures <= 10000 or not 0 <= accounts <= failures:
                    raise ValueError("Counts out of range")
                if (failures == 0) != (accounts == 0):
                    raise ValueError("Positive failures need a target account")
                if label not in (0, 1):
                    raise ValueError("Label must be 0 or 1")
            except (TypeError, ValueError) as error:
                raise ValueError("Invalid CSV row " + str(number) + ": " + str(error)) from error
            ids.add(row["id"])
            rows.append({"id": row["id"], "split": row["split"],
                         "failures": failures, "accounts": accounts, "label": label})
    if not rows:
        raise ValueError("CSV contains no observations.")
    return rows


def sigmoid(z):
    # Branching keeps exp() from overflowing for large positive/negative z.
    if not math.isfinite(z):
        raise ValueError("Score must be finite.")
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    value = math.exp(z)
    return value / (1.0 + value)


def features(row):
    # Fixed scales: there is no fitting of these constants on the test data.
    return row["failures"] / 10.0, row["accounts"] / 5.0


def score(row, w1, w2):
    x1, x2 = features(row)
    return sigmoid(-3.0 + w1 * x1 + w2 * x2)


def loss_gradient(rows, w1, w2, regularization=0.02):
    if not rows:
        raise ValueError("Need at least one training row.")
    if not all(math.isfinite(v) for v in (w1, w2, regularization)) or regularization < 0:
        raise ValueError("Weights and nonnegative regularization must be finite.")
    total = 0.0
    g1 = 0.0
    g2 = 0.0
    for row in rows:
        x1, x2 = features(row)
        label = row["label"]
        z = -3.0 + w1 * x1 + w2 * x2
        p = sigmoid(z)
        # Stable logistic cross-entropy; no log(0), even at extreme scores.
        total += max(z, 0.0) - label*z + math.log1p(math.exp(-abs(z)))
        g1 += (p - label) * x1
        g2 += (p - label) * x2
    count = len(rows)
    loss = total/count + regularization*(w1*w1 + w2*w2)/2.0
    return loss, g1/count + regularization*w1, g2/count + regularization*w2


def fit(rows, steps=500, learning_rate=0.1):
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    w1, w2 = 0.0, 0.0
    history = []
    for step in range(steps):
        loss, g1, g2 = loss_gradient(rows, w1, w2)
        history.append([step, loss, w1, w2])
        w1 -= learning_rate*g1
        w2 -= learning_rate*g2
    history.append([steps, loss_gradient(rows,w1,w2)[0], w1, w2])
    return w1, w2, history


def confusion(labels, predictions):
    if len(labels) != len(predictions) or not labels:
        raise ValueError("Need equally sized nonempty lists.")
    result = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for label, prediction in zip(labels, predictions):
        if label not in (0,1) or prediction not in (0,1):
            raise ValueError("Labels and predictions must be binary.")
        if label == 1 and prediction == 1:
            result["tp"] += 1
        elif label == 0 and prediction == 1:
            result["fp"] += 1
        elif label == 0 and prediction == 0:
            result["tn"] += 1
        else:
            result["fn"] += 1
    positives = result["tp"] + result["fp"]
    actual = result["tp"] + result["fn"]
    result["precision"] = result["tp"]/positives if positives else None
    result["recall"] = result["tp"]/actual if actual else None
    result["cost"] = result["fp"] + 5*result["fn"]
    return result


def evaluate(rows, w1, w2, threshold):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one.")
    labels = [row["label"] for row in rows]
    predictions = [int(score(row,w1,w2) >= threshold) for row in rows]
    return confusion(labels, predictions)


def choose_threshold(validation, w1, w2):
    # Explicit ties: retain the first (lowest) threshold with minimum cost.
    choices = [0.2, 0.35, 0.5, 0.65, 0.8]
    best = choices[0]
    best_cost = float("inf")
    for threshold in choices:
        cost = evaluate(validation,w1,w2,threshold)["cost"]
        if cost < best_cost:
            best = threshold
            best_cost = cost
    return best
