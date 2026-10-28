"""Offline experiment: python run_lab.py [--data data/synthetic_windows.csv]."""
import argparse
import csv
import json
from pathlib import Path
from risk_model import load_rows, fit, choose_threshold, evaluate, confusion, score


def main():
    root = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data/synthetic_windows.csv")
    args = parser.parse_args()
    try:
        rows = load_rows(args.data)
        train = [row for row in rows if row["split"] == "train"]
        validation = [row for row in rows if row["split"] == "validation"]
        test = [row for row in rows if row["split"] == "test"]
        if not train or not validation or not test:
            raise ValueError("Need nonempty train, validation, and test splits.")
        w1,w2,history = fit(train)
        threshold = choose_threshold(validation,w1,w2)
        # The test rows are used only after fitting and threshold selection.
        fitted = evaluate(test,w1,w2,threshold)
        baseline = confusion([row["label"] for row in test],
                             [int(row["failures"] >= 10) for row in test])
        output = root / "outputs"
        output.mkdir(exist_ok=True)
        report = {"data_kind": "synthetic teaching scenarios, not real incidents",
                  "split_sizes": {"train":len(train),"validation":len(validation),"test":len(test)},
                  "weights":[w1,w2],"intercept":-3.0,"threshold":threshold,
                  "initial_loss":history[0][1],"final_loss":history[-1][1],
                  "test_model":fitted,"test_baseline_failures_ge_10":baseline}
        with (output/"report.json").open("w") as file:
            json.dump(report,file,indent=2,allow_nan=False)
        with (output/"training.csv").open("w",newline="") as file:
            writer=csv.writer(file)
            writer.writerow(["step","loss","w1","w2"])
            writer.writerows(history)
        with (output/"test_predictions.csv").open("w",newline="") as file:
            writer=csv.writer(file)
            writer.writerow(["id","label","score","model_alert","baseline_alert"])
            for row in test:
                value=score(row,w1,w2)
                writer.writerow([row["id"],row["label"],value,int(value>=threshold),int(row["failures"]>=10)])
        print(json.dumps(report,indent=2))
        print("Scores are not calibrated incident probabilities. Inspect false alarms and misses.")
    except (OSError,ValueError) as error:
        parser.exit(2,"Error: "+str(error)+"\n")


if __name__ == "__main__":
    main()
