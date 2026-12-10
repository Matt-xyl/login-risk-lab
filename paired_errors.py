"""Compare decisions row by row on the bundled, synthetic test windows."""
import csv
from pathlib import Path
from risk_model import load_rows, fit, choose_threshold, score

ROOT=Path(__file__).resolve().parent

def paired(rows):
    train=[r for r in rows if r["split"]=="train"]
    valid=[r for r in rows if r["split"]=="validation"]
    test=[r for r in rows if r["split"]=="test"]
    if not all((train,valid,test)): raise ValueError("all three splits are required")
    a,b,_=fit(train)
    threshold=choose_threshold(valid,a,b)
    cells={"both right":[],"only model right":[],"only rule right":[],"both wrong":[]}
    for r in test:
        model=(score(r,a,b)>=threshold)==bool(r["label"])
        rule=(r["failures"]>=10)==bool(r["label"])
        which=("both right" if rule else "only model right") if model else ("only rule right" if rule else "both wrong")
        cells[which].append(r["id"])
    return cells

if __name__=="__main__":
    for name,ids in paired(load_rows(ROOT/"data"/"synthetic_windows.csv")).items():
        print(f"{name:16} {len(ids):2}  {', '.join(ids) or 'none'}")
