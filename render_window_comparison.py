"""Draw the ten held-out, synthetic decisions. No model fitting or network access."""
import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "examples" / "test_predictions_reference.csv"
REFERENCE = ROOT / "examples" / "report_reference.json"
FIGURE = ROOT / "images" / "held-out-windows.svg"
CELLS = ("both_right", "model_only", "rule_only", "both_wrong")


def summarize(rows):
    """For each paired correctness cell, count review (1) and no-review (0) labels."""
    cells = {k: [0, 0] for k in CELLS}  # zero index: no-review; one: review.
    matrices = [{k: 0 for k in ("tp", "fp", "tn", "fn")} for _ in range(2)]
    seen = set()
    for row in rows:
        key = row["id"]
        if not key or key in seen:
            raise ValueError("each fictional test window must occur once")
        seen.add(key)
        raw = [row[k] for k in ("label", "model_alert", "baseline_alert")]
        if any(v not in ("0", "1") for v in raw):
            raise ValueError("labels and decisions must be 0 or 1")
        true, model, rule = map(int, raw)
        mr, rr = model == true, rule == true
        cell = ("both_right" if rr else "model_only") if mr else ("rule_only" if rr else "both_wrong")
        cells[cell][true] += 1
        for pred, counts in zip((model, rule), matrices):
            counts[{(1,1):"tp", (0,1):"fp", (0,0):"tn", (1,0):"fn"}[(true, pred)]] += 1
    if not seen:
        raise ValueError("no held-out windows")
    return cells, matrices


def read_result():
    with PREDICTIONS.open(encoding="utf-8", newline="") as f:
        cells, matrices = summarize(csv.DictReader(f))
    reference = json.loads(REFERENCE.read_bytes())
    total = sum(sum(cell) for cell in cells.values())
    if total != reference["split_sizes"]["test"] or total != 10:
        raise ValueError("this figure is for the historical ten-window test split")
    for ours, field in zip(matrices, ("test_model", "test_baseline_failures_ge_10")):
        if any(ours[k] != reference[field][k] for k in ours):
            raise ValueError("predictions disagree with the stored confusion matrix")
    return cells, matrices


def draw(cells, matrices):
    total = sum(sum(cell) for cell in cells.values())
    if total != 10 or max(map(sum, cells.values())) > 6:
        raise ValueError("this layout is for the original ten-window figure; review a different distribution separately")
    m, r = [a["tp"] + a["tn"] for a in matrices]
    title = f"Both methods got {m} of {total} right." if m == r else f"Model: {m}/{total} right. Rule: {r}/{total} right."
    differing = [sum(cells[key][label] for key in ("model_only","rule_only")) for label in (0,1)]
    sub = f"They disagreed on {sum(differing)}: {differing[0]} no-review, {differing[1]} review."
    terms = ("Both correct", "Only model correct", "Only rule correct", "Both incorrect")
    describe = "; ".join(f"{title_}: {sum(cells[k])} ({cells[k][1]} review, {cells[k][0]} no-review)"
                         for title_, k in zip(terms, CELLS))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="560" height="380" viewBox="0 0 560 380" role="img" aria-labelledby="title description">',
             f'<title id="title">{escape(title)}</title>',
             f'<desc id="description">Ten fictional held-out windows. {escape(describe)}. Each mark counts one window. This is not operational evidence.</desc>',
             '<rect width="560" height="380" fill="#fbfaf6"/>',
             '<g font-family="Arial, Helvetica, sans-serif" fill="#202d32">']
    def text(x,y,txt,*,size=22,weight=400,anchor="start",family=None,color=None):
        font = f' font-family="{family}"' if family else ""
        fill = f' fill="{color}"' if color else ""
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}"{font}{fill}>{escape(str(txt))}</text>')
    def line(x1,y1,x2,y2):
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#8d9a96" stroke-width="1"/>')
    def mark(x,y,review,category=None):
        label = ' data-window="1"' if category is not None else ""
        fill = "#165e66" if review else "#fbfaf6"
        parts.append(f'<circle{label} cx="{x}" cy="{y}" r="7.5" fill="{fill}" stroke="#174f54" stroke-width="2.5"/>')
    text(22,45,title,size=31,weight=600,family="Georgia, Times New Roman, serif")
    text(23,75,sub,size=21)
    text(165,124,"Rule right",weight=600)
    text(370,124,"Rule wrong",weight=600)
    line(22,136,537,136); line(143,136,143,299); line(347,136,347,299); line(22,217,537,217); line(22,299,537,299)
    text(24,173,"Model",weight=600);text(24,198,"right",weight=600)
    text(24,254,"Model",weight=600);text(24,279,"wrong",weight=600)
    for k,(x,y,end),term in zip(CELLS, ((167,177,332),(371,177,522),(167,259,332),(371,259,522)),terms):
        no,yes=cells[k]
        parts.append(f'<g data-cell="{k}"><title>{term}: {yes} review, {no} no-review.</title>')
        for index in range(no+yes):
            mark(x+23*index,y,index<yes,k)
        text(end,y+8,no+yes,weight=600,anchor="end",size=25)
        parts.append("</g>")
    mark(31,329,True);text(48,336,"Review label",size=20)
    mark(245,329,False);text(263,336,"No-review label",size=20)
    text(23,365,"One mark per fictional test window.",size=19,color="#394947")
    parts.extend(("</g>", "</svg>"))
    return ("\n".join(parts)+"\n").encode("utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true",help="regenerate in memory and compare the committed bytes")
    group.add_argument("--build",action="store_true",help="regenerate only the SVG from tracked reference outputs")
    args=p.parse_args()
    cells, matrices=read_result()
    raw=draw(cells,matrices)
    if args.build:
        FIGURE.write_bytes(raw)
    elif FIGURE.read_bytes()!=raw:
        p.exit(1,"Figure differs from the checked-in synthetic predictions.\n")
    print("Verified 10 held-out windows and both confusion matrices.")


if __name__=="__main__":
    main()
