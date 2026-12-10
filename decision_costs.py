"""Offline decision-cost and precision/recall sensitivity on fictional, held-out windows."""
from fractions import Fraction as F
import math
from paired_errors import ROOT
from risk_model import load_rows,fit,score


def curve(pairs):
    """Rows: (threshold, TP, FP, TN, FN), starting with the no-alert policy."""
    pairs=list(pairs)
    if not pairs: raise ValueError("nonempty case set required")
    buckets={}; pos=0
    for p,y in pairs:
        if not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<=1 or type(y) is not int or y not in (0,1):
            raise ValueError("finite probability-like scores and binary labels required")
        a=buckets.setdefault(p,[0,0]);a[y]+=1;pos+=y
    neg=len(pairs)-pos;tp=fp=0
    out=[(None,0,0,neg,pos)]
    for cut,(n,p) in sorted(buckets.items(),reverse=True):
        fp+=n;tp+=p;out.append((cut,tp,fp,neg-fp,pos-tp))
    return out


def average_precision(points):
    """Non-interpolated area under the precision/recall staircase; tied scores pooled."""
    positives=points[0][4]
    if not positives: return None
    prev=0; ap=F(0)
    for _,tp,fp,tn,fn in points[1:]:
        ap+=F(tp-prev,positives)*F(tp,tp+fp);prev=tp
    return ap


def choose(validation,fp_cost,fn_cost):
    for x in (fp_cost,fn_cost):
        if type(x) is not int or x<=0: raise ValueError("costs must be positive integers")
    # Same cost: investigate fewer windows, with None representing no alerts.
    return min(curve(validation),key=lambda r:(r[2]*fp_cost+r[4]*fn_cost,r[1]+r[2]))[0]


def at(pairs,cut):
    pred=[(bool(cut is not None and p>=cut),y) for p,y in pairs]
    return (sum(r and y==1 for r,y in pred),sum(r and y==0 for r,y in pred),
            sum(not r and y==0 for r,y in pred),sum(not r and y==1 for r,y in pred))


def main():
    rows=load_rows(ROOT/"data"/"synthetic_windows.csv")
    fit_rows=[r for r in rows if r["split"]=="train"]
    a,b,_=fit(fit_rows)
    by={s:[(score(r,a,b),r["label"]) for r in rows if r["split"]==s] for s in ("validation","test")}
    test=[r for r in rows if r["split"]=="test"]
    print(f"Fictional rows: train={len(fit_rows)} validation={len(by['validation'])} test={len(test)}.")
    ap=average_precision(curve(by["test"]))
    ap_text="unavailable (no held-out positives)" if ap is None else f"{float(ap):.4f}"
    print(f"Test AP: {ap_text}; test prevalence: {sum(r['label'] for r in test)/len(test):.2f}.")
    print("FP cost  FN cost  chosen cutoff     held-out FP/FN  model cost   fixed rule cost")
    for fp,fn in ((1,1),(1,5),(5,1)):
        cut=choose(by["validation"],fp,fn)
        _,fp1,_,fn1=at(by["test"],cut)
        _,fp0,_,fn0=at([(int(r["failures"]>=10),r["label"]) for r in test],1)
        label="no alerts" if cut is None else f"{cut:.5f}"
        print(f"{fp:7}  {fn:7}  {label:14} {fp1:2}/{fn1:<2}          {fp1*fp+fn1*fn:3}             {fp0*fp+fn0*fn:3}")
if __name__=="__main__": main()
