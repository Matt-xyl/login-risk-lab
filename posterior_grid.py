"""A deterministic two-weight posterior teaching exercise on the training split only."""
import math
from dataclasses import dataclass
from paired_errors import ROOT
from risk_model import features,load_rows,sigmoid

@dataclass
class Grid:
    atoms: list
    mean: tuple
    edge_mass: float
    def predictive(self,x1,x2):
        if not all(math.isfinite(x) for x in (x1,x2)): raise ValueError("finite features required")
        return math.fsum(m*sigmoid(-3+a*x1+b*x2) for a,b,m in self.atoms)


def integrate(rows,prior_sd=2.,bound=8.,points=61):
    """Normalize likelihood times an independent zero-centered normal prior on a finite square."""
    if not all(math.isfinite(v) and .05<=v<=50 for v in (prior_sd,bound)) or type(points) is not int or not 3<=points<=161:
        raise ValueError("prior SD and bound must be within 0.05..50; grid size 3..161")
    if 2*bound/(points-1)>prior_sd:
        raise ValueError("grid spacing must not exceed the prior standard deviation")
    data=[(*features(r),r["label"]) for r in rows]
    if any(y not in (0,1) or not all(math.isfinite(x) for x in (a,b)) for a,b,y in data):
        raise ValueError("binary labels and finite features required")
    axis=[-bound+2*bound*i/(points-1) for i in range(points)]
    logs=[]
    for i,a in enumerate(axis):
        for j,b in enumerate(axis):
            terms=[]
            for x1,x2,y in data:
                z=-3+a*x1+b*x2
                if not math.isfinite(z): raise ValueError("linear score exceeds floating-point range")
                terms.append(y*z-max(z,0)-math.log1p(math.exp(-abs(z))))
            logw=math.fsum(terms)-(a*a+b*b)/(2*prior_sd**2)
            # In trapezoidal quadrature each endpoint along each axis has half weight.
            logw-=math.log(2)*((i in (0,points-1))+(j in (0,points-1)))
            logs.append((a,b,logw))
    peak=max(w for _,_,w in logs)
    if not math.isfinite(peak): raise ValueError("posterior is not representable on this grid")
    rel=[(a,b,math.exp(w-peak)) for a,b,w in logs]
    norm=math.fsum(w for _,_,w in rel)
    atoms=[(a,b,w/norm) for a,b,w in rel]
    mean=tuple(math.fsum(row[q]*row[2] for row in atoms) for q in (0,1))
    edge=math.fsum(w for a,b,w in atoms if max(abs(a),abs(b))>=.9*bound)
    return Grid(atoms,mean,edge)


def main():
    train=[r for r in load_rows(ROOT/"data"/"synthetic_windows.csv") if r["split"]=="train"]
    print("Training only (16 fictional rows); hypothetical score at 10 failures and 3 accounts.")
    print("prior SD   bound   points/axis    E[w1]     E[w2]    score    outer-grid mass")
    for sd,b,n in ((1,8,61),(2,8,61),(3,8,61),(2,4,61),(2,8,101)):
        g=integrate(train,sd,b,n)
        print(f"{sd:8} {b:7} {n:13} {g.mean[0]:9.4f} {g.mean[1]:9.4f} {g.predictive(1,.6):8.4f} {g.edge_mass:14.5f}")
if __name__=="__main__": main()
