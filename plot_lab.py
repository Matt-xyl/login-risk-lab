"""Optional plots: install matplotlib, then python plot_lab.py."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from risk_model import load_rows,fit,loss_gradient

root=Path(__file__).parent
rows=[row for row in load_rows(root/"data/synthetic_windows.csv") if row["split"]=="train"]
w1,w2,history=fit(rows)
values=np.linspace(-1,4,70)
X,Y=np.meshgrid(values,values)
Z=np.array([[loss_gradient(rows,x,y)[0] for x in values] for y in values])
h=np.array(history)
fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
axes[0].contour(X,Y,Z,levels=20,cmap="viridis")
axes[0].plot(h[:,2],h[:,3],color="#b53d37",linewidth=2,label="gradient descent")
axes[0].scatter([w1],[w2],color="#b53d37")
axes[0].set(xlabel="w1",ylabel="w2",title="Loss as a function of two weights")
axes[0].legend()
axes[1].plot(h[:,0],h[:,1],color="#1c4762",linewidth=2)
axes[1].set(xlabel="Update",ylabel="Regularized training loss",title="Optimization on synthetic training data")
(root/"images").mkdir(exist_ok=True)
fig.savefig(root/"images/loss.png",dpi=170)
