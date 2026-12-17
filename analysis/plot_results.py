"""English, print-ready figures from compute_metrics.py outputs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from compute_metrics import HERE, MAIN, OUT

DEST = HERE / "figures"
DEST.mkdir(exist_ok=True)
ink, muted = "#142F46", "#486075"
colors = ["#1461AE", "#CE5918", "#7745A7", "#008075"]
names = ["ACT", "SmolVLA", "X-VLA", "Multi-task MLP"]
ns = [10, 25, 50]
plt.rcParams.update({"font.size":11, "text.color":ink, "axes.labelcolor":ink,
    "xtick.color":muted, "ytick.color":muted, "axes.spines.top":False, "axes.spines.right":False,
    "axes.spines.left":False, "axes.edgecolor":"#BBCAD5", "legend.frameon":False,
    "axes.titleweight":"bold", "axes.titlecolor":ink, "pdf.fonttype":42})


def read(name):
    return pd.read_csv(OUT / (name+".csv"))


def page(num, title, subtitle, count=1, size=(10,5.8), left=.095, bottom=.21, top=.76, gap=.22):
    fig, axs = plt.subplots(1, count, figsize=size, squeeze=False)
    fig.subplots_adjust(left=left, bottom=bottom, top=top, right=.965, wspace=gap)
    fig.text(.04,.92,f"{num:02d}",size=15,weight="bold",color=colors[3])
    fig.text(.1,.92,title,size=18,weight="bold")
    fig.text(.04,.85,subtitle,color=muted,size=10.5)
    for ax in axs[0]:
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DEE7EE",lw=.8)
        ax.tick_params(length=0,pad=6)
    return (fig, *axs[0])


def finish(fig, num, footer):
    fig.text(.04,.042,footer,size=9,color=muted)
    for ext in ["png","pdf"]:
        fig.savefig(DEST/f"Fig{num:02d}.{ext}",dpi=300,facecolor="white")
    plt.close(fig)


def scale(ax, label=True):
    ax.set_ylim(0,110)
    ax.set_yticks(range(0,101,20))
    if label:
        ax.set_ylabel("Success rate (%)")


def bars(ax, categories, values, labels, palette):
    x = np.arange(len(categories))
    for i, seq in enumerate(values):
        rects = ax.bar(x+(i-.5)*.32,seq,.30,color=palette[i],label=labels[i])
        ax.bar_label(rects,fmt="%.1f",padding=3,fontsize=10,weight="bold")
    ax.set_xticks(x,categories)
    scale(ax)


def key(ax):
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=4,fontsize=10)


model = read("model")
seed = read("seed")
task = read("task")
frame = read("frame0")
tasks = sorted(task.task.unique())
labels = [s.removesuffix("-v3").replace("-"," ").title() for s in tasks]


def matrix(n):
    return task[task.n_demos.eq(n) & task.model.isin(MAIN)].pivot(
        index="task",columns="model",values="mean_pct").loc[tasks,MAIN].to_numpy()


fig, ax = page(1,"Demonstration Size vs Success Rate",
    "S5   /   Large markers: seed means     Small dots: training seeds     Whiskers: exploratory 95% t intervals",
    size=(11,6.5),top=.74)
for i, m in enumerate(MAIN):
    sub = model[model.model==m].sort_values("n_demos")
    x = np.array(ns)+(i-1.5)*2.4
    ax.errorbar(x,sub.mean_pct,yerr=sub.t95_hi-sub.mean_pct,color=colors[i],marker="oDs^"[i],
                ms=7,capsize=4,lw=2,elinewidth=1.4,label=names[i],zorder=3)
    for xx,n in zip(x,ns):
        points = seed[(seed.model==m)&(seed.n_demos==n)].pct
        ax.scatter(xx+np.array([-.70,.48,1.05]),points,color=colors[i],s=24,edgecolor="white",lw=.7,zorder=5)
ax.set(xticks=ns, xlim=(4,56), ylim=(36,100), xlabel="Demonstrations per task", ylabel="Success rate (%)")
key(ax)
finish(fig,1,"Three seeds per setting, ten tasks, fixed test positions. Horizontal offsets separate series. Intervals describe seed variation only.")

fig, ax = page(2,"Per-task Success Rate at N = 50","S5   /   Mean of three training seeds per task",
               size=(11,8),left=.19,top=.74,bottom=.16)
ax.grid(False)
ax.grid(axis="x",color="#DEE7EE")
for i, vals in enumerate(matrix(50).T):
    ax.scatter(vals,np.arange(10)+(i-1.5)*.21,s=32,marker="oDs^"[i],label=names[i],color=colors[i])
ax.set(yticks=np.arange(10),yticklabels=labels,xlim=(-2,103),xlabel="Success rate (%)")
ax.invert_yaxis()
key(ax)
finish(fig,2,"Each task uses 20 fixed positions per seed. Vertical offsets separate models with equal scores.")

fig, *axes = page(3,"Success Rate Heatmap","S5   /   Cell values are percentages. All panels share a 0–100 scale.",
                  count=3,size=(13,7),left=.15,bottom=.20,top=.76,gap=.08)
for i,(ax,n) in enumerate(zip(axes,ns)):
    ax.grid(False)
    mat = matrix(n)
    ax.imshow(mat,aspect="auto",cmap="Blues",vmin=0,vmax=100)
    for (y,x),v in np.ndenumerate(mat):
        ax.text(x,y,f"{v:.1f}",ha="center",va="center",color="white" if v>=62 else ink,size=9.5)
    ax.set(xticks=range(4),xticklabels=["ACT","SmolVLA","X-VLA","MLP"],title=f"N = {n}",
           yticks=range(10),yticklabels=labels if i==0 else [""]*10)
    ax.tick_params(axis="x",labelsize=9)
finish(fig,3,"N = demonstrations per task. MLP = multi-task MLP. Each cell averages three seeds on the same 20 positions.")

fig, *axes = page(4,"Before vs After Frame-0 Fix","Matched training checkpoints   /   Dashed: pre-fix     Solid: S5 corrected",
                  count=3,size=(11,5.6),top=.73)
for i,ax in enumerate(axes):
    a = frame[frame.model==MAIN[i]].groupby("n_demos")[["before_pct","after_pct"]].mean()
    for col,style,colr,dy in [("before_pct","--",muted,-16),("after_pct","-",colors[i],7)]:
        ax.plot(ns,a[col],marker="o",ls=style,color=colr,lw=2)
        for n,v in a[col].items():
            ax.annotate(f"{v:.1f}",(n,v),xytext=(0,dy),textcoords="offset points",ha="center",size=9)
    ax.set(title=names[i],ylim=(35,94),xticks=ns,xlim=(4,56),xlabel="Demos per task")
axes[0].set_ylabel("Success rate (%)")
finish(fig,4,"Three seeds per point. Pre-fix scores are shown only for diagnosis. Stochastic policies may draw different action noise.")

fig, *axes = page(5,"Affected vs Unaffected Tasks","Frame-0 diagnostic   /   N = 50     Gray: pre-fix     Teal: S5 corrected",
                  count=2,size=(11,5.7),top=.72)
for ax,flag in zip(axes,[True,False]):
    subset = frame[(frame.n_demos==50)&(frame.affected==flag)]
    vals = subset.groupby("model")[["before_pct","after_pct"]].mean().loc[MAIN[:3]]
    bars(ax,names[:3],vals.values.T,["Pre-fix","S5"],["#93A6B8",colors[3]])
    ax.set_title("Affected" if flag else "Unaffected")
finish(fig,5,"Five tasks per group, 300 rollouts per bar. Group membership follows measured pre-fix displacement, not performance.")

for num,title,sub,cats,pairs,legend,nlist in [
    (6,"Goal Coordinate Ablation","S5   /   N = 50     State policies",["Single-task MLP","Multi-task MLP"],
     [["mlp_single_noxyz_f0fix","mlp_multi_noxyz_f0fix"],["mlp_single_f0fix",MAIN[3]]],
     ["Goal masked","Goal visible"],[50,50]),
    (7,"Pretrained vs Randomly Initialized Action Expert","S5   /   SmolVLA with a frozen vision-language backbone",
     ["N = 10","N = 50"],[["smolvla_noexpert_f0fix"]*2,[MAIN[1]]*2],
     ["Random expert","Pretrained expert"],[10,50])]:
    fig,ax = page(num,title,sub,top=.72)
    vals = [[model[(model.model==m)&(model.n_demos==n)].mean_pct.item() for m,n in zip(ms,nlist)] for ms in pairs]
    bars(ax,cats,vals,legend,["#92A7BA",colors[3] if num==6 else colors[1]])
    key(ax)
    finish(fig,num,"Three training seeds per bar, 200 episodes per seed. Mean differences are descriptive.")

fig,*axes = page(8,"Extended Training","S5   /   Long runs only     N = 50     Training seed 1000 only",
                 count=2,size=(11,5.8),top=.71)
for i,m in enumerate(["act_long_f0fix","smolvla_long_f0fix"]):
    a=model[model.model==m].sort_values("checkpoint")
    ax=axes[i]
    x=a.checkpoint/1000
    ax.plot(x,a.mean_pct,marker="o",color=colors[i],lw=2.4)
    for xx,v in zip(x,a.mean_pct):
        ax.annotate(f"{v:.1f}%",(xx,v),xytext=(0,9),textcoords="offset points",ha="center")
    ax.margins(x=.14)
    ax.set(xticks=x,ylim=(45,97),xlabel="Training steps (thousands)",
           title=["ACT  /  Constant LR","SmolVLA  /  Long cosine schedule"][i])
axes[0].set_ylabel("Success rate (%)")
finish(fig,8,"Each panel tracks one run with its own schedule. No standard-run checkpoints or between-seed intervals are shown.")

fig,ax = page(9,"ACT vs Multi-task MLP by Task","S5   /   N = 50     Positive values favor ACT",
              size=(10,6.8),left=.19,bottom=.17)
diff = matrix(50)[:,0]-matrix(50)[:,3]
order=np.argsort(-diff)
ax.grid(False)
ax.axvline(0,color=muted,lw=1)
rects=ax.barh(np.arange(10),diff[order],height=.63,
              color=[colors[1] if tasks[i]=="assembly-v3" else (colors[0] if diff[i]>=0 else colors[3]) for i in order])
ax.bar_label(rects,labels=[f"{v:+.1f}" if v else "0.0" for v in diff[order]],padding=5)
ax.set(yticks=range(10),yticklabels=np.array(labels)[order],xlim=(-32,95),xlabel="ACT minus multi-task MLP (percentage points)")
ax.invert_yaxis()
finish(fig,9,"Orange highlights Assembly. The overall gap is +2.83 pp; excluding Assembly it is -5.56 pp.")

fig,ax=page(10,"MLP Width, Depth and Activation","PRE-FIX ONLY   /   Legacy single-task ablation     N = 50     Excluded from S5 ranking")
means=read("prefix_architecture").groupby("model").pct.mean()
seq=["mlp_narrow","mlp","mlp_deep","mlp_identity"]
rects=ax.bar(np.arange(4),means.loc[seq],width=.57,color=[muted,colors[0],muted,colors[1]])
ax.bar_label(rects,fmt="%.2f",padding=4)
ax.set_xticks(range(4),["32 × 32\nReLU","64 × 64\nReLU","64 × 64 × 64\nReLU","64 × 64\nIdentity"])
scale(ax)
finish(fig,10,"Pre-fix results only. Three seeds per architecture. The blue reference and orange variant differ in hidden activation.")

fig,ax,bx=page(11,"Parameters and Training Cost","Image policies   /   Recorded training runs across all three demonstration budgets",
               count=2,size=(12,6.5),top=.72,left=.12,bottom=.23,gap=.43)
cost=read("cost")
for plot in [ax,bx]:
    plot.grid(False)
    plot.grid(axis="x",color="#DEE7EE")
    plot.set(yticks=range(3),yticklabels=names[:3],ylim=(2.5,-.5))
for i,m in enumerate(["act","smolvla","xvla"]):
    a=cost[cost.model==m]
    for j,(field,col) in enumerate([("total_M","#91A7B9"),("trainable_M",colors[0])]):
        v=a[field].iloc[0]
        ax.barh(i+(j-.5)*.31,v,height=.27,color=col,label=(["Total","Trainable"][j] if i==0 else None))
        ax.text(v+15,i+(j-.5)*.31,f"{v:g}",va="center",size=10)
    for k,row in enumerate(a.itertuples()):
        bx.scatter(row.train_time_s/60,i+(k-4)*.067,color=colors[1] if row.concurrent else colors[3],
                   s=30,marker="D" if row.concurrent else "o")
    v=a.train_time_s.mean()/60
    bx.plot([v,v],[i-.35,i+.35],color=ink,lw=1.7)
    bx.text(v+.4,i-.32,f"{v:.1f}",size=9)
ax.set(xlim=(0,1070),xlabel="Parameters (millions)")
key(ax)
bx.set(xlim=(65,90),xlabel="Wall-clock training time (minutes)",title="Nine runs per policy")
fig.text(.04,.093,"Multi-task MLP   /   7,620 total and trainable parameters (derived from architecture). S5 fit time unavailable.",size=10)
finish(fig,11,"Vertical marks: all-run means. Orange diamonds: concurrent workload. Evaluation time excluded.")
