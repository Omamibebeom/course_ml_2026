"""Regenerate Fig12–14 from reviewed cases and source clips."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from extract_frames import ROOT, OUT, read, TASKS, cv2
from review_cases import TYPES

figdir=OUT/"figures"
figdir.mkdir(exist_ok=True)
cases=read(OUT/"failure_cases.csv")
labels=["ACT","SmolVLA"]
models=["act","smolvla"]
blue,teal,ink,gray="#1461ae","#008075","#142f46","#486075"
plt.rcParams.update({"font.size":11,"text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":ink,"ytick.color":ink,"pdf.fonttype":42})


def page(n,title,subtitle,size):
    fig=plt.figure(figsize=size)
    fig.text(.035,.93,str(n),color=teal,weight="bold",size=16)
    fig.text(.09,.93,title,weight="bold",size=19)
    fig.text(.035,.875,subtitle,color=gray,size=11)
    return fig


def save(fig,n,note):
    fig.text(.035,.035,note,color=gray,size=9.5)
    for ext in ["png","pdf"]:
        fig.savefig(figdir/f"Fig{n}.{ext}",dpi=300)
    plt.close(fig)


def stats(m,task=None):
    g=[r for r in cases if r["model"]==m and (not task or r["task"]==task)]
    c=Counter(r["primary_failure"] for r in g if r["review_status"]=="confirmed")
    return len(g),c,sum(r["review_status"]=="needs_review" for r in g)


fig=page(12,"Failure Type Distribution",
         "S5   /   N = 50     Reviewed video sample only     35 classified failures, 7 pending, 20 success controls",(11,6.8))
ax=fig.add_axes([.26,.15,.69,.61])
ax.set_axisbelow(True)
ax.grid(axis="x",color="#e0e8ef")
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
for i,m in enumerate(models):
    total,c,pending=stats(m)
    n=sum(c.values())
    values=[100*c[t]/n for t in TYPES]
    bars=ax.barh(np.arange(8)+(i-.5)*.36,values,height=.33,color=[blue,teal][i],
                 label=f"{labels[i]}: {total} reviewed, {n} classified failures")
    ax.bar_label(bars,labels=[f"{c[t]}/{n}   {v:.1f}%" if v else "0" for t,v in zip(TYPES,values)],padding=4,fontsize=9)
ax.set(yticks=range(8),yticklabels=TYPES,xlim=(0,68),xlabel="Share of classified failures within model (%)")
ax.invert_yaxis()
ax.legend(loc="lower center",bbox_to_anchor=(.47,1.02),ncol=2,frameon=False,fontsize=10)
save(fig,12,"One primary label per classified failure. Sampling caps vary in effect by task. No X-VLA footage was available.")

fig=page(13,"Failure Diagnosis by Model and Task",
         "S5   /   N = 50     Reviewed sample: ACT 29 videos, SmolVLA 33 videos     Cells show counts",(12,7.5))
ax=fig.add_axes([.222,.13,.74,.637])
rows=[]; names=[]
for task in TASKS:
    for m,label in zip(models,labels):
        total,c,pending=stats(m,task)
        rows.append([c[t] for t in (TYPES[1],TYPES[2],TYPES[4],TYPES[6])]+[pending,total-pending-sum(c.values()),total])
        names.append(f"{task[:-3]}   /   {label}")
arr=np.array(rows)
ax.imshow(arr,cmap="Blues",vmin=0,vmax=6,aspect="auto")
ax.set(xticks=range(7),xticklabels=["Grasp\nfailure","Object\ndropped","Misalignment","Incomplete\nmanipulation","Pending","Success\ncontrols","Videos\nreviewed"],
       yticks=range(10),yticklabels=names)
ax.xaxis.tick_top()
ax.tick_params(length=0,labelsize=10,pad=8)
ax.spines[:].set_visible(False)
for y,x in np.ndindex(arr.shape):
    if x>=4:
        ax.add_patch(plt.Rectangle((x-.5,y-.5),1,1,color=["#fce8d8","#e7f4f1","#e5ebf0"][x-4]))
    ax.text(x,y,str(arr[y,x]),ha="center",va="center",color="white" if x<4 and arr[y,x]>=4 else ink,weight="bold")
for y in [1.5,3.5,5.5,7.5]:
    ax.axhline(y,color="white",lw=3)
save(fig,13,"Only observed primary labels shown. Pending cases and controls are excluded from percentages. No X-VLA footage.")

fig=page(14,"Representative Failure Cases",
         "S5   /   N = 50     Selected illustrations from 62 reviewed clips (ACT 29, SmolVLA 33)     Time from video start",(13,10))
specs=[("C18","Object dropped",[31,47,57,92],(118,112,380,329)),
       ("C35","Grasp failure",[28,65,91,130],(130,118,398,340)),
       ("C41","Incomplete pull",[0,45,70,180],(34,82,415,398)),
       ("C56","Misalignment",[47,100,148,286],(157,108,426,331))]
byid={r["case_id"]:r for r in cases}
for i,(ident,caption,indices,box) in enumerate(specs):
    r=byid[ident]
    y=.67-i*.198
    fig.text(.035,y+.114,caption,weight="bold",size=12.5)
    fig.text(.035,y+.078,ident+"   /   "+labels[models.index(r["model"])],color=teal,weight="bold")
    fig.text(.035,y+.042,r["task"]+"\nSeed "+r["train_seed"]+"   Ep "+r["eval_episode"],size=10,color=gray,va="top")
    cap=cv2.VideoCapture(str(ROOT/r["video_path"]))
    for j in range(max(indices)+1):
        ok,frame=cap.read()
        if not ok:
            raise IOError(ident)
        if j in indices:
            ax=fig.add_axes([.202+.197*indices.index(j),y,.188,.163])
            l,t,b,d=box
            ax.imshow(frame[t:d,l:b,::-1])
            ax.axis("off")
            ax.text(.5,-.11,f"{j/float(r['fps']):.3f} s",transform=ax.transAxes,ha="center",size=9)
    cap.release()
save(fig,14,"Cropped frames in chronological order. Labels describe visible outcomes. No causal attribution or full-evaluation prevalence is implied.")
