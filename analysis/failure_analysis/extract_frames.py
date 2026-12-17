"""Run with the project Python. All video files are read-only inputs."""
from pathlib import Path
import csv
import json
import random
import re
from collections import Counter
import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DRIVE = ROOT / "course_ml_drive"
BASE = DRIVE / "01_videos"
RESULTS = ROOT / "results"
SHEETS = OUT / "contact_sheets"
TASKS = [x+"-v3" for x in ("hammer","shelf-place","bin-picking","door-open","assembly")]
MODELS = ["act","smolvla","xvla"]
FIELDS = "model task n_demos train_seed eval_episode evaluation_stage video_path duration success match_status reason config_model reset_seed_index source_json json_video_path fps frames".split()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows, fields):
    with (OUT/name).open("w", encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def inventory():
    idx = read(BASE/"index.csv")
    by_path = {r["video_path"]:r for r in idx}
    counts = Counter(r["video_path"] for r in idx)
    ref = {}
    for folder,stage in [("eval_raw","R_pre_fix"),("eval_raw_s1","S1_pre_fix"),
                         ("eval_raw_s4","S4_pre_fix"),("eval_raw_s5","S5_fixed")]:
        for path in sorted((RESULTS/folder).glob("*.json")):
            for g in json.loads(path.read_text(encoding="utf8"))["per_task"]:
                ref[path.stem,g["task_group"]] = (stage,path,g["metrics"])
    runs = {(r["model"],r["n_demos"],r["train_seed"],r["task"]):r
            for r in read(RESULTS/"S5_runs.csv") if "_long_" not in r["model"]}
    for p in sorted(DRIVE.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".mp4",".avi",".mov",".mkv",".webm"}:
            continue
        row = dict.fromkeys(FIELDS,"")
        row.update(video_path=p.relative_to(ROOT).as_posix(),match_status="unmatched")
        cap = cv2.VideoCapture(str(p))
        fps, frames = cap.get(cv2.CAP_PROP_FPS),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        row.update(fps=fps,frames=frames,duration=round(frames/fps,6) if fps else "")
        try:
            key = p.relative_to(BASE).as_posix()
            if counts[key]!=1:
                raise ValueError("missing or ambiguous index record")
            x = by_path[key]
            m,n,s,t = (x[k] for k in ("model","n_demos","train_seed","task"))
            config = f"{m}_n{n}_s{s}"
            stage,src,d = ref[config,t]
            row.update(model=m.split("_")[0],config_model=m,n_demos=n,train_seed=s,
                       task=t,evaluation_stage=stage,source_json=src.relative_to(ROOT).as_posix())
            i = int(x["episode"])-1
            if not 0 <= i < min(len(d["successes"]),len(d["video_paths"])):
                raise ValueError("episode missing in video_paths or successes")
            vp = d["video_paths"][i]
            ok = int(d["successes"][i])
            label = "success" if ok else "fail"
            if not (vp.endswith(f"/{config}/eval/videos/{t}_0/eval_episode_{i}.mp4")
                    and key == f"{config}/{t}/ep{i+1:02d}_{label}.mp4"
                    and int(x["success"])==ok and int(x["reset_seed"])==1000+i):
                raise ValueError("export/JSON mismatch")
            if stage=="S5_fixed":
                a = runs[m,n,s,t]
                if (sum(d["successes"]),len(d["successes"]))!=(int(a["n_success"]),int(a["n_episodes"])):
                    raise ValueError("S5 total mismatch")
            if fps<=0 or frames<=0:
                raise ValueError("invalid metadata")
            row.update(match_status="matched",success=ok,eval_episode=i+1,
                       json_video_path=vp,reset_seed_index=x["reset_seed"])
        except (ValueError,KeyError) as exc:
            row["reason"]=str(exc)
        yield row


def sample(rows):
    rng = random.Random(42)
    for task in TASKS:
        for model in MODELS:
            for ok,limit in [(0,5),(1,2)]:
                pool = sorted((r for r in rows if r["match_status"]=="matched"
                               and r["evaluation_stage"]=="S5_fixed" and r["n_demos"]=="50"
                               and r["model"]==model and r["task"]==task and r["success"]==ok),
                              key=lambda r:r["video_path"])
                yield from rng.sample(pool,min(limit,len(pool)))


def sheet(r, ident):
    cap = cv2.VideoCapture(str(ROOT/r["video_path"]))
    frames, scores = [], []
    prev = None
    while True:
        ok,frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame[100:410,100:465],(100,85),interpolation=cv2.INTER_AREA)
        scores.append(0 if prev is None else cv2.absdiff(small,prev).mean())
        prev = small
        frames.append(frame)
    cap.release()
    n = len(frames)
    if n!=r["frames"] or n<16:
        raise ValueError((ident,n,r["frames"]))
    chosen = set(np.linspace(0,n-1,12).round().astype(int))
    chosen.add(n//2)
    for gap in [max(2,n//60),1]:
        for i in np.argsort(-np.array(scores),kind="stable"):
            if len(chosen)>=16:
                break
            if min(abs(i-j) for j in chosen)>=gap:
                chosen.add(int(i))
    canvas = np.full((4*348+46,1280,3),(56,36,18),np.uint8)
    title = f"{ident}    {r['model']}    {r['task']}    S5   N=50   seed {r['train_seed']}   ep {r['eval_episode']}   " + ("SUCCESS" if r["success"] else "FAIL")
    cv2.putText(canvas,title,(12,31),cv2.FONT_HERSHEY_SIMPLEX,.78,(255,255,255),2,cv2.LINE_AA)
    for k,i in enumerate(sorted(chosen)):
        x,y=k%4*320,46+k//4*348
        canvas[y:y+320,x:x+320]=cv2.resize(frames[i],(320,320),interpolation=cv2.INTER_AREA)
        cv2.putText(canvas,f"{i/r['fps']:.3f} s    frame {i}",(x+8,y+341),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,244,249),1,cv2.LINE_AA)
    name = f"{ident}.jpg"
    if not cv2.imwrite(str(SHEETS/name),canvas,[cv2.IMWRITE_JPEG_QUALITY,94]):
        raise OSError(name)
    return dict(case_id=ident,**r,contact_sheet="contact_sheets/"+name,
                frame_indices=" ".join(map(str,sorted(chosen))))


if __name__=="__main__":
    SHEETS.mkdir(exist_ok=True)
    rows=list(inventory())
    write("video_inventory.csv",rows,FIELDS)
    write("unmatched_videos.csv",[r for r in rows if r["match_status"]!="matched"],FIELDS)
    print(Counter((r["evaluation_stage"],r["match_status"]) for r in rows),flush=True)
    cases=[sheet(r,f"C{i:02d}") for i,r in enumerate(sample(rows),1)]
    write("sample.csv",cases,["case_id",*FIELDS,"contact_sheet","frame_indices"])
    print(len(cases),Counter((r["task"],r["model"],r["success"]) for r in cases))
