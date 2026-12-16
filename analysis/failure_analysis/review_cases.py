"""Versioned visual notes. Never apply these annotations to another sample."""
import hashlib
from collections import Counter
from extract_frames import OUT, ROOT, TASKS, MODELS, read, write, cv2, np

TYPES = ["Failure to Reach","Grasp Failure","Object Dropped","Incorrect Direction",
         "Misalignment","Oscillation","Incomplete Manipulation","Other / Uncertain"]
# Zero denotes an unresolved boundary, not a diagnosis. Frames are zero-based.
NOTES = {
1:(3,32,63,"夾爪帶動錘頭上升並向右移動，紅柄脫離後錘頭回落至桌面。"),
2:(3,32,63,"錘頭與夾爪一起上移，接著柄端滑離，錘頭落回桌上。"),
3:(3,32,63,"夾柄後錘頭升高並移向釘子，夾爪上移時錘子回落。"),
4:(0,25,58,"錘頭有小幅位移，夾爪離開。難辨是拖移或曾離桌。"),
5:(2,25,58,"指尖在柄端附近閉合後離去，錘子留在原處。"),
8:(3,25,58,"紅柄與錘頭隨夾爪升高，隨後錘頭回落，指尖與柄分離。"),
9:(3,25,58,"錘頭短暫抬升，隨後回落，夾爪空手移走。"),
10:(0,25,58,"指尖與紅柄短暫重疊，錘頭僅小幅移位，無法判定是否提起。"),
11:(2,25,58,"夾爪在柄端閉合後空手上移，錘頭未隨之移走。"),
12:(0,25,58,"柄端移動後與指尖分離，側視投影不足以確認離桌。"),
15:(2,30,60,"夾爪在藍塊旁收攏後空手升向層架，藍塊仍在桌面。"),
16:(0,34,54,"藍塊移動幅度很小，指尖遮擋接觸點，難分抓空或短暫抬起。"),
17:(3,34,58,"藍塊隨指尖上升，隨後分離下落，夾爪獨自往層架移動。"),
18:(3,34,58,"藍塊升至桌面上方後向下脫離，落點偏離起始位置。"),
19:(2,30,60,"指尖在藍塊附近收合，未帶起藍塊就往層架上升。"),
22:(2,20,60,"夾爪在方塊旁合攏後離開，藍塊留在桌上。"),
23:(2,30,60,"指尖收攏後空手上移，藍塊未隨行，後段又返回桌面。"),
24:(2,30,60,"指尖包圍藍塊後空手上升，藍塊仍留在下方。"),
25:(0,34,54,"藍塊與指尖短暫同步移動後分離，難辨推移或掉落。"),
26:(2,30,60,"夾爪靠近藍塊後移開，未將藍塊帶往層架。"),
29:(2,240,285,"夾爪長時間留在紅盒內，移向藍盒外時綠塊仍留在紅盒。"),
30:(2,350,465,"夾爪在綠塊旁停留後空手越過盒邊，綠塊仍在紅盒。"),
31:(0,330,499,"夾爪帶綠塊越過藍盒後返回邊緣，結尾遮擋，無法區分放置偏差或未完成。"),
34:(2,72,136,"指尖在紅盒中靠近綠塊，空手到藍盒，綠塊未離開紅盒。"),
35:(2,60,125,"夾爪閉合上升時綠塊仍在紅盒，隨後空手移向藍盒。"),
36:(2,72,122,"指尖移動時綠塊在紅盒內翻動，未被帶出。"),
37:(2,55,95,"指尖在綠塊旁收合後移向藍盒，綠塊停留在紅盒。"),
38:(2,60,108,"夾爪離開紅盒並移向藍盒，綠塊仍在原盒。"),
41:(7,45,115,"門板轉開一段後停住，指尖離開把手，門仍未達評估成功。"),
42:(7,45,115,"門板朝外旋轉，夾爪與把手分離後門板角度大致不變。"),
43:(7,45,115,"門板部分打開，夾爪往綠點附近移動，門把留在後方。"),
44:(7,45,115,"門板開始轉動後停住，指尖繼續往左移，未再帶動把手。"),
45:(7,45,115,"門部分開啟，指尖離開把手後仍繼續移動。"),
48:(7,45,115,"門板只轉開一段，指尖與把手距離拉大。"),
49:(7,45,115,"門板明顯旋轉，但後段維持原角度且評估未成功。"),
50:(7,45,115,"門板轉動後停止，夾爪離開把手向左上移動。"),
53:(5,85,160,"環件移到柱頂附近，隨後偏到柱側，環孔未保持在柱心。"),
56:(5,95,210,"環件斜抵紅柱，接著在柱側翻轉，最後平落於柱旁。"),
57:(0,95,160,"畫面中柱與環孔重疊，放手後環件仍斜立。單視角無法判定套入深度。"),
58:(5,95,160,"環孔移近紅柱後往側方偏移，環件被帶離柱心。"),
59:(5,95,190,"環件在柱頂斜立，孔與柱身錯開，未見平順套下。"),
60:(5,95,190,"環件在接近柱頂後傾斜，夾爪將其帶向柱側。")
}
CONTROLS = ["紅柄隨夾爪移動，錘頭靠近釘子。","藍塊隨夾爪升高並移至層架。",
            "綠塊由紅盒移向藍盒內。","夾爪帶動把手，門板轉開。","夾爪帶起環件並移至紅柱上方。"]
HYP = {2:"可能是夾取位置或閉合時機偏差，需接觸資料驗證。",
       3:"可能未能持續夾持，無法從影像判斷夾力。",
       5:"可能是環件姿態或橫向偏差，需三維位姿驗證。",
       7:"可能未持續帶動把手，需門角度及成功閾值驗證。"}


def annotate():
    sample = read(OUT/"sample.csv")
    # Git may check out the same CSV with LF or CRLF line endings.
    content = (OUT/"sample.csv").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != "e665cf127f686da1913681380ff31ec412af0ab653a3f95d42a9d5ebcbfd7e55":
        raise ValueError("Re-review changed sample")
    assert {int(r["case_id"][1:]) for r in sample if r["success"]=="0"}==set(NOTES)
    for r in sample:
        i=int(r["case_id"][1:])
        fps=float(r["fps"])
        if i in NOTES:
            k,start,end,note=NOTES[i]
            status="confirmed" if k else "needs_review"
            window=f"{start/fps:.3f}-{end/fps:.3f}"
            category=TYPES[k-1] if k else ""
        else:
            note=CONTROLS[TASKS.index(r["task"])]
            status="success_control"
            category=window=""
            k=None
        r.update(review_status=status,primary_failure=category,
                 observed_zh=note,hypothesis_zh=HYP.get(k,""),event_seconds=window,
                 human_review_required=int(status=="needs_review"),
                 timeout="unknown" if k is not None else "not_applicable",
                 reached_500_frames=int(int(r["frames"])==500))
    write("failure_cases.csv",sample,list(sample[0]))
    return sample


def summarize(cases):
    result=[]
    for model in MODELS+["all"]:
        for task in TASKS+["all"]:
            group=[r for r in cases if model in ("all",r["model"]) and task in ("all",r["task"])]
            c=Counter(r["primary_failure"] for r in group if r["review_status"]=="confirmed")
            n=sum(c.values())
            pending=sum(r["review_status"]=="needs_review" for r in group)
            for t in TYPES:
                result.append(dict(model=model,task=task,videos_reviewed=len(group),
                    success_controls=len(group)-n-pending,failures_reviewed=n+pending,
                    needs_review=pending,confirmed_failures=n,failure_type=t,count=c[t],
                    percent_confirmed=round(100*c[t]/n,4) if n else ""))
    write("failure_case_summary.csv",result,list(result[0]))


def detail(r):
    # Supplement the overview with 12 frames spanning the visually reviewed event.
    n=int(r["case_id"][1:])
    _,a,b,_=NOTES[n]
    indices=set(np.linspace(a,b,12).round().astype(int))
    cap=cv2.VideoCapture(str(ROOT/r["video_path"]))
    tiles=[]
    for j in range(b+1):
        ok,frame=cap.read()
        assert ok
        if j in indices:
            tile=cv2.resize(frame,(320,320),interpolation=cv2.INTER_AREA)
            tile=cv2.copyMakeBorder(tile,0,30,0,0,cv2.BORDER_CONSTANT,value=(56,36,18))
            cv2.putText(tile,f"{r['case_id']}   {j/float(r['fps']):.3f}s   f{j}",(10,341),0,.55,(255,255,255),1,cv2.LINE_AA)
            tiles.append(tile)
    cap.release()
    out=OUT/"contact_sheets"/(r["case_id"]+"_detail.jpg")
    assert cv2.imwrite(str(out),np.vstack([np.hstack(tiles[j:j+4]) for j in (0,4,8)]))


if __name__=="__main__":
    cases=annotate()
    summarize(cases)
    for r in cases:
        if r["success"]=="0":
            detail(r)
