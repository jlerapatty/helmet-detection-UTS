# stable_dual_helmet_v3.py
import cv2, time, numpy as np
from ultralytics import YOLO

# ========== KONFIG ==========
PERSON_MODEL = "yolov8n.pt"
HELMET_WEIGHTS = r"C:\Users\natha\runs\detect\helmet_yolov8n32\weights\best.pt"

CAM_INDEX = 0
PERSON_CONF = 0.5
HELMET_CONF = 0.5
HEAD_FRAC = 0.35
IOU_TRACK_THRESH = 0.5

EMA_ALPHA = 0.15
WITH_ENTER = 0.70
WITH_EXIT  = 0.45
DEBOUNCE_FRAMES = 8
STABLE_TIMEOUT = 1.0

# ========== FUNGSI UTIL ==========
def iou(a,b):
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    ix1,iy1=max(ax1,bx1),max(ay1,by1)
    ix2,iy2=min(ax2,bx2),min(ay2,by2)
    iw,ih=max(0,ix2-ix1),max(0,iy2-iy1)
    inter=iw*ih
    if inter<=0:return 0
    area_a=(ax2-ax1)*(ay2-ay1); area_b=(bx2-bx1)*(by2-by1)
    return inter/(area_a+area_b-inter+1e-6)

def match_tracks(prev_tracks, detections, iou_thresh):
    pairs=[]
    for tid,t in prev_tracks.items():
        tb=t["bbox"]
        for j,db in enumerate(detections):
            pairs.append((iou(tb,db),tid,j))
    pairs.sort(reverse=True,key=lambda x:x[0])
    used_id,used_det=set(),set(); matches=[]
    for ov,tid,j in pairs:
        if ov<iou_thresh:continue
        if tid in used_id or j in used_det:continue
        matches.append((tid,j)); used_id.add(tid); used_det.add(j)
    unmatched=[j for j in range(len(detections)) if j not in used_det]
    return matches,unmatched

# ========== MAIN ==========
def main():
    person_model=YOLO(PERSON_MODEL)
    helmet_model=YOLO(HELMET_WEIGHTS)

    cap=cv2.VideoCapture(CAM_INDEX,cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    if not cap.isOpened():
        raise RuntimeError("Webcam gagal dibuka")

    tracks={}; next_id=1
    fps_t0,time_counter,fps=time.time(),0,0

    while True:
        ok,frame=cap.read()
        if not ok:break
        H,W=frame.shape[:2]

        # Deteksi orang
        pres=person_model(frame,conf=PERSON_CONF,verbose=False)[0]
        persons=[tuple(map(int,b.xyxy[0])) for b in pres.boxes if pres.names[int(b.cls[0])]=="person"]

        # Deteksi helm
        hres=helmet_model(frame,conf=HELMET_CONF,verbose=False)[0]
        helmets=[tuple(map(int,b.xyxy[0]))+(float(b.conf[0]),) for b in hres.boxes or []]

        # Tracking orang antar frame
        prev={tid:{"bbox":t["bbox"]} for tid,t in tracks.items()}
        matches,unmatched=match_tracks(prev,persons,IOU_TRACK_THRESH)

        new_tracks={}
        for tid,j in matches:
            new_tracks[tid]=tracks[tid]; new_tracks[tid]["bbox"]=persons[j]
        for j in unmatched:
            new_tracks[next_id]={"bbox":persons[j],"ema":0.5,"stable":"unknown","pending":None,"since":0,"last_change":time.time()}
            next_id+=1

        # Evaluasi tiap orang
        for tid,t in new_tracks.items():
            x1,y1,x2,y2=t["bbox"]; head_y2=int(y1+HEAD_FRAC*(y2-y1))
            head_roi=(x1,y1,x2,head_y2)

            overlaps=[conf for (hx1,hy1,hx2,hy2,conf) in helmets if iou(head_roi,(hx1,hy1,hx2,hy2))>0.1]
            with_prob=np.mean(overlaps) if overlaps else 0.05

            ema_prev=t["ema"]; ema_now=EMA_ALPHA*with_prob+(1-EMA_ALPHA)*ema_prev
            t["ema"]=ema_now

            # AUTO fallback biar ga unknown terus
            if ema_now>0.55 and t["stable"]=="unknown":
                t["stable"]="with"
            elif ema_now<=0.45 and t["stable"]=="unknown":
                t["stable"]="without"

            prev_stable=t["stable"]; desired=prev_stable

            if ema_now>=WITH_ENTER: desired="with"
            elif ema_now<=WITH_EXIT: desired="without"

            if desired!=prev_stable:
                if t.get("pending")==desired:
                    t["since"]+=1
                    if t["since"]>=DEBOUNCE_FRAMES:
                        t["stable"]=desired
                        t["pending"]=None
                        t["since"]=0
                        t["last_change"]=time.time()
                else:
                    t["pending"]=desired; t["since"]=1
            else:
                t["pending"]=None; t["since"]=0

            if time.time()-t["last_change"]<STABLE_TIMEOUT:
                t["stable"]=prev_stable

            new_tracks[tid]=t

        tracks=new_tracks

        # Tampilan
        with_cnt,without_cnt=0,0
        for tid,t in tracks.items():
            x1,y1,x2,y2=t["bbox"]
            stable=t["stable"]; ema=t["ema"]

            color=(128,128,128)
            if stable=="with":color=(0,255,0);with_cnt+=1
            elif stable=="without":color=(0,0,255);without_cnt+=1

            txt=f"ID{tid} {stable.upper()} ({ema:.2f})"
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,txt,(x1,max(20,y1-10)),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

        # FPS info
        time_counter+=1
        if time.time()-fps_t0>=0.5:
            fps=time_counter/(time.time()-fps_t0)
            fps_t0,time_counter=time.time(),0

        info=f"With:{with_cnt}  Without:{without_cnt}  FPS:{fps:.1f}"
        cv2.rectangle(frame,(10,10),(10+330,40),(0,0,0),-1)
        cv2.putText(frame,info,(18,33),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        cv2.imshow("Helmet Detection v3 (Stable)",frame)
        if (cv2.waitKey(1)&0xFF) in (ord('q'),27):break

    cap.release(); cv2.destroyAllWindows()

if __name__=="__main__":
    main()
