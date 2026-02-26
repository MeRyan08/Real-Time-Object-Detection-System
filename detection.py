import cv2, os, threading
from ultralytics import YOLO
MODEL="yolov8n.pt"
CONF=0.25
TARGETS=[]
RUNNING=False
THREAD=None
model=YOLO(MODEL)
def yolo_detect(frame):
    results=model(frame,verbose=False)[0]
    detections=[]
    for b in results.boxes:
        conf=float(b.conf[0])
        if conf<CONF: continue
        label=model.names[int(b.cls[0])].lower()
        if TARGETS and label not in TARGETS: continue
        x1,y1,x2,y2=map(int,b.xyxy[0])
        detections.append((label,conf,(x1,y1,x2,y2)))
    return detections
def _show_image_thread(img,title):
    cv2.namedWindow(title,cv2.WINDOW_NORMAL)
    cv2.imshow(title,img)
    while True:
        if cv2.waitKey(100)!=-1: break
    try: cv2.destroyWindow(title)
    except: pass

def analyze_image(path):
    if not os.path.exists(path):
        print("Image not found:",path); return []
    img=cv2.imread(path)
    if img is None:
        print("Could not open:",path); return []
    preds=model(img,stream=False,verbose=False)
    found=[]
    for r in preds:
        for b in r.boxes:
            if float(b.conf[0])>=CONF:
                lab=model.names[int(b.cls[0])].lower()
                if lab not in found: found.append(lab)
    print("Image contains:",found)
    annotated=img.copy()
    for label,conf,(x1,y1,x2,y2) in yolo_detect(img):
        cv2.rectangle(annotated,(x1,y1),(x2,y2),(255,0,0),2)
        cv2.putText(annotated,f"{label} {conf*100:.1f}%",(x1,max(20,y1-8)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)
    t=threading.Thread(target=_show_image_thread,args=(annotated,f"Image - {os.path.basename(path)}"),daemon=True)
    t.start()
    return found
def realtime_loop():
    global RUNNING
    cap=cv2.VideoCapture(0)
    cap.set(3,1280); cap.set(4,720)
    print("Real-time running — press Q in video window to stop.")
    while RUNNING:
        ret,frame=cap.read()
        if not ret: break
        frame=cv2.flip(frame,1)
        boxes=yolo_detect(frame)
        for label,conf,(x1,y1,x2,y2) in boxes:
            cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)
            cv2.putText(frame,f"{label} {conf*100:.1f}%",(x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,0),2)
        cv2.imshow("YOLO Live",frame)
        if cv2.waitKey(1)&0xFF==ord('q'):
            RUNNING=False; break
    cap.release(); cv2.destroyAllWindows(); print("Real-time stopped.")
def start_realtime():
    global RUNNING,THREAD
    if RUNNING:
        print("Already running."); return
    RUNNING=True
    THREAD=threading.Thread(target=realtime_loop,daemon=True)
    THREAD.start()
print("Commands: image <path> | detect a,b,c | start | stop | exit")
while True:
    cmd=input("> ").strip()
    if cmd=="exit":
        RUNNING=False; break
    if cmd.startswith("image"):
        path=cmd[len("image"):].strip().strip('"').strip("'")
        if not path: print("Usage: image <path>"); continue
        TARGETS=analyze_image(path); print("Live targets set to:",TARGETS); continue
    if cmd.startswith("detect"):
        raw=cmd[len("detect"):].replace(","," ").strip()
        TARGETS=[x.strip().lower() for x in raw.split() if x.strip()]
        print("Targets set to:",TARGETS); continue
    if cmd=="start":
        start_realtime(); continue
    if cmd=="stop":
        RUNNING=False; print("Stopping…"); continue
    print("Unknown command.")