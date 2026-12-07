import cv2, numpy as np

_casc = None
def detector():
    global _casc
    if _casc is None:
        _casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _casc

def sample_frames(video_path, n=10):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return []
    out = []
    for i in np.linspace(0, total - 1, n + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append((int(i), f))
    cap.release()
    return out

def crop_face(bgr, size=224, margin=1.3):
    h, w = bgr.shape[:2]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dets = detector().detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(dets) == 0:
        return None
    x, y, fw, fh = max(dets, key=lambda d: d[2] * d[3])
    cx, cy = x + fw / 2, y + fh / 2
    side = max(fw, fh) * margin
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x1, y1 = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
    face = bgr[y0:y1, x0:x1]
    if face.size == 0:
        return None
    return cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA)