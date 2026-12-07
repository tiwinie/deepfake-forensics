import cv2, numpy as np, mediapipe as mp

_det = None
def detector():
    global _det
    if _det is None:
        _det = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    return _det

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
    res = detector().process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not res.detections:
        return None
    det = max(res.detections, key=lambda d: d.score[0])
    bb = det.location_data.relative_bounding_box
    cx, cy = (bb.xmin + bb.width / 2) * w, (bb.ymin + bb.height / 2) * h
    side = max(bb.width * w, bb.height * h) * margin
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x1, y1 = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
    face = bgr[y0:y1, x0:x1]
    if face.size == 0:
        return None
    return cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA)