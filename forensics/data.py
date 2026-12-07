import hashlib, json
from pathlib import Path

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]

def load_official_splits(d):
    """d contains train.json/val.json/test.json from the FF++ repo (lists of [idA, idB])."""
    out = {}
    for s in ["train", "val", "test"]:
        for a, b in json.load(open(Path(d) / f"{s}.json")):
            out[a] = out[b] = s
    return out

def split_of(vid_id, official=None):
    if official and vid_id in official:
        return official[vid_id]
    h = int(hashlib.md5(f"ffpp{vid_id}".encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"

def list_ffpp(root, comp="c23", official=None):
    """Flat layout: root/original/*.mp4 and root/<Method>/*.mp4 (single compression level)."""
    root, rows = Path(root), []
    for p in sorted((root / "original").glob("*.mp4")):
        rows.append(dict(video_path=str(p), label=0, method="real", video=p.stem,
                         split=split_of(p.stem, official), comp=comp, dataset="ffpp"))
    for m in METHODS:
        for p in sorted((root / m).glob("*.mp4")):
            a, b = p.stem.split("_")
            sa, sb = split_of(a, official), split_of(b, official)
            if sa != sb:   # only happens with the hash fallback: drop pairs that straddle splits
                continue
            rows.append(dict(video_path=str(p), label=1, method=m, video=p.stem,
                             split=sa, comp=comp, dataset="ffpp"))
    return rows

def list_celebdf(root):
    root, rows = Path(root), []
    test_list = root / "List_of_testing_videos.txt"
    allowed = None
    if test_list.exists():
        allowed = {l.split()[1] for l in test_list.read_text().splitlines() if l.strip()}
    for folder, label, method in [("Celeb-real", 0, "real"), ("YouTube-real", 0, "real"),
                                  ("Celeb-synthesis", 1, "CelebDF")]:
        for p in sorted((root / folder).glob("*.mp4")):
            if allowed is not None and f"{folder}/{p.name}" not in allowed:
                continue
            rows.append(dict(video_path=str(p), label=label, method=method, video=f"{folder}_{p.stem}",
                             split="test", comp="orig", dataset="celebdf"))
    return rows