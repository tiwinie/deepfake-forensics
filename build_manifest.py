import argparse, random
from pathlib import Path
import cv2, pandas as pd
from tqdm import tqdm
from forensics.data import list_ffpp, list_celebdf, load_official_splits
from forensics.faces import sample_frames, crop_face

ap = argparse.ArgumentParser()
ap.add_argument("--ffpp_root", default="data/FaceForensics++")
ap.add_argument("--celebdf_root", default=None)
ap.add_argument("--splits_dir", default=None, help="folder with FF++ train/val/test.json")
ap.add_argument("--comps", nargs="+", default=["c23"])
ap.add_argument("--max_videos", type=int, default=None, help="per method per split")
ap.add_argument("--frames", type=int, default=10)
ap.add_argument("--out_dir", default="data/processed")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
random.seed(a.seed)
out = Path(a.out_dir)

official = load_official_splits(a.splits_dir) if a.splits_dir else None
base = list_ffpp(a.ffpp_root, a.comps[0], official)
if a.max_videos:
    keep = []
    for key in sorted({(r["method"], r["split"]) for r in base}):
        grp = [r for r in base if (r["method"], r["split"]) == key]
        keep += random.sample(grp, min(a.max_videos, len(grp)))
    base = keep
rows = []
for c in a.comps:
    for r in base:
        rows.append({**r, "comp": c, "video_path": r["video_path"].replace(f"/{a.comps[0]}/", f"/{c}/")})
if a.celebdf_root:
    cd = list_celebdf(a.celebdf_root)
    if a.max_videos:
        cd = [r for m in {r["method"] for r in cd} for r in random.sample([x for x in cd if x["method"] == m], min(a.max_videos, sum(x["method"] == m for x in cd)))]
    rows += cd

manifest = []
for r in tqdm(rows):
    d = out / "crops" / r["dataset"] / r["comp"] / r["method"]
    d.mkdir(parents=True, exist_ok=True)
    for idx, frame in sample_frames(r["video_path"], a.frames):
        face = crop_face(frame)
        if face is None:
            continue
        p = d / f"{r['video']}_{idx:05d}.png"      # PNG: JPEG would add its own compression noise
        cv2.imwrite(str(p), face)
        manifest.append(dict(path=str(p), label=r["label"], method=r["method"], video=r["video"],
                             split=r["split"], comp=r["comp"], dataset=r["dataset"]))
df = pd.DataFrame(manifest)
df.to_csv(out / "manifest.csv", index=False)
print(df.groupby(["dataset", "comp", "split", "method"]).size())