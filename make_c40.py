import subprocess, cv2, pandas as pd
from pathlib import Path
from forensics.faces import sample_frames, crop_face

ROOT = Path("/kaggle/input/datasets/xdxd003/ff-c23/FaceForensics++_C23")
OUT = Path("/kaggle/working/c40")
(OUT / "videos").mkdir(parents=True, exist_ok=True)
(OUT / "crops").mkdir(exist_ok=True)

man = pd.read_csv("/kaggle/working/processed/manifest.csv")
ff = man[(man.dataset == "ffpp") & (man.split == "test") & (man.comp == "c23")]

rows = []
for _, v in ff.drop_duplicates("video").iterrows():
    src = ROOT / ("original" if v.label == 0 else v.method) / f"{v.video}.mp4"
    name = f"{v.method}_{v.video}"
    dst = OUT / "videos" / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                    "-c:v", "libx264", "-crf", "40", "-an", str(dst)], check=True)
    for idx, fr in sample_frames(dst, 8):
        face = crop_face(fr)
        if face is None:
            continue
        p = OUT / "crops" / f"{name}_{idx:05d}.png"
        cv2.imwrite(str(p), face)
        rows.append(dict(path=str(p), label=v.label, method=v.method, video=v.video,
                         split="test", comp="c40", dataset="ffpp"))

pd.concat([man, pd.DataFrame(rows)]).to_csv("/kaggle/working/processed/manifest_c40.csv", index=False)
print(pd.DataFrame(rows).groupby("method").size())