import argparse, joblib, numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from forensics.features import feature_matrix, FEATURE_NAMES
from forensics.metrics import aucs

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="data/processed/manifest.csv")
ap.add_argument("--comp", default="c23")
a = ap.parse_args()

df = pd.read_csv(a.manifest)
df = df[(df.dataset == "ffpp") & (df.comp == a.comp)].reset_index(drop=True)
X = feature_matrix(df.path.tolist())
np.save(f"data/processed/feats_{a.comp}.npy", X)
tr, va, te = (df.split == s for s in ["train", "val", "test"])
y = df.label.values

def score(m, mask):
    d = df[mask].copy(); d["score"] = m.predict_proba(X[mask])[:, 1]; return aucs(d)

best = {}
for name, mk in {
    **{f"svm_C{C}": (lambda C=C: make_pipeline(StandardScaler(), SVC(C=C, probability=True, class_weight="balanced")))
       for C in [0.1, 1, 10]},
    "rf": lambda: RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0),
}.items():
    m = mk().fit(X[tr], y[tr])
    v = score(m, va)["frame_auc"]               # select on VAL only
    kind = "svm" if name.startswith("svm") else "rf"
    if kind not in best or v > best[kind][0]:
        best[kind] = (v, name, m)

for kind, (v, name, m) in best.items():
    t = score(m, te)
    print(f"{kind} ({name}): val frame AUC {v:.3f} | test frame AUC {t['frame_auc']:.3f} video AUC {t['video_auc']:.3f}")
    joblib.dump(m, f"classical_{kind}_{a.comp}.joblib")

rf = best["rf"][2]
imp = pd.Series(rf.feature_importances_, FEATURE_NAMES).sort_values(ascending=False)
print("\nTop 15 RF feature importances:\n", imp.head(15))