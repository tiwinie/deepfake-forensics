import argparse, joblib, numpy as np, pandas as pd, torch
from forensics.metrics import aucs

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="data/processed/manifest.csv")
ap.add_argument("--model", required=True)          # .pt (CNN) or .joblib (classical)
ap.add_argument("--out", default="results/eval.csv")
a = ap.parse_args()

df = pd.read_csv(a.manifest); df = df[df.split == "test"].reset_index(drop=True)
if a.model.endswith(".pt"):
    from forensics.cnn import load_model, predict
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df["score"] = predict(load_model(a.model, dev), df, dev)
else:
    from forensics.features import feature_matrix
    df["score"] = joblib.load(a.model).predict_proba(feature_matrix(df.path.tolist()))[:, 1]

rows = []
for (ds, comp), g in df.groupby(["dataset", "comp"]):
    methods = sorted(g[g.label == 1].method.unique())
    for m in methods + ["ALL"]:
        sub = g if m == "ALL" else g[(g.label == 0) | (g.method == m)]
        rows.append(dict(model=a.model, dataset=ds, comp=comp, fake_method=m, **aucs(sub)))
res = pd.DataFrame(rows)
import os; os.makedirs("results", exist_ok=True); res.to_csv(a.out, index=False)
print(res.round(3).to_string(index=False))