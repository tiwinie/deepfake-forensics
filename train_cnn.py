import argparse, torch, pandas as pd
from torch.utils.data import DataLoader
from forensics.cnn import build_model, mean_std, FaceDS, predict
from forensics.metrics import aucs

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="data/processed/manifest.csv")
ap.add_argument("--model", default="efficientnet_b0")      # then: legacy_xception
ap.add_argument("--comp", default="c23")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
df = pd.read_csv(a.manifest); df = df[(df.dataset == "ffpp") & (df.comp == a.comp)]
tr, va = df[df.split == "train"], df[df.split == "val"].copy()
model = build_model(a.model).to(dev)
mean, std = mean_std(model)
dl = DataLoader(FaceDS(tr, mean, std, train=True), batch_size=a.bs, shuffle=True, num_workers=2, drop_last=True)
pw = torch.tensor((tr.label == 0).sum() / (tr.label == 1).sum(), dtype=torch.float32, device=dev)  # class balance
lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

best = -1
for ep in range(a.epochs):
    model.train()
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        loss = lossf(model(x).squeeze(1), y)
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
    va["score"] = predict(model, va, dev)
    m = aucs(va); print(f"epoch {ep}: loss {loss.item():.3f} val frame AUC {m['frame_auc']:.3f} video AUC {m['video_auc']:.3f}")
    if m["frame_auc"] > best:                                   # checkpoint by VAL AUC
        best = m["frame_auc"]
        torch.save({"name": a.model, "state": model.state_dict()}, f"{a.model}_{a.comp}.pt")
print("best val AUC", best)