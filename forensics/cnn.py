import cv2, numpy as np, timm, torch
from torch.utils.data import Dataset, DataLoader

def build_model(name, pretrained=True):
    return timm.create_model(name, pretrained=pretrained, num_classes=1)

def mean_std(model):
    c = model.pretrained_cfg
    return np.array(c["mean"], np.float32), np.array(c["std"], np.float32)

class FaceDS(Dataset):
    def __init__(self, df, mean, std, train=False):
        self.p, self.y = df.path.tolist(), df.label.values.astype(np.float32)
        self.mean, self.std, self.train = mean, std, train
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.p[i]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
        if self.train:                                   # light aug only: no blur / resize
            if np.random.rand() < .5: img = img[:, ::-1]
            img = np.clip(img * np.random.uniform(.85, 1.15), 0, 1)
        x = (img - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), self.y[i]

@torch.no_grad()
def predict(model, df, device, bs=64):
    model.eval().to(device)
    dl = DataLoader(FaceDS(df, *mean_std(model)), batch_size=bs, num_workers=2)
    return np.concatenate([torch.sigmoid(model(x.to(device))).squeeze(1).cpu().numpy() for x, _ in dl])

def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    m = build_model(ck["name"], pretrained=False); m.load_state_dict(ck["state"]); return m.to(device).eval()