import cv2, numpy as np, torch, torch.nn.functional as F
from scipy.stats import spearmanr

def gradcam(model, x):
    """x: 1x3xHxW normalized tensor. Returns (cam in [0,1] HxW, fake probability)."""
    model.eval()
    fm = model.forward_features(x)
    fm.retain_grad()
    logit = model.forward_head(fm)[:, 0]
    model.zero_grad()
    logit.sum().backward()
    w = fm.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * fm).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), torch.sigmoid(logit).item()

def overlay(rgb, heat, alpha=.45):
    h = cv2.applyColorMap((255 * heat / (heat.max() + 1e-8)).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (alpha * h + (1 - alpha) * rgb).astype(np.uint8)

def agreement(cam, anomaly, block=16):
    """Spearman correlation between Grad-CAM and the SPN anomaly map at block resolution."""
    a = cv2.resize(anomaly, (cam.shape[1] // block, cam.shape[0] // block), interpolation=cv2.INTER_AREA)
    c = cv2.resize(cam, a.shape[::-1], interpolation=cv2.INTER_AREA)
    return spearmanr(a.ravel(), c.ravel())[0]