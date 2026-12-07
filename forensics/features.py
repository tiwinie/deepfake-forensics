import cv2, numpy as np
from scipy.stats import kurtosis, skew
from skimage.restoration import denoise_wavelet
from joblib import Parallel, delayed

def gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.

def spn_residual(bgr):
    g = gray(bgr)
    den = denoise_wavelet(g, wavelet="db4", mode="soft", method="BayesShrink", rescale_sigma=True)
    return (g - den).astype(np.float32)

def edge_map(bgr):
    return cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 50, 150)

def power_spectrum(g):
    g = g - g.mean()
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2)

def radial_profile(ps, bins=8):
    h, w = ps.shape
    yy, xx = np.indices(ps.shape)
    r = np.hypot(yy - h / 2, xx - w / 2)
    edges = np.linspace(0, min(h, w) / 2, bins + 1)
    return np.array([ps[(r >= edges[i]) & (r < edges[i + 1])].mean() for i in range(bins)])

def spn_anomaly_map(bgr, block=16):
    r = spn_residual(bgr); h, w = r.shape
    hb, wb = h // block, w // block
    v = r[:hb*block, :wb*block].reshape(hb, block, wb, block).std(axis=(1, 3))
    med = np.median(v); mad = np.median(np.abs(v - med)) + 1e-8
    z = np.abs(v - med) / (1.4826 * mad)
    return cv2.resize(z, (w, h), interpolation=cv2.INTER_CUBIC)

REGIONS = {"full": (0, 1, 0, 1), "top": (0, .5, 0, 1), "bottom": (.5, 1, 0, 1),
           "left": (0, 1, 0, .5), "right": (0, 1, .5, 1)}
_PER = ["spn_std", "spn_kurt", "spn_skew", "spn_mabs", "edge_dens"] + [f"fft{i}" for i in range(8)]
FEATURE_NAMES = [f"{r}_{n}" for r in REGIONS for n in _PER]      # 5 x 13 = 65

def feature_vector(bgr):
    res, ed, g = spn_residual(bgr), edge_map(bgr), gray(bgr)
    h, w = g.shape
    f = []
    for (y0, y1, x0, x1) in REGIONS.values():
        sl = (slice(int(y0*h), int(y1*h)), slice(int(x0*w), int(x1*w)))
        r = res[sl]
        f += [r.std(), kurtosis(r, axis=None), skew(r, axis=None), np.abs(r).mean(), (ed[sl] > 0).mean()]
        f += list(radial_profile(power_spectrum(g[sl])))
    return np.nan_to_num(np.array(f, np.float32))

def feature_matrix(paths, n_jobs=-1):
    return np.stack(Parallel(n_jobs=n_jobs)(delayed(lambda p: feature_vector(cv2.imread(p)))(p) for p in paths))