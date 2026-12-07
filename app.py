import matplotlib
matplotlib.use("Agg")
import cv2, gradio as gr, matplotlib.pyplot as plt, numpy as np, torch
from forensics.cnn import load_model, mean_std
from forensics.explain import gradcam, overlay
from forensics.faces import crop_face
from forensics.features import spn_anomaly_map, gray, power_spectrum, radial_profile

model = load_model("efficientnet_b0_c23.pt", "cpu")
mean, std = mean_std(model)

def analyze(img_rgb):
    if img_rgb is None:
        return None, None, None, None, None
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    face = crop_face(bgr)
    if face is None:                       # no face found: fall back to the whole image
        face = cv2.resize(bgr, (224, 224))
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(((rgb / 255. - mean) / std).transpose(2, 0, 1)[None].astype(np.float32))
    cam, p = gradcam(model, x)
    an = spn_anomaly_map(face)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(radial_profile(power_spectrum(gray(face)), 32))
    ax.set_title("FFT radial profile"); ax.set_xlabel("frequency bin")
    plt.tight_layout()
    return ({"fake": float(p), "real": float(1 - p)}, rgb,
            overlay(rgb, cam), overlay(rgb, np.clip(an / 6, 0, 1)), fig)

demo = gr.Interface(
    analyze,
    gr.Image(type="numpy", label="Upload a face photo"),
    [gr.Label(label="Fake score (near-chance prototype)"), gr.Image(label="Face crop"),
     gr.Image(label="Grad-CAM"), gr.Image(label="SPN anomaly map"), gr.Plot(label="Spectrum")],
    title="Deepfake forensics demo (research prototype)",
    description="Trained on a small FF++ c23 subset; accuracy is close to chance (about 0.53 AUC). "
                "Shown to illustrate the forensic signals, not as a working detector.",
    flagging_mode="never",
)
demo.launch()