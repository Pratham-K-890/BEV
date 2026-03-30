"""
app.py — BEV Occupancy Mapping — Streamlit Web App
Run: streamlit run app.py
"""

import os
import uuid
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
from skimage.transform import resize as sk_resize

# ── Page config — must be first Streamlit call ────────────────────────────────
st.set_page_config(
    page_title="BEV Occupancy Mapping",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# U-Net Architecture
# ─────────────────────────────────────────────────────────────────────────────
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))
    def forward(self, x): return self.net(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """U-Net with features=(32,64,128,256) — matches trained checkpoint."""
    def __init__(self, in_channels=3, out_channels=1, features=(32, 64, 128, 256)):
        super().__init__()
        f = features
        self.enc1       = DoubleConv(in_channels, f[0])
        self.enc2       = Down(f[0], f[1])
        self.enc3       = Down(f[1], f[2])
        self.enc4       = Down(f[2], f[3])
        self.bottleneck = Down(f[3], f[3] * 2)
        self.dec4       = Up(f[3] * 2, f[3])
        self.dec3       = Up(f[3],     f[2])
        self.dec2       = Up(f[2],     f[1])
        self.dec1       = Up(f[1],     f[0])
        self.out_conv   = nn.Conv2d(f[0], out_channels, kernel_size=1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        s1 = self.enc1(x);  s2 = self.enc2(s1)
        s3 = self.enc3(s2); s4 = self.enc4(s3)
        b  = self.bottleneck(s4)
        x  = self.dec4(b,  s4); x = self.dec3(x, s3)
        x  = self.dec2(x,  s2); x = self.dec1(x, s1)
        return self.out_conv(x)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Functions
# ─────────────────────────────────────────────────────────────────────────────
IMG_SIZE = 256
MEAN     = [0.485, 0.456, 0.406]
STD      = [0.229, 0.224, 0.225]

_transform = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def enhance_low_light(pil_image, dark_threshold=80):
    """
    Auto-detect and enhance dark/nighttime images using CLAHE.

    CLAHE (Contrast Limited Adaptive Histogram Equalization) boosts
    local contrast in dark regions without overexposing bright areas.
    Only applied when mean pixel brightness < dark_threshold (0-255).

    Args:
        pil_image       : PIL.Image RGB
        dark_threshold  : images with mean brightness below this are enhanced

    Returns:
        enhanced_pil  : PIL.Image — enhanced (or original if not dark)
        was_enhanced  : bool
        brightness    : float — mean brightness of original image
    """
    img_np          = np.array(pil_image.convert("RGB"))
    gray            = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    mean_brightness = float(gray.mean())

    if mean_brightness < dark_threshold:
        # Work in LAB colour space — only enhance L (lightness) channel
        lab      = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b  = cv2.split(lab)
        clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l        = clahe.apply(l)
        lab      = cv2.merge((l, a, b))
        img_np   = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        enhanced = True
    else:
        enhanced = False

    return Image.fromarray(img_np), enhanced, round(mean_brightness, 1)


def preprocess(pil_image):
    """PIL RGB → normalised tensor (1, 3, 256, 256)."""
    img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return _transform(img).unsqueeze(0)


def postprocess_mask(logit_tensor, threshold=0.45):
    """
    Logits → clean binary mask.
    1. Sigmoid → probability map
    2. Gaussian blur — reduce speckle
    3. Adaptive threshold — confident scenes nudge threshold up slightly
    4. Morphological opening — remove isolated noise blobs
    5. Dilation — reconnect surviving fragments
    """
    prob        = torch.sigmoid(logit_tensor).squeeze().cpu().numpy()
    prob_smooth = cv2.GaussianBlur(prob.astype(np.float32), (5, 5), sigmaX=1.0)
    mean_conf   = float(prob_smooth.mean())
    offset      = 0.03 * max(0.0, (mean_conf - 0.50) / 0.50)
    thr         = threshold + offset
    binary      = (prob_smooth >= thr).astype(np.uint8)
    ok          = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary      = cv2.morphologyEx(binary, cv2.MORPH_OPEN, ok, iterations=1)
    dk          = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary      = cv2.dilate(binary, dk, iterations=1)
    return binary, round(thr, 3)


def get_bev_matrix(src_pts, w=256, h=256):
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(src_pts, dst)


def mask_to_bev(binary_mask_np, M, bev_w=256, bev_h=256):
    bev = cv2.warpPerspective(
        binary_mask_np.astype(np.float32), M, (bev_w, bev_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return (bev >= 0.5).astype(np.float32)


def draw_trapezoid(img_np, src_pts):
    vis = img_np.copy()
    pts = src_pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
    for pt, lbl in zip(src_pts.astype(int), ["TL", "TR", "BR", "BL"]):
        cv2.putText(vis, lbl, tuple(pt),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return vis


def distance_weighted_error(pred_bev, gt_bev, img_h=256):
    """DWE — near-field errors penalized more. Range [0, 1], lower = better."""
    weights      = np.linspace(0.0, 1.0, img_h).reshape(-1, 1)
    error        = np.abs(pred_bev.astype(np.float32) - gt_bev.astype(np.float32))
    weighted_sum = (error * weights).sum()
    weight_sum   = weights.sum() * pred_bev.shape[1]
    return float(weighted_sum / weight_sum)


def denorm_tensor(tensor):
    mean_t = torch.tensor(MEAN).view(3, 1, 1)
    std_t  = torch.tensor(STD ).view(3, 1, 1)
    return (
        (tensor.cpu() * std_t + mean_t).clamp(0, 1)
        .permute(1, 2, 0).numpy() * 255
    ).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Load model — cached, loads once per session
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m      = UNet(in_channels=3, out_channels=1).to(device)
    m.load_state_dict(torch.load(model_path, map_location=device))
    m.eval()
    return m, device


# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #1a1d27;
    border: 1px solid #2a2d3a;
    border-radius: 10px;
    padding: 16px 12px;
    text-align: center;
    margin-bottom: 8px;
}
.metric-label { font-size: 0.7rem; color: #888; text-transform: uppercase; letter-spacing: 1px; }
.metric-value { font-size: 1.6rem; font-weight: 700; color: #5a9bf5; margin-top: 4px; }
.metric-sub   { font-size: 0.68rem; color: #555; margin-top: 2px; }
.arrow        { font-size: 1.6rem; color: #3a7bd5; text-align: center; padding-top: 35px; }
.stage-sub    { font-size: 0.75rem; color: #888; text-align: center; margin-top: 2px; }
.enhance-box  {
    background: #1a2235;
    border: 1px solid #3a5a8a;
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 0.85rem;
    color: #8ab4e8;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚗 BEV Occupancy Mapping")
    st.caption("nuScenes · U-Net · PyTorch")
    st.divider()

    st.markdown("### 📂 Model")
    model_path = st.text_input("Path to unet.pth", value="unet.pth")

    st.markdown("### 🌙 Low-Light Enhancement")
    enable_clahe   = st.checkbox("Enable CLAHE auto-enhancement", value=True,
                                 help="Automatically enhances dark/nighttime images before inference")
    dark_threshold = st.slider("Dark threshold (mean brightness)", 50, 120, 80, 5,
                               help="Images with mean pixel value below this are enhanced")

    st.markdown("### ⚙️ Post-processing")
    threshold = st.slider("Sigmoid threshold", 0.30, 0.70, 0.45, 0.01,
                          help="Lower = more obstacles detected. Higher = fewer false positives.")
    show_comparison = st.checkbox("Show raw vs processed BEV", value=True)

    st.markdown("### 🗺️ BEV Trapezoid")
    top_x = st.slider("Top edge half-width (%)", 0.10, 0.45, 0.25, 0.01)
    top_y = st.slider("Top edge height (%)",     0.30, 0.65, 0.42, 0.01)
    bot_x = st.slider("Bottom edge half-width (%)", 0.70, 0.99, 0.95, 0.01)

    st.markdown("### 💾 Outputs")
    save_outputs = st.checkbox("Auto-save to outputs/ folder", value=True)

    st.divider()
    st.markdown("**Validation metrics:**")
    st.markdown("- Seg IoU : **0.578**")
    st.markdown("- BEV IoU : **0.588**")
    st.markdown("- DWE     : **0.064**")
    st.markdown("- Epochs  : **30**")


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("# 🚗 Bird's Eye View 2D Occupancy Mapping")
st.markdown(
    "Upload a **front-camera image** to run the full autonomous driving pipeline: "
    "low-light enhancement → U-Net segmentation → BEV perspective warp → occupancy grid."
)
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Model check + load
# ─────────────────────────────────────────────────────────────────────────────
if not os.path.exists(model_path):
    st.error(
        f"Model not found at `{model_path}`. "
        "Place `unet.pth` in the same folder as `app.py` and restart."
    )
    st.stop()

with st.spinner("Loading U-Net model..."):
    model, device = load_model(model_path)

st.success(f"Model ready — device: **{device}**  |  Parameters: **7,763,041**")

# ─────────────────────────────────────────────────────────────────────────────
# Upload
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("### 📷 Upload Front-Camera Image")
uploaded = st.file_uploader(
    "PNG, JPG, JPEG, BMP, WEBP supported",
    type=["png", "jpg", "jpeg", "bmp", "webp"]
)

if uploaded is None:
    st.info("Upload an image above to run the pipeline.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Run pipeline
# ─────────────────────────────────────────────────────────────────────────────
raw_pil = Image.open(uploaded).convert("RGB")

# ── Step 0: Low-light enhancement ────────────────────────────────────────────
if enable_clahe:
    pil_image, was_enhanced, brightness = enhance_low_light(raw_pil, dark_threshold)
else:
    gray      = cv2.cvtColor(np.array(raw_pil), cv2.COLOR_RGB2GRAY)
    brightness = round(float(gray.mean()), 1)
    pil_image  = raw_pil
    was_enhanced = False

# ── Step 1: Pre-process + segment ────────────────────────────────────────────
inp = preprocess(pil_image).to(device)

with st.spinner("Running U-Net segmentation..."):
    with torch.no_grad():
        logit = model(inp)

# ── Step 2: Masks ─────────────────────────────────────────────────────────────
raw_mask              = (torch.sigmoid(logit).squeeze().cpu().numpy() >= 0.5).astype(np.uint8)
proc_mask, used_thr  = postprocess_mask(logit, threshold=threshold)

# ── Step 3: BEV ──────────────────────────────────────────────────────────────
H = W = IMG_SIZE
src_pts = np.float32([
    [W * top_x,           H * top_y],
    [W * (1.0 - top_x),   H * top_y],
    [W * bot_x,           H * 1.00 ],
    [W * (1.0 - bot_x),   H * 1.00 ],
])
M        = get_bev_matrix(src_pts, W, H)
bev_mask = mask_to_bev(proc_mask, M, W, H)
raw_bev  = mask_to_bev(raw_mask,  M, W, H)
occ_grid = sk_resize(bev_mask, (64, 64), anti_aliasing=False, order=0)

# ── Visuals ───────────────────────────────────────────────────────────────────
orig_np       = denorm_tensor(inp.squeeze())
trap_vis      = draw_trapezoid(orig_np, src_pts)
enhanced_np   = np.array(pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))

raw_pct  = round(float(raw_mask.mean())  * 100, 1)
proc_pct = round(float(proc_mask.mean()) * 100, 1)
bev_pct  = round(float(bev_mask.mean())  * 100, 1)
dwe      = distance_weighted_error(bev_mask, raw_bev, img_h=H)


# ─────────────────────────────────────────────────────────────────────────────
# Low-light status banner
# ─────────────────────────────────────────────────────────────────────────────
if was_enhanced:
    st.markdown(
        f"<div class='enhance-box'>"
        f"🌙 <strong>Low-light image detected</strong> — "
        f"mean brightness = <strong>{brightness}</strong> (threshold: {dark_threshold}). "
        f"CLAHE enhancement applied before segmentation to improve obstacle detection."
        f"</div>",
        unsafe_allow_html=True
    )
else:
    st.markdown(
        f"<div style='background:#1a2a1a;border:1px solid #3a7a3a;border-radius:8px;"
        f"padding:10px 16px;font-size:0.85rem;color:#8ae88a;margin-bottom:12px;'>"
        f"☀️ Normal lighting — brightness = <strong>{brightness}</strong>. "
        f"No enhancement needed."
        f"</div>",
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline stages
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("### 🔄 Pipeline Stages")

# Show CLAHE comparison if enhanced
if was_enhanced:
    st.markdown("#### Low-Light Enhancement")
    ce1, ce2, ce3 = st.columns(3)
    with ce1:
        orig_resized = np.array(raw_pil.resize((IMG_SIZE, IMG_SIZE)))
        st.image(orig_resized, caption="Original (dark)", use_container_width=True)
    with ce2:
        st.image(enhanced_np, caption=f"After CLAHE (brightness {brightness} → enhanced)",
                 use_container_width=True)
    with ce3:
        diff_vis = cv2.absdiff(orig_resized, enhanced_np)
        st.image(diff_vis, caption="Enhancement diff (what CLAHE changed)",
                 use_container_width=True)
    st.divider()

# Main pipeline stages
cols = st.columns([4, 1, 4, 1, 4, 1, 4, 1, 4])

stages = [
    (enhanced_np if was_enhanced else orig_np,
     "① Input" + (" (enhanced)" if was_enhanced else ""),
     f"brightness: {brightness}"),
    (raw_mask * 255,   "② Raw Mask  (t=0.50)",        f"obstacle: {raw_pct}%"),
    (proc_mask * 255,  f"③ Processed (t={used_thr})",  f"obstacle: {proc_pct}%"),
    (trap_vis,         "④ BEV Trapezoid",              "green = road region"),
    (bev_mask * 255,   "⑤ BEV Top-Down",               f"obstacle: {bev_pct}%"),
]

for i, (img_data, title, sub) in enumerate(stages):
    with cols[i * 2]:
        if img_data.ndim == 2:
            st.image(img_data.astype(np.uint8), caption=title,
                     use_container_width=True, clamp=True)
        else:
            st.image(img_data.astype(np.uint8), caption=title,
                     use_container_width=True)
        st.markdown(f"<div class='stage-sub'>{sub}</div>", unsafe_allow_html=True)
    if i < len(stages) - 1:
        with cols[i * 2 + 1]:
            st.markdown("<div class='arrow'>→</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Occupancy grid
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("### 🔥 Occupancy Grid (64 × 64)")

col_fig, col_info = st.columns([1, 1])

with col_fig:
    fig, ax = plt.subplots(figsize=(5, 5), facecolor="#0f1117")
    im = ax.imshow(occ_grid, cmap="hot", vmin=0, vmax=1,
                   origin="upper", aspect="equal")
    ax.set_title("Top-Down Occupancy Grid", color="white", fontsize=11, pad=10)
    ax.set_xlabel("← Left  |  Right →", color="#888", fontsize=9)
    ax.set_ylabel("Far ↑  |  Near ↓",   color="#888", fontsize=9)
    ax.tick_params(colors="#555")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2d3a")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.yaxis.set_tick_params(color="#888")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="#888")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col_info:
    st.markdown("#### How to read this grid")
    st.markdown("""
| Colour | Meaning |
|--------|---------|
| ⚪ White / Yellow | High obstacle probability |
| 🟠 Orange / Red | Medium probability |
| ⚫ Black | Free space |
    """)
    st.markdown("---")
    st.markdown(f"**Grid resolution:** 64 × 64 cells")
    st.markdown(f"**Obstacle cells:** {int(occ_grid.sum())} / {64*64}")
    st.markdown(f"**Obstacle coverage:** {bev_pct}%")
    st.markdown("---")
    st.markdown("""
**Spatial layout:**
- **Bottom** = directly in front of car
- **Top** = far ahead (horizon)
- Left/right matches camera perspective
    """)
    if was_enhanced:
        st.info("CLAHE was applied — nighttime obstacle detection improved")


# ─────────────────────────────────────────────────────────────────────────────
# Raw vs Processed BEV comparison
# ─────────────────────────────────────────────────────────────────────────────
if show_comparison:
    st.divider()
    st.markdown("### 🔬 Raw vs Post-processed BEV")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image((raw_bev * 255).astype(np.uint8),
                 caption=f"Raw BEV (t=0.50) — {round(float(raw_bev.mean())*100,1)}%",
                 use_container_width=True)
    with c2:
        st.image((bev_mask * 255).astype(np.uint8),
                 caption=f"Processed BEV (t={used_thr}) — {bev_pct}%",
                 use_container_width=True)
    with c3:
        diff = (np.abs(bev_mask - raw_bev) * 255).astype(np.uint8)
        st.image(diff, caption="Difference (white = changed pixels)",
                 use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("### 📊 Metrics")

m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
metric_data = [
    (m1, "Seg IoU (val)",      "0.578",         "81 val samples"),
    (m2, "BEV IoU (val)",      "0.588",         "81 val samples"),
    (m3, "DWE (val)",          "0.064",         "lower = better"),
    (m4, "Obstacle % mask",    f"{proc_pct}%",  "this image"),
    (m5, "Obstacle % BEV",     f"{bev_pct}%",   "after warp"),
    (m6, "Threshold used",     str(used_thr),   "adaptive"),
    (m7, "Brightness",         str(brightness), "🌙 enhanced" if was_enhanced else "☀️ normal"),
]
for col, label, value, sub in metric_data:
    with col:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>{label}</div>
            <div class='metric-value'>{value}</div>
            <div class='metric-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Save + Download
# ─────────────────────────────────────────────────────────────────────────────
if save_outputs:
    os.makedirs("outputs", exist_ok=True)
    run_id = uuid.uuid4().hex[:8]

    Image.fromarray(enhanced_np if was_enhanced else orig_np).save(
        f"outputs/input_{run_id}.png")
    if was_enhanced:
        Image.fromarray(np.array(raw_pil.resize((IMG_SIZE, IMG_SIZE)))).save(
            f"outputs/original_dark_{run_id}.png")
    Image.fromarray((raw_mask  * 255).astype(np.uint8)).save(f"outputs/raw_mask_{run_id}.png")
    Image.fromarray((proc_mask * 255).astype(np.uint8)).save(f"outputs/proc_mask_{run_id}.png")
    Image.fromarray(trap_vis).save(f"outputs/trapezoid_{run_id}.png")
    Image.fromarray((bev_mask  * 255).astype(np.uint8)).save(f"outputs/bev_{run_id}.png")
    cmap    = plt.get_cmap("hot")
    occ_rgb = (cmap(occ_grid)[:, :, :3] * 255).astype(np.uint8)
    Image.fromarray(occ_rgb).save(f"outputs/occupancy_{run_id}.png")

    # Full figure (7 panels if enhanced, 6 otherwise)
    n_panels = 7 if was_enhanced else 6
    fig2, axes2 = plt.subplots(1, n_panels, figsize=(n_panels * 4, 4),
                               facecolor="#0f1117")
    panels = []
    if was_enhanced:
        panels.append((np.array(raw_pil.resize((IMG_SIZE, IMG_SIZE))),
                       "Dark Input", "viridis", False))
        panels.append((enhanced_np,    "CLAHE Enhanced", "viridis", False))
    else:
        panels.append((orig_np,        "Input",     "viridis", False))
    panels += [
        (raw_mask,  "Raw Mask",  "gray", True),
        (proc_mask, "Proc Mask", "gray", True),
        (trap_vis,  "Trapezoid", "viridis", False),
        (bev_mask,  "BEV",       "gray", True),
        (occ_grid,  "Occ Grid",  "hot",  True),
    ]
    for ax2, (data, title, cmap_name, use_cmap) in zip(axes2, panels):
        ax2.set_facecolor("#0f1117")
        ax2.imshow(data if not use_cmap else data,
                   cmap=cmap_name if use_cmap else None,
                   vmin=0 if use_cmap else None,
                   vmax=1 if use_cmap else None)
        ax2.set_title(title, color="white", fontsize=9)
        ax2.axis("off")
    plt.suptitle("BEV Occupancy Mapping Pipeline", color="white", fontsize=12)
    plt.tight_layout()
    fig2.savefig(f"outputs/full_result_{run_id}.png", dpi=100,
                 bbox_inches="tight", facecolor="#0f1117")
    plt.close(fig2)

    st.success(f"Saved to `outputs/`  —  run ID: `{run_id}`")

    st.divider()
    st.markdown("### ⬇️ Download")
    d1, d2, d3, d4, d5, d6 = st.columns(6)
    downloads = [
        (d1, "Processed Mask",  f"outputs/proc_mask_{run_id}.png",   f"mask_{run_id}.png"),
        (d2, "BEV Mask",        f"outputs/bev_{run_id}.png",         f"bev_{run_id}.png"),
        (d3, "Occupancy Grid",  f"outputs/occupancy_{run_id}.png",   f"occ_{run_id}.png"),
        (d4, "Trapezoid",       f"outputs/trapezoid_{run_id}.png",   f"trap_{run_id}.png"),
        (d5, "Input Image",     f"outputs/input_{run_id}.png",       f"input_{run_id}.png"),
        (d6, "Full Figure",     f"outputs/full_result_{run_id}.png", f"result_{run_id}.png"),
    ]
    for col, label, path, fname in downloads:
        with col:
            st.download_button(
                label=label,
                data=open(path, "rb").read(),
                file_name=fname,
                mime="image/png",
                use_container_width=True,
            )

st.divider()
st.markdown(
    "<div style='text-align:center;color:#444;font-size:0.75rem'>"
    "BEV Occupancy Mapping · nuScenes v1.0-mini · U-Net · PyTorch · CLAHE Low-Light Enhancement"
    "</div>",
    unsafe_allow_html=True
)
