# 🚗 BEV 2D Occupancy Mapping — Bird's Eye View Pipeline

> **Computer Vision Challenge — Round 1 Submission**
> Problem Statement 3: Bird's-Eye-View (BEV) 2D Occupancy

---

## 📌 Project Overview

Standard front-view cameras suffer from perspective distortion — objects close to the car appear large, distant objects appear small. For autonomous driving, path planning and obstacle avoidance require a **top-down spatial representation** where obstacle positions are geometrically accurate.

This project implements a complete **camera-only BEV occupancy mapping pipeline** that transforms a front-facing camera image into a 2D top-down occupancy grid showing where obstacles and free space are located on the ground plane.

### End-to-End Pipeline

```
Front Camera Image (CAM_FRONT)
          ↓
  CLAHE Low-Light Enhancement
  (auto-applied for night/dark scenes)
          ↓
  U-Net Binary Segmentation
  (trained from scratch on nuScenes)
          ↓
  Morphological Post-processing
  (adaptive threshold + opening + dilation)
          ↓
  BEV Perspective Warp
  (homographic trapezoid → rectangle mapping)
          ↓
  64×64 Occupancy Grid Output
  (white = obstacle, black = free space)
```

### Key Features
- Trained **entirely from scratch** — no pretrained weights used
- **CLAHE auto-enhancement** for nighttime/low-light robustness
- **Adaptive threshold** adjusts per-scene confidence automatically
- **Streamlit web app** — upload image, get all outputs instantly in browser
- All outputs auto-saved to disk with unique run IDs

---

## 🧠 Model Architecture

### U-Net — Binary Segmentation

A custom U-Net implemented in PyTorch with reduced feature widths for efficient training on a small dataset.

```
INPUT  (B, 3, 256, 256)
   │
   ├── Encoder
   │     enc1: DoubleConv  3  → 32    (B, 32,  256, 256)
   │     enc2: Down        32 → 64    (B, 64,  128, 128)
   │     enc3: Down        64 → 128   (B, 128,  64,  64)
   │     enc4: Down        128→ 256   (B, 256,  32,  32)
   │
   ├── Bottleneck: Down    256→ 512   (B, 512,  16,  16)
   │
   ├── Decoder  (with skip connections from encoder)
   │     dec4: Up          512→ 256   (B, 256,  32,  32)
   │     dec3: Up          256→ 128   (B, 128,  64,  64)
   │     dec2: Up          128→  64   (B,  64, 128, 128)
   │     dec1: Up           64→  32   (B,  32, 256, 256)
   │
   └── Output Conv 1×1     32 → 1    (B,   1, 256, 256)
                                       ↑ raw logits
```

| Property | Value |
|---|---|
| Feature widths | (32, 64, 128, 256) |
| Total parameters | 7,763,041 |
| Weight initialisation | Kaiming He (Conv2d), constant (BatchNorm) |
| Output | Raw logits — sigmoid at inference only |
| Model file size | 31.1 MB |

### Loss Function

Combined **BCE + Dice Loss** (50/50):

- `BCEWithLogitsLoss` with `pos_weight` to handle class imbalance (~90% background, ~10% obstacle)
- `DiceLoss` with `clamp(1e-7, 1-1e-7)` for numerical stability
- `pos_weight` computed from training set pixel statistics via DataLoader

### Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 30 |
| Batch size | 8 |
| Image size | 256 × 256 |
| Optimizer | Adam |
| Initial LR | 1e-3 |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=2) |
| Final LR | 2.5e-4 |
| Augmentation | Random horizontal flip (training only) |

---

## 📦 Dataset Used

**nuScenes v1.0-mini** — [https://www.nuscenes.org](https://www.nuscenes.org)

| Property | Value |
|---|---|
| Total samples | 404 CAM_FRONT frames |
| Driving scenes | 10 |
| Train split | 323 samples (80%) |
| Val split | 81 samples (20%) |
| Image resolution | Resized to 256 × 256 |

### Ground Truth Mask Generation

nuScenes provides **3D bounding box annotations**, not pixel-level segmentation masks. We generated binary masks by:

1. Retrieving 3D bounding boxes for every annotated object per sample
2. Projecting 8 box corners onto the 2D image plane using calibrated camera intrinsics and `view_points()` from the nuScenes SDK
3. Filtering corners with positive depth (in front of camera only)
4. Clipping projected coordinates to image bounds
5. Drawing filled rectangles → binary mask (obstacle = 1, background = 0)
6. Discarding boxes smaller than 5 × 5 px as noise

**Object categories included:** car, pedestrian, bicycle, truck, bus, motorcycle, traffic cone, barrier

---

## ⚙️ Setup & Installation

### Requirements
- Python 3.9+
- PyTorch 2.0+
- GPU optional (CPU works for inference)

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/bev-occupancy-mapping.git
cd bev-occupancy-mapping
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the trained model

Place `unet.pth` in the root of the repo (same folder as `app.py`).

Download it from the [Releases](../../releases) page or from the Kaggle notebook output.

---

## 🚀 How to Run the Code

### Option A — Streamlit Web App (Recommended)

```bash
streamlit run app.py
```

Opens automatically at **http://localhost:8501**

**Workflow:**
1. Upload any front-camera image (PNG, JPG, JPEG, BMP, WEBP)
2. Pipeline runs automatically — takes ~1–2 seconds
3. View all 5 pipeline stages side by side
4. View 64×64 occupancy grid with colour legend
5. Download any output using the download buttons
6. All results auto-saved to `outputs/` folder with unique run ID

**Sidebar controls:**
- Toggle CLAHE low-light enhancement on/off
- Adjust dark threshold (50–120)
- Tune sigmoid threshold (0.30–0.70)
- Adjust BEV trapezoid geometry in real time

### Option B — Kaggle Notebook (Training)

Open `bev_occupancy_pipeline.ipynb` in Kaggle:

1. Attach the nuScenes mini dataset (`v1.0-mini.tgz`)
2. Enable GPU (Settings → Accelerator → GPU T4)
3. Enable Internet (Settings → Environment Preferences → Internet ON)
4. Run all cells in order (Cell 1 → Cell 17)

The notebook covers:
- Dataset extraction and mask generation
- U-Net training with loss curves
- BEV transformation and occupancy grid
- Distance-Weighted Error evaluation

---

## 📊 Example Outputs / Results

### Validation Metrics (81 samples)

| Metric | Value | Description |
|---|---|---|
| Segmentation IoU | **0.578** | Predicted vs ground truth mask overlap |
| BEV IoU | **0.588** | IoU computed in bird's eye view space |
| Distance-Weighted Error | **0.064** | Near-field errors penalised more (range 0–1, lower = better) |
| Best Val Loss | **0.2806** | BCE + Dice combined |

### Training Progression

| Epoch | Val IoU | Val Loss | LR |
|---|---|---|---|
| 1 | 0.18 | 1.28 | 1e-3 |
| 10 | 0.57 | 0.46 | 1e-3 |
| 15 | 0.63 | 0.40 | 5e-4 |
| 20 | 0.62 | 0.32 | 2.5e-4 |
| 30 | 0.66 | 0.28 | 2.5e-4 |

### Pipeline Output (per image)

Each run produces 6 output files saved to `outputs/`:

| File | Content |
|---|---|
| `input_<id>.png` | Preprocessed input (256×256, CLAHE enhanced if dark) |
| `raw_mask_<id>.png` | Raw segmentation mask at threshold 0.5 |
| `proc_mask_<id>.png` | Post-processed binary mask (adaptive threshold + morphology) |
| `trapezoid_<id>.png` | Camera image with BEV region overlay (green trapezoid) |
| `bev_<id>.png` | BEV perspective-warped mask (top-down view) |
| `occupancy_<id>.png` | 64×64 occupancy grid (hot colourmap) |
| `full_result_<id>.png` | All 6 stages in one figure |

### Distance-Weighted Error Explained

```
TOP of BEV    (far field)   → weight = 0.0  (low penalty)
     │
     │
BOTTOM of BEV (near car)    → weight = 1.0  (full penalty)
```

DWE = 0.064 means our model makes very few errors in the region directly in front of the car — the most safety-critical zone for autonomous driving.

---

## 📁 Repository Structure

```
bev-occupancy-mapping/
├── app.py                        # Streamlit web app (full pipeline)
├── unet.pth                      # Trained model weights (31.1 MB)
├── requirements.txt              # Python dependencies
├── bev_occupancy_pipeline.ipynb  # Kaggle training notebook
├── outputs/                      # Auto-generated results folder
└── README.md
```

---

## 🔧 Dependencies

```
streamlit>=1.32.0
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
opencv-python-headless>=4.7.0
Pillow>=9.0.0
scikit-image>=0.20.0
matplotlib>=3.7.0
```

---

## 📋 Limitations & Next Steps

**Current limitations:**
- Bounding box approximation for masks (no pixel-perfect segmentation)
- BEV warp is geometric, not metric-calibrated (pixel ≠ exact real-world cm)
- Reduced nighttime performance (addressed partially with CLAHE)

**Planned improvements:**
- Metric BEV calibration using nuScenes camera intrinsics + extrinsics
- Brightness + colour jitter augmentation for nighttime robustness
- Multi-camera fusion (6 cameras → 360° BEV)
- Replace homography with proper IPM or LSS (Lift-Splat-Shoot)

---

## 🏆 Submission Details

| Item | Value |
|---|---|
| Challenge | Computer Vision — Round 1 |
| Problem Statement | 3 — Bird's Eye View 2D Occupancy |
| Dataset | nuScenes v1.0-mini |
| Framework | PyTorch |
| Pretrained weights | None — trained from scratch |
| BEV method | Homographic IPM (trapezoid warp) |
