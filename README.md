# BEV Occupancy Mapping — Streamlit Web App

## Setup

### 1. Add your model
Copy `unet.pth` into the `bev_webapp/` folder.

### 2. Install
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

### 3. Run
```bash
streamlit run app.py
```
Opens at http://localhost:8501

## What you see
- Pipeline stages: Input → Raw Mask → Processed Mask → BEV Trapezoid → BEV → Occupancy Grid
- 64x64 occupancy grid with hot colourmap
- Raw vs processed BEV comparison
- Metrics: Seg IoU, BEV IoU, DWE, obstacle %, adaptive threshold
- Sidebar sliders to tune threshold and trapezoid in real time
- Download buttons for all 6 output images per run

## Metrics (validation set, 81 samples)
- Segmentation IoU : 0.578
- BEV IoU          : 0.588
- Distance-Weighted Error: 0.064
