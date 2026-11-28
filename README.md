# 3dRelief — Fine-Tuned 2D Image to 3D CNC Relief Generation System



**Student:** MD. JADID HOSSAIN SANIM · **Trainee ID:** 1000129287  
**Repository:** https://github.com/Jadid-Hossain/3dRelief  

---

## 1. Project Overview

- **Problem Statement:** Three-axis CNC carving of furniture panels, doors, and decorative ornaments requires an accurate relief height field $Z = f(X, Y)$. Creating these 3D relief models manually in CAD/sculpting software is slow and requires specialized modelling skills.
- **System:** **3dRelief** converts a single 2D decorative design image (flat ornament, monochrome line art, or carved panel photograph) and physical CNC parameters (panel width, relief depth, base thickness, tool diameter) into machinable 3D relief files. Its core predictor is a fine-tuned **Depth Anything V2 Small** Transformer (DINOv2 ViT-S backbone + DPT head, 24.8M parameters), enhanced with overlapping **518-px tile-fusion inference** and optional studio-relighting preprocessing for harshly lit photographs.
- **Expected Output:** A 16-bit height map (`relief_heightmap_16bit.tiff`), watertight millimetre-scaled 3D meshes (`relief.stl`, `relief.obj`, `relief.3mf`), a physical metadata sidecar (`relief_meta.json`), live interactive 3D previews, and machinability warnings—downloadable as a ZIP bundle from the Dockerized Gradio UI.

---

## 2. Dataset & Data Fetching

| Component | Details |
| :--- | :--- |
| **Primary Real Dataset** | [KarimT/Relief-Depth](https://huggingface.co/datasets/KarimT/Relief-Depth) (Hugging Face Hub) — 807 museum relief scenes digitized from real 3D geometry (British Museum, MET, Sketchfab) rendered under 5 lighting conditions: **8,070 RGB–depth pairs** (768×768, 8-bit RGB + 16-bit depth). Official scene-level splits are strictly preserved (**689 train / 89 val / 84 test scenes**) across *bas* (765), *sunk* (66), and *high* (32) reliefs. |
| **Auxiliary Synthetic Dataset** | Procedural relief generator (`src/synth/`): **1,500 ornamental scenes** with exact ground-truth height labels across 6 design families (*floral, botanical, scroll, border, medallion, panel*) and 4 render styles (*wood, clay, flat colour, B/W*). |
| **Why It Fits** | `Relief-Depth` provides real 3D relief geometry under varied lighting, while the procedural dataset anchors the flat-base CNC height convention and covers flat/line-art designs. Training mixes **~65% real + ~35% synthetic** views per epoch. |
| **Licence Note** | `Relief-Depth` originates from museum models primarily under CC-BY-NC licences—suitable for academic/certification work (commercial deployment requires retraining on commercially cleared or synthetic-only data; see §11). |

**Automatic Data Fetching into `data/`** (`data/` is excluded via `.gitignore` and never committed to GitHub):

```bash
python src/data_download.py --relief-depth --real-out data/relief_depth \
    --out data/relief_dataset --n-scenes 1500 --workers 4 --textures
```

This command downloads and converts `KarimT/Relief-Depth` into `data/relief_depth/`, generates the seeded auxiliary synthetic set into `data/relief_dataset/`, and fetches CC0 albedo textures for rendering. Exploratory analysis is available in `notebooks/exploration.ipynb`.

---

## 3. Environment Setup

Requires **Python 3.10+** (tested on Python 3.12).

```bash
git clone [https://github.com/Jadid-Hossain/3dRelief.git](https://github.com/Jadid-Hossain/3dRelief.git)
cd 3dRelief

# Create and activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install dependencies
pip install torch==2.6.0 --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt

# Run test suite
pytest tests/ -q
```

---

## 4. Model Training (Two-Stage Fine-Tuning)

Training runs in two MLflow-tracked stages:

```bash
# Stage A: Decoder-only warm-up (backbone frozen, 2,000 steps)
python src/train.py --config configs/stage_a.yaml --data data/relief_dataset --real-root data/relief_depth

# Stage B: Full fine-tuning (all layers unfrozen, 8,000 steps)
python src/train.py --config configs/stage_b.yaml --data data/relief_dataset --real-root data/relief_depth \
    --stage-a-dir artifacts/train_a/export
```

**Key Hyperparameters & Loss Design:**
- **Stage A:** Frozen DINOv2 ViT-S encoder; DPT neck + depth head trained at `lr = 1e-4` for 2,000 steps.
- **Stage B:** All parameters unfrozen with differential learning rates (`lr_encoder = 1e-5`, `lr_decoder = 5e-5`) for 8,000 steps on a Kaggle T4 GPU (`notebooks/kaggle/`).
- **Optimization:** AdamW (`weight_decay = 1e-4`), 300-step linear warm-up + cosine decay, batch size `8`, FP16 AMP with gradient clipping (`1.0`), and EMA weight averaging (`decay = 0.999`).
- **Composite Loss (float32 outside autocast):** $\mathcal{L} = 1.0\,\mathcal{L}_h + 0.5\,\mathcal{L}_g + 0.1\,\mathcal{L}_n$ — foreground-weighted L1 after per-image median/MAD normalization ($\mathcal{L}_h$), 4-level multi-scale gradient matching ($\mathcal{L}_g$), and physical surface-normal cosine error ($\mathcal{L}_n$).

---

## 5. MLflow Experiment Tracking

The **`mlruns/`** directory is committed to the repository (not git-ignored) so reviewers can inspect all experiment runs, parameters, and metrics directly. Large model checkpoints are excluded per repository policy and regenerated via §4.

**Start MLflow UI locally:**

```powershell
# Windows (PowerShell)
$env:MLFLOW_ALLOW_FILE_STORE = "true"
mlflow ui --host 0.0.0.0 --port 5000
```

```bash
# Linux / macOS
export MLFLOW_ALLOW_FILE_STORE=true
mlflow ui --host 0.0.0.0 --port 5000
```

*(Optional — run MLflow UI directly via the project Docker image:)*
```bash
docker run --rm -p 5000:5000 -e MLFLOW_ALLOW_FILE_STORE=true -v "$(pwd)/mlruns:/app/mlruns" \
    3drelief-app:1.0 mlflow ui --host 0.0.0.0 --port 5000
```

Open **http://127.0.0.1:5000** to inspect the logged experiments:
- **Experiments & Runs:** `ReliefForge-Finetune` (`stage_a_decoder_only`, `stage_b_full_finetune`) and `ReliefForge-Eval` (zero-shot vs. fine-tuned benchmarks and resolution sweeps).
- **Logged Parameters:** `lr.encoder`, `lr.decoder`, `stage`, `model`, batch size, loss weights, and EMA decay.
- **Logged Metrics:** `val_MAE_norm`, `val_RMSE_norm`, `val_SSIM`, `val_normal_err_deg`, `val_R_detail`, and `val_pearson`.
- **Best Run:** `stage_b_full_finetune` achieved the lowest validation MAE (`0.1691` vs. `0.1829` for Stage A) and highest detail retention (`0.9499` vs. `0.8050`).

![MLflow Experiment Runs](screenshots/mlflow_runs.png)
*`screenshots/mlflow_runs.png` — MLflow dashboard comparing Stage A and Stage B runs with logged validation metrics and hyperparameters.*

---

## 6. Evaluation & Results

```bash
# Evaluate zero-shot baseline vs. fine-tuned model on real Relief-Depth test split
python src/evaluate.py --data data/relief_dataset --real data/relief_depth --zero-shot
python src/evaluate.py --data data/relief_dataset --real data/relief_depth --model artifacts/train_b/export --label stage_b

# Multi-resolution sweep (S = 518, 756, 1036)
python src/evaluate.py --data data/relief_dataset --model artifacts/train_b/export --sizes 518 756 1036
```

**Quantitative Results on Held-Out Real Test Split (168 pairs, production normalization):**

| Model | Size ($S$) | MAE_norm ↓ | RMSE_norm ↓ | SSIM ↑ | Normal Err (°) ↓ | $R_{\text{detail}}$ ↑ | Pearson ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot DAv2-S | 518 | 0.2417 | 0.2958 | 0.5318 | 1.27 | 0.5940 | 0.4843 |
| Zero-shot DAv2-S | 756 | 0.2375 | 0.2892 | 0.5489 | 0.94 | 0.5020 | 0.4886 |
| Zero-shot DAv2-S | 1036 | 0.2291 | 0.2796 | 0.5608 | 0.76 | 0.4590 | 0.5073 |
| Stage A (Decoder-Only) | 518 | 0.1829 | 0.2334 | 0.7583 | 1.20 | 0.8050 | 0.6070 |
| **Stage B (EMA Fine-Tuned)** | **518** | **0.1691** | **0.2185** | **0.7691** | **1.21** | **0.9499** | **0.6398** |
| **Stage B (EMA Fine-Tuned)** | **756** | **0.1685** | **0.2179** | **0.7932** | **0.87** | **0.9372** | **0.6446** |
| Stage B (EMA Fine-Tuned) | 1036 | 0.1717 | 0.2220 | 0.8044 | 0.70 | 0.8994 | 0.6363 |

**Interpretation:**
- At the default inference size ($S=518$), two-stage fine-tuning cuts normalized height **MAE by 30.0%** (`0.2417 → 0.1691`), raises **SSIM from `0.5318` to `0.7691`**, boosts **detail retention by 60%** (`0.594 → 0.9499`), and improves **Pearson correlation by 32%** (`0.4843 → 0.6398`).
- On a 300 mm CNC panel with 8 mm relief depth, average height error drops from **~1.93 mm** (zero-shot) to **~1.35 mm** (Stage B).
- Per relief type (Stage B, $S=518$): `MAE_norm` is **0.087** (*high*), **0.134** (*sunk*), and **0.178** (*bas*). Across resolutions, **$S=756$** achieves the best overall balance of accuracy and sharpness.

![Qualitative Evaluation Results](screenshots/training_result.png)
*`screenshots/training_result.png` — Qualitative comparison on held-out relief scenes (columns left to right: Input Image | Ground Truth | Zero-shot Baseline | Fine-Tuned Stage B Model).*

---

## 7. Course Techniques Used

| Course Technique | Implementation Location |
| :--- | :--- |
| Transfer learning (two-stage fine-tuning) | `src/ml/trainer.py` (Stage A decoder warm-up, Stage B full fine-tune) |
| Vision Transformer (DINOv2 ViT-S) & CNN DPT head | `src/reliefkit/model.py`, `src/ml/trainer.py` |
| Custom multi-term regression loss design | `src/ml/losses.py` (scale-shift invariant L1, multi-scale gradients, surface normals) |
| Regularization & optimization (AdamW, AMP, EMA, cosine LR) | `src/ml/trainer.py`, `src/ml/ema.py` |
| Data pipeline, augmentation & procedural generation | `src/ml/dataset.py`, `src/ml/realdata.py`, `src/synth/` |
| Hyperparameter tuning & resolution sweep | `configs/stage_a.yaml`, `configs/stage_b.yaml`, `src/evaluate.py` |
| MLflow experiment tracking | `src/ml/tracking.py`, `src/train.py`, `src/evaluate.py` |
| Quantitative evaluation & error analysis | `src/ml/metrics.py`, `src/ml/evaluate.py` |
| Dockerization & Gradio UI model serving | `Dockerfile`, `app/app.py` |

---

## 8. Dockerized Prediction App & Demo Screenshots

**Build and run with Docker:**

```bash
# Build Docker image
docker build -t 3drelief-app:1.0 .

# Run Dockerized Gradio prediction app
docker run --rm -p 7860:7860 3drelief-app:1.0

# Optional: mount fine-tuned weights directory
docker run --rm -p 7860:7860 -v /path/to/export:/models/finetuned 3drelief-app:1.0
```

**Local execution (without Docker) & CLI:**

```bash
# Launch Gradio UI locally
python app/app.py

# Single-image CLI inference
python src/predict.py path/to/design.png out/ --mode B --width 300 --depth 8 --tool 1.0
```

**How to Use the App:**
1. Open **http://localhost:7860** in your browser.
2. Upload any 2D ornament image or carved panel photo (`JPG`, `PNG`, or `WEBP`).
3. Configure physical CNC parameters (panel width, relief depth, base thickness, tool diameter) and optionally enable studio-relight preprocessing.
4. Click **Generate 3D Relief** to inspect the interactive 3D preview (with *Matte Clay, Polished Gold, Antique Bronze, Carved Wood,* and *Brushed Silver* material/lighting presets), review machinability warnings, and download the complete ZIP (`STL`, `OBJ`, `3MF`, 16-bit `TIFF`, and `JSON` metadata).

### Prediction UI & 3D Output Screenshots

![3dRelief Gradio Demo Output 1](screenshots/demo_output.png)
*`screenshots/demo_output.png` — 3dRelief Gradio interface showing uploaded input image, CNC parameter controls, and generated 3D relief output.*

![3dRelief Gradio Demo Output 2](screenshots/demo_output2.png)
*`screenshots/demo_output2.png` — Interactive 3D relief preview with material rendering and export outputs.*

### Dockerized App Running End-to-End

![Dockerized 3dRelief App Running](screenshots/docker_app_running.png)
*`screenshots/docker_app_running.png` — Docker container running `3drelief-app:1.0` on port 7860 alongside the live Gradio prediction interface.*

---

## 9. Repository Structure

```text
3dRelief/
├── README.md
├── SICIP_MD_JADID_HOSSAIN_SANIM_1000129287.pdf
├── requirements.txt
├── .gitignore
├── Dockerfile
├── configs/
│   ├── config.yaml
│   ├── stage_a.yaml
│   └── stage_b.yaml
├── src/
│   ├── data_download.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── reliefkit/        # Inference, tile-fusion, studio-relight & watertight mesh engine
│   ├── synth/            # Procedural ornamental relief dataset generator
│   └── ml/               # Training, losses, EMA, metrics & MLflow tracking
├── app/
│   └── app.py            # 3dRelief Gradio web studio (served via Docker)
├── notebooks/
│   ├── exploration.ipynb
│   └── kaggle/           # Kaggle GPU training & evaluation notebooks
├── tests/                # Automated pytest test suite
├── mlruns/               # Committed MLflow experiment tracking evidence
├── screenshots/
│   ├── mlflow_runs.png
│   ├── training_result.png
│   ├── demo_output.png
│   ├── demo_output2.png
│   └── docker_app_running.png
├── models/               # Empty in git (.gitkeep); large weights excluded
├── data/                 # Empty in git (.gitkeep); fetched via src/data_download.py
└── artifacts/            # Lightweight evaluation figures & CSV summaries
```

---

## 10. Reproducing from a Fresh Clone

1. **Install dependencies** 
2. **Fetch and build dataset into `data/`** using `src/data_download.py`
3. **Train Stage A then Stage B** with `src/train.py`
4. **Review MLflow runs** via `mlflow ui` on the committed `mlruns/` store
5. **Evaluate models** with `src/evaluate.py`
6. **Build and run the Docker prediction app** on port `7860`

---

## 11. Limitations & Future Improvements

**Limitations:**
- **Relative Height Estimation:** Monocular depth prediction provides visually plausible relative relief depth rather than laser-scanned metric geometry; human review via parameter sliders remains advisable before machining.
- **Domain Scope:** Fine-tuning targets ornamental architectural and furniture reliefs; human portraits, fine lettering, and strongly skewed perspective photographs remain out-of-distribution.
- **3-Axis Height-Field Constraints:** Outputs represent 3-axis height fields without undercuts, G-code toolpaths, or physical CNC router verification.
- **Dataset Licensing:** `KarimT/Relief-Depth` derives from museum scans predominantly under CC-BY-NC licences—suitable for academic certification, whereas commercial deployment requires retraining on commercially cleared or synthetic-only data.
- **CPU Inference Latency:** High-resolution tile-fusion inference runs slower on CPU-only containers compared to GPU acceleration.

**Future Improvements:**
- Collect commercially licensed pairs of real carved wooden panels and frontal photos, validated with physical CNC test cuts.
- Run Stage C high-resolution fine-tuning at 756×756 and 1036×1036 alongside systematic loss-weight hyperparameter optimization.
- Add interactive browser-based height brushing (raise/lower/smooth), SAM-style foreground masking, and automatic perspective rectification for phone photos.
- Integrate direct CAM toolpath/G-code preview tailored to ball-nose and V-bit cutters.

---

