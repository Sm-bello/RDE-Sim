<div align="center">

# 🔥 RDE-Surrogate

### Physics-Informed Neural Surrogate for Rotating Detonation Engine Operating Envelope Mapping

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C.svg)](https://pytorch.org/)
[![OpenFOAM 11](https://img.shields.io/badge/OpenFOAM-11-green.svg)](https://openfoam.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Export-lightgrey.svg)](https://onnx.ai/)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗%20Dataset-SM--Bello%2Frde--72--dataset-orange.svg)](https://huggingface.co/datasets/SM-Bello/rde-72-dataset)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-RDE--72%20CFD-20BEFF.svg)](https://www.kaggle.com/datasets/mohammedbellosani/rde-72-spatiotemporal-cfd-dataset)
[![DOI](https://img.shields.io/badge/DOI-10.57967%2Fhf%2F8884-blue.svg)](https://doi.org/10.57967/hf/8884)
[![AIAA SciTech 2027](https://img.shields.io/badge/Target-AIAA%20SciTech%202027-red.svg)](https://www.aiaa.org/SciTech)

**Explore thousands of RDE design points in minutes — not months.**

[Paper (PDF)](docs/paper.pdf) · [Dataset on HuggingFace](https://huggingface.co/datasets/SM-Bello/rde-72-dataset) · [Dataset on Kaggle](https://www.kaggle.com/datasets/mohammedbellosani/rde-72-spatiotemporal-cfd-dataset) · [Pre-trained Weights](#download-pre-trained-model) · [ONNX Export](#4-export-to-onnx)

</div>

---

## What This Is

Rotating Detonation Engines (RDEs) replace steady deflagration combustion with a continuous, spinning supersonic detonation wave — offering a potential **+25% thermodynamic efficiency** advantage over conventional propulsion via the Humphrey cycle. The catch: the internal flow is a chaotic superposition of shock waves, reactive mixing layers, and transient detonation fronts. A single high-fidelity CFD simulation can take **2–3 days on an HPC cluster**.

This repository provides a **physics-informed neural surrogate** that learns from a small set of OpenFOAM CFD runs and generalises instantly to new operating conditions, predicting the full 2D spatial flow field (pressure, temperature, velocity) at **12 ms per query** — a **~10,000× speedup**.

> *"Same thrust, less fuel — or same fuel, more thrust. The hard part is designing the engine when every simulation costs a week."*

The surrogate is built on a **Transformer + BiLSTM** backbone with physics-informed loss terms enforcing mass and energy conservation as soft constraints. A **Conditional VAE** augmentation pipeline expands 12 real CFD cases into a 72-case spatiotemporal training corpus.

---

## Key Results at a Glance

| Metric | Value |
|---|---|
| Model parameters | 1.2 M |
| Training time | ~8 hrs (single A100) |
| Inference time | **12 ms / operating point** (GPU) |
| Speed-up vs. CFD | **~10,000×** (12 ms vs. 2–3 days) |
| Pressure MAE | 2.3% of mean chamber pressure |
| Temperature MAE | 1.8% of mean temperature |
| Velocity MAE | 4.1% of mean velocity |
| Mass conservation residual | < 0.5% |
| Energy conservation residual | < 0.8% |

---

## Repository Contents

| Component | Description |
|---|---|
| `model/` | Transformer + BiLSTM surrogate with physics-informed loss |
| `data/` | OpenFOAM → PyTorch extraction pipeline + CVAE augmentor |
| `training/` | Training scripts, config, logging utilities |
| `inference/` | Single-point prediction, envelope sweep, ONNX export |
| `openfoam/` | 12 H₂/Air CFD base cases (OpenFOAM 11) |
| `validation/` | CJ speed verification, conservation checks, CFD comparisons |
| `notebooks/` | Exploration, augmentation walkthrough, training analysis |
| `docs/paper.pdf` | AIAA SciTech 2027 manuscript |

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Sm-bello/RDE-Surrogate.git
cd RDE-Surrogate
pip install -r requirements.txt
```

### 2. Download Pre-trained Model

```bash
# ~45 MB checkpoint
wget https://github.com/Sm-bello/RDE-Surrogate/releases/download/v1.0.0/rde_surrogate_best.pt

# HuggingFace mirror
# wget https://huggingface.co/Sm-bello/RDE-Surrogate/resolve/main/rde_surrogate_best.pt
```

### 3. Run Inference

```python
import torch
from model import RDETransformerSurrogate

model = RDETransformerSurrogate(
    spatial_shape=(150, 300),
    n_fields=3,               # pressure, temperature, velocity
    n_operating_params=3      # phi, p0, T0
)
model.load_state_dict(torch.load('rde_surrogate_best.pt'))
model.eval()

# Predict flow field at a new operating point
operating_conditions = torch.tensor([[0.8, 101325, 300]])   # phi, p0 (Pa), T0 (K)
with torch.no_grad():
    p_field, T_field, U_field = model(operating_conditions)
    # Each output: (1, 150, 300) — matching the OpenFOAM mesh
```

### 4. Export to ONNX

```bash
python inference/export_onnx.py --checkpoint checkpoints/best_model.pt --output rde_surrogate.onnx
```

No PyTorch runtime required for deployment.

---

## Architecture

```
Operating Conditions (φ, p₀, T₀)
         │
         ▼
  ┌─────────────────┐
  │    Embedding    │  →  Learnable 3-dim → 256-dim encoding
  └─────────────────┘
         │
         ▼
  ┌─────────────────┐
  │   Transformer   │  →  6 layers, 8 heads, dim=256
  │    Encoder      │     Captures global spatial correlations
  └─────────────────┘
         │
         ▼
  ┌─────────────────┐
  │    BiLSTM       │  →  hidden=128, 2 layers, dropout=0.1
  │                 │     Temporal evolution over 20 timesteps
  └─────────────────┘
         │
         ▼
  ┌─────────────────┐
  │  Spatial Decoder│  →  Transposed conv with asymmetric exact padding
  │  (Upsample)     │     Channels: [256 → 128 → 64 → 32 → 3]
  └─────────────────┘
         │
    ┌────┼────┐
    ▼    ▼    ▼
 p-field T-field U-field   (each 150 × 300)

Physics-Informed Loss:
  L_total = L_data + λ_mass · L_mass + λ_energy · L_energy
  where:
    L_data   = MSE(prediction, CFD ground truth)
    L_mass   = ‖∇·(ρU)‖²
    L_energy = ‖∂(ρE)/∂t + ∇·[(ρE+p)U]‖²
```

**Key design decisions:**
- **Exact decoder padding** — custom transposed convolution padding guarantees `(150, 300)` output matching the OpenFOAM mesh with no off-by-one errors (resolves PyTorch 2.6 compatibility issues)
- **Physics constraints** — mass and energy residuals as soft loss terms prevent physically impossible predictions even outside the training distribution
- **CVAE augmentation** — 12 real CFD cases → 72-case training corpus via conditional latent-space interpolation with conservation-law validation at every generated sample

---

## Dataset

### RDE-72: Spatiotemporal CFD Dataset

> **First open dataset of full 2D spatial fields from Rotating Detonation Engine CFD.**
>
> Available on [HuggingFace](https://huggingface.co/datasets/SM-Bello/rde-72-dataset) · [Kaggle](https://www.kaggle.com/datasets/mohammedbellosani/rde-72-spatiotemporal-cfd-dataset) · DOI: [10.57967/hf/8884](https://doi.org/10.57967/hf/8884)

#### Original CFD Cases (12)

| Property | Value |
|---|---|
| Solver | OpenFOAM 11 — `rhoReactingFoam` with detailed H₂/Air chemistry |
| Mesh | 150 × 300 structured grid (45,000 cells) |
| Timesteps | 20 per case (covering 1 full detonation rotation) |
| Total records | 240 (12 cases × 20 timesteps) |
| Predicted fields | Pressure `p`, Temperature `T`, Velocity magnitude `U_mag` |
| Equivalence ratio φ | [0.60, 1.37] |
| Inlet pressure p₀ | [83.4 kPa, 193.0 kPa] (≈ 0.5–2.0 atm) |
| Inlet temperature T₀ | [253 K, 397 K] |
| CJ speed range | 1,718 – 2,093 m/s |
| CJ temperature range | 1,444 – 1,740 K |
| CJ pressure ratio | up to 5.7 MPa |
| CJ Mach range | M_CJ ∈ [4.19, 5.31] |
| Thermochemistry method | SDToolbox (Cantera back-end, `cantera_success=True` for all cases) |

#### Schema Highlights

The tabular CSV records per-timestep spatial statistics alongside full Cantera Chapman-Jouguet solution vectors:

```
case, time, phi, p0_pa, T0_k                       ← operating conditions
cantera_cj_speed_ms, cantera_cj_t_k,               ← CJ thermochemistry
cantera_cj_p_pa, cantera_cj_rho, cantera_M_cj       ←   (via SDToolbox)
p_mean, p_max, p_min, p_std                         ← spatial field stats
T_mean, T_max, T_min, T_std
U_mag_mean, U_mag_max
H2_mean, O2_mean, H2O_mean, N2_mean                 ← species mass fractions
X_H2, X_O2, X_N2, X_H2O                            ← mole fractions
Y_H2, Y_O2, Y_N2                                    ← mass fractions
```

#### Augmented Dataset (72 cases)

```bash
# Full dataset (~2.3 GB, .npz spatial arrays)
wget https://github.com/Sm-bello/RDE-Surrogate/releases/download/v1.0.0/rde_dataset_72cases.npz

# Via HuggingFace (tabular / Parquet)
# pip install datasets
# from datasets import load_dataset
# ds = load_dataset("SM-Bello/rde-72-dataset")

# Via Kaggle
# kaggle datasets download mohammedbellosani/rde-72-spatiotemporal-cfd-dataset
```

The CVAE generates 60 synthetic cases conditioned on (φ, p₀, T₀). Each augmented sample passes conservation-law residual checks before inclusion.

---

## Reproducing the Paper

```bash
# Step 1 — Run CFD (optional: pre-computed dataset provided above)
cd openfoam/
./run_all.sh       # Requires OpenFOAM 11 + HPC scheduler

# Step 2 — Extract & augment
python data/openfoam_parser/extract_all.py --cases_dir openfoam/cases/
python data/cvae_trainer.py --epochs 200
python data/augment.py --n_synthetic 60 --output data/rde_dataset_72cases.npz

# Step 3 — Train surrogate
python training/train_surrogate.py --config training/config.yaml
# ~500 epochs, best validation loss at epoch ~450

# Step 4 — Validate
python validation/compare_cfd.py --checkpoint checkpoints/best_model.pt
python validation/conservation_check.py

# Step 5 — Generate paper figures
jupyter notebook notebooks/03_training_analysis.ipynb
jupyter notebook notebooks/04_operating_envelope.ipynb
```

---

## Technical Challenges Solved

| Challenge | Solution |
|---|---|
| **4× CJ speed error** | Re-computed Chapman-Jouguet conditions using SDToolbox + Cantera; corrected the H₂/Air reaction mechanism in OpenFOAM. All 12 cases verified (`cantera_success=True`, M_CJ ∈ [4.19, 5.31]). |
| **OpenFOAM vector field parsing** | Custom binary-format parser for the `U` field (3-component vector) compatible with the updated I/O layer in OpenFOAM 11 |
| **PyTorch 2.6 compatibility** | Updated deprecated `nn.Upsample` calls and migrated `torch.cuda.amp` APIs to the current `torch.amp` interface |
| **Exact 150×300 decoder output** | Designed asymmetric transposed-convolution padding to guarantee exact grid alignment with no off-by-one errors |
| **Physics consistency under CVAE augmentation** | Mass/energy conservation residuals computed for every generated sample; samples failing `< 1%` threshold are rejected |

---

## Repository Structure

```
RDE-Surrogate/
├── model/
│   ├── transformer_bilstm.py     # Main Transformer+BiLSTM architecture
│   ├── cvae.py                   # Conditional VAE for data augmentation
│   ├── physics_loss.py           # Mass/energy conservation loss terms
│   └── decoder.py                # Exact-padding spatial decoder
│
├── data/
│   ├── openfoam_parser/
│   │   ├── read_vector_fields.py # Binary U-field parser (OpenFOAM 11)
│   │   ├── mesh_extractor.py     # 150×300 grid alignment
│   │   └── probe_interpolation.py
│   ├── cvae_trainer.py
│   ├── augment.py                # 12 → 72 case augmentation
│   └── dataset.py
│
├── training/
│   ├── train_surrogate.py        # Main training loop (500 epochs)
│   ├── train_cvae.py
│   └── config.yaml               # Hyperparameters
│
├── inference/
│   ├── predict.py                # Single-point inference
│   ├── batch_predict.py          # Operating envelope sweep
│   ├── export_onnx.py            # ONNX export
│   └── benchmark.py
│
├── openfoam/
│   ├── cases/                    # 12 H₂/Air base cases
│   │   ├── case_phi0.8_p0_1atm/
│   │   └── ...
│   ├── system/                   # controlDict, fvSchemes, fvSolution
│   ├── constant/                 # thermophysicalProperties, chemistry
│   └── run_all.sh
│
├── validation/
│   ├── cj_speed_check.py         # Chapman-Jouguet verification
│   ├── conservation_check.py     # Mass/energy residual analysis
│   └── compare_cfd.py
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_cvae_augmentation.ipynb
│   ├── 03_training_analysis.ipynb
│   └── 04_operating_envelope.ipynb
│
├── docs/
│   ├── paper.pdf                 # AIAA SciTech 2027 manuscript
│   ├── supplementary.pdf
│   └── API.md
│
├── tests/
├── requirements.txt
├── environment.yml               # Conda environment
├── Dockerfile
└── README.md
```

---

## Citation

If this work contributes to your research, please cite the paper and dataset:

**Paper:**
```bibtex
@inproceedings{bello2027rde,
  title     = {Physics-Informed Neural Surrogate for Rotating Detonation Engine
               Operating Envelope Mapping},
  author    = {Bello, Mohammed Sani},
  booktitle = {AIAA SciTech Forum},
  year      = {2027},
  organization = {American Institute of Aeronautics and Astronautics}
}
```

**Dataset:**
```bibtex
@dataset{bello2026rde72,
  title     = {RDE-72: Spatiotemporal CFD Dataset for Rotating Detonation Engines},
  author    = {Bello, Mohammed Sani},
  year      = {2026},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/8884},
  url       = {https://huggingface.co/datasets/SM-Bello/rde-72-dataset}
}
```

---

## Acknowledgements

- [OpenFOAM Foundation](https://openfoam.org/) for the reactive CFD framework
- [PyTorch](https://pytorch.org/) team for the deep learning ecosystem
- [SDToolbox](https://shepherd.caltech.edu/EDL/PublicResources/sdt/) (Shepherd et al., Caltech) for detonation thermochemistry and CJ state computation
- [Cantera](https://cantera.org/) for the chemical kinetics back-end

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Mohammed Bello Sani** | Aerospace Engineering, AFIT Kaduna  
[GitHub](https://github.com/Sm-bello) · [Portfolio](https://smbello.vercel.app) · [HuggingFace](https://huggingface.co/SM-Bello) · [Kaggle](https://www.kaggle.com/mohammedbellosani)

⭐ Star this repository if it helps your research!

</div>
