<div align="center">

# RDE-PHM-Benchmark  
**A Public CFD-Derived Benchmark for Rotating Detonation Engine Health Monitoring**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Kaggle Dataset](https://img.shields.io/badge/Dataset-Kaggle-blue)](https://www.kaggle.com/dsv/16243887)
[![AIAA SciTech 2027](https://img.shields.io/badge/Paper-AIAA_SciTech_2027-orange)](https://github.com/Sm-bello/RDE-PHM-Benchmark/blob/main/docs/AIAA_SciTech_2027.pdf)

</div>

### 🔥 First Open Benchmark for RDE Prognostics & Health Monitoring (PHM)

Rotating Detonation Engines promise up to **+25% efficiency** over conventional engines, but their extreme operating conditions (tens of kHz pressure loading) create severe high-cycle fatigue challenges.

This repository releases the **first public dataset and baselines** for machine-learning-based health monitoring of RDEs.

**Paper**: [A Public CFD-Derived Benchmark and Data-Fidelity Quantification for Rotating Detonation Engine Health Monitoring](https://github.com/Sm-bello/RDE-PHM-Benchmark/blob/main/docs/paper.pdf) — AIAA SciTech Forum 2027

---

### 📊 Dataset (Kaggle)
- **Name**: PHI-Twin: RDE Pressure Data for RUL Prognosis
- **Link**: [https://www.kaggle.com/dsv/16243887](https://www.kaggle.com/dsv/16243887)
- **Content**: 1,490 labelled pressure windows (512 timesteps × 24 probes @ 1 MHz)
- **Regimes**: `quench`, `pre_quench`, `stable_1wave`, `transition`
- **Fuel**: H₂/Air
- **Format**: Clean `.npz` + metadata + example loaders

---

### Key Contributions
- First open RDE PHM benchmark dataset
- Quantified **data-fidelity ceiling** (F₁ ≈ 0.30 for 3-class, 0.64 for binary healthy/unhealthy)
- Strong baseline implementations (Linear SVC, CNN-BiLSTM, Mixture-of-Experts)
- Clear documentation of why current low-fidelity CFD limits fine-grained classification

---

### Repository Structure
```bash
RDE-PHM-Benchmark/
├── data/                  # Sample data + loaders (full dataset on Kaggle)
├── baselines/
│   ├── linear/            # Hand-crafted features + SVC
│   ├── cnnbilstm/         # CNN-BiLSTM + physics-informed loss
│   └── moe/               # Mixture-of-Experts binary specialists
├── notebooks/             # Exploratory analysis & figure generation
├── openfoam/              # CFD case files (OpenFOAM 11)
├── figures/               # High-quality figures from the paper
├── docs/
│   ├── paper.pdf
│   └── AIAA_SciTech_2027.pdf
├── requirements.txt
├── LICENSE
└── README.md
