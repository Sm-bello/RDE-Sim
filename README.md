<div align="center">

# 🔥 RDE-Sim

### Computational Simulation of a Rotating Detonation Engine

[![Status](https://img.shields.io/badge/Status-In_Progress-orange?style=flat-square)](.)
[![Stack](https://img.shields.io/badge/Stack-Python_|_OpenFOAM_|_Cantera_|_MATLAB-blue?style=flat-square)](.)
[![Domain](https://img.shields.io/badge/Domain-Advanced_Propulsion-red?style=flat-square)](.)
[![Author](https://img.shields.io/badge/Author-Sm--bello-black?style=flat-square)](https://github.com/Sm-bello)

</div>

---

## What This Is

A computational simulation framework for a **Rotating Detonation Engine (RDE)** — a next-generation propulsion concept that replaces conventional deflagrative combustion (subsonic, constant-pressure burning used in every jet engine today) with **detonative combustion**: a self-sustaining supersonic shock wave that rotates continuously inside an annular channel.

The thermodynamic backbone is the **Humphrey Cycle** (constant-volume combustion), which is theoretically up to **25% more efficient** than the Brayton Cycle governing all modern turbofans. This is not incremental — it is a generational leap.

---

## Why This Matters

| Metric | Conventional Engine | RDE (Theoretical) |
|---|---|---|
| Combustion cycle | Brayton (constant pressure) | Humphrey (constant volume) |
| Efficiency gain | Baseline | Up to +25% |
| Thrust | Baseline | Up to +10% |
| Moving parts | Many | None in combustion zone |
| Acoustic instability risk | High | Lower |

> **Industry signal:** GE Aerospace + Lockheed Martin (Jan 2026) announced a joint RDE-powered hypersonic missile program. Pratt & Whitney completed extreme-condition RDE tests in March 2025. Venus Aerospace flew the first US RDE flight test in 2025. The market is moving — fast.

---

## Simulation Approach

This project uses a **simulation-first methodology**, the same approach used by NASA Glenn, AFRL, and Venus Aerospace before any hardware is built.

```
Thermodynamic Cycle Model (MATLAB / NASA CEA)
        ↓
Chemical Kinetics (Cantera — H₂/air or CH₄/O₂ detonation chemistry)
        ↓
Detonation Wave CFD (OpenFOAM — reactingFoam solver)
        ↓
ML-Assisted Wave Stability Analysis (CNN-BiLSTM on pressure traces)
        ↓
Validation against published AFRL / NASA experimental datasets
```

---

## Tech Stack

| Tool | Role |
|---|---|
| `Cantera` (Python) | Chemical kinetics — detonation chemistry |
| `OpenFOAM` (WSL2/Ubuntu) | CFD — detonation wave simulation |
| `NASA CEA` | Thermodynamic cycle analysis (Humphrey vs Brayton) |
| `MATLAB / Simscape` | 0-D/1-D thermodynamic modelling |
| `Python / PyTorch` | CNN-BiLSTM for wave stability classification |
| `Published AFRL/NASA datasets` | Experimental validation |

---

## Project Structure

```
RDE-Sim/
├── thermodynamics/       # Humphrey cycle models, CEA outputs
├── cantera/              # Combustion chemistry scripts
├── openfoam/             # CFD case files (reactingFoam)
├── ml_stability/         # CNN-BiLSTM pressure trace classifier
├── validation/           # Comparison against experimental data
├── notebooks/            # Exploratory analysis
└── docs/                 # Literature, references, notes
```

---

## Status

- [ ] Thermodynamic cycle model (Humphrey vs Brayton comparison)
- [ ] Cantera H₂/air detonation chemistry setup
- [ ] OpenFOAM reactingFoam case — 2D annular channel
- [ ] CNN-BiLSTM detonation wave stability classifier
- [ ] Validation against AFRL pressure trace data
- [ ] AIAA SciTech 2027 abstract submission

---

## Target Publication

**AIAA SciTech Forum 2027** | Abstract deadline: May 21, 2026

---

## Author

**Bello** | Aerospace & AI Engineer | [@Sm-bello](https://github.com/Sm-bello)

*Part of the PHI Research Portfolio — physics-informed AI for advanced aerospace systems.*
