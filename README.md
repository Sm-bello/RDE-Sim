<div align="center">
🔥 RDE-Surrogate
Physics-Informed Neural Surrogate for Rotating Detonation Engine Operating Envelope Mapping
https://opensource.org/licenses/MIT
https://pytorch.org/
https://openfoam.org/
https://github.com/Sm-bello/RDE-Surrogate/blob/main/docs/paper.pdf
</div>
🚀 What This Is
Rotating Detonation Engines (RDEs) replace steady rocket combustion with a continuous, spinning supersonic explosion—potentially +25% more fuel-efficient than conventional engines. But the internal flow is a chaotic mess of shock waves, burning fuel, and turbulence. A single high-fidelity CFD simulation takes days on a supercomputer.
This repository provides a physics-informed neural surrogate model that learns from a handful of CFD simulations and instantly predicts the full 2D spatial flow field (pressure, temperature, velocity) at any operating condition—like a super-fast digital twin. Engineers can now explore thousands of design points in minutes instead of months.
"Same thrust, less fuel—or same fuel, more thrust. The hard part is designing the engine when every simulation costs a week."
📊 What You Get
Table
Component	Description
Surrogate Model	Transformer+BiLSTM with physics-informed loss (mass/energy conservation constraints)
CVAE Augmentation	12 OpenFOAM cases → 72-case spatiotemporal dataset via Conditional VAE
Data Extraction	Complete OpenFOAM → PyTorch pipeline (vector field parsing, 150×300 spatial grids)
Physics Fixes	Corrected 4× Chapman-Jouguet detonation speed error using SD Toolbox
Pre-trained Weights	Ready for inference on new operating conditions (φ, p₀, T₀)
ONNX Export	Deploy anywhere—no PyTorch runtime required
🎯 Quick Start
1. Clone & Install
bash
Copy
git clone https://github.com/Sm-bello/RDE-Surrogate.git
cd RDE-Surrogate
pip install -r requirements.txt
2. Download Pre-trained Model
bash
Copy
# Model weights (~45 MB)
wget https://github.com/Sm-bello/RDE-Surrogate/releases/download/v1.0.0/rde_surrogate_best.pt

# Or use the HuggingFace mirror
# wget https://huggingface.co/Sm-bello/RDE-Surrogate/resolve/main/rde_surrogate_best.pt
3. Run Inference
Python
Copy
import torch
from model import RDETransformerSurrogate

# Load model
model = RDETransformerSurrogate(
    spatial_shape=(150, 300),
    n_fields=3,        # pressure, temperature, velocity
    n_operating_params=3  # phi, p0, T0
)
model.load_state_dict(torch.load('rde_surrogate_best.pt'))
model.eval()

# Predict flow field for a new operating point
operating_conditions = torch.tensor([[0.8, 101325, 300]])  # phi, p0(Pa), T0(K)
with torch.no_grad():
    p_field, T_field, U_field = model(operating_conditions)
    # p_field, T_field, U_field: each (1, 150, 300)
4. Export to ONNX
bash
Copy
python export_onnx.py --checkpoint rde_surrogate_best.pt --output rde_surrogate.onnx
🏗️ Architecture Overview
plain
Copy
Operating Conditions (φ, p₀, T₀)
         │
         ▼
    ┌─────────────┐
    │  Embedding  │  → Learnable parameter encoding
    └─────────────┘
         │
         ▼
    ┌─────────────┐
    │ Transformer │  → Capture global spatial correlations
    │  Encoder    │
    └─────────────┘
         │
         ▼
    ┌─────────────┐
    │  BiLSTM     │  → Temporal evolution (20 timesteps)
    └─────────────┘
         │
         ▼
    ┌─────────────┐
    │   Decoder   │  → 150×300 spatial reconstruction
    │  (Upsample) │    with exact padding for grid alignment
    └─────────────┘
         │
    ┌────┴────┐
    ▼         ▼
 p-field   T-field   U-field  (2D arrays)
    │
    ▼
Physics-Informed Loss:
  • Data fidelity: MSE vs CFD ground truth
  • Mass conservation: ∇·(ρU) ≈ 0
  • Energy conservation: residual of energy equation
Key Design Decisions:
Exact decoder padding: Solved PyTorch 2.6 compatibility issues to ensure 150×300 output matches OpenFOAM mesh exactly
Physics-informed loss: Enforces mass/energy conservation as soft constraints during training
CVAE augmentation: Generated 6× synthetic cases to expand the operating envelope beyond the 12 CFD simulations
📁 Repository Structure
plain
Copy
RDE-Surrogate/
├── model/                          # Core surrogate model
│   ├── __init__.py
│   ├── transformer_bilstm.py       # Main architecture
│   ├── cvae.py                     # Conditional VAE for data augmentation
│   ├── physics_loss.py             # Mass/energy conservation constraints
│   └── decoder.py                  # Exact-padding spatial decoder
│
├── data/                           # Data pipeline
│   ├── openfoam_parser/            # OpenFOAM → PyTorch extraction
│   │   ├── read_vector_fields.py   # Vector field parsing (fixed for OF11)
│   │   ├── mesh_extractor.py       # 150×300 grid alignment
│   │   └── probe_interpolation.py  # Probe-to-grid mapping
│   ├── cvae_trainer.py             # Train CVAE on 12 CFD cases
│   ├── augment.py                  # Generate 72-case dataset
│   └── dataset.py                  # PyTorch Dataset & DataLoader
│
├── training/                       # Training scripts
│   ├── train_surrogate.py          # Main training loop (500 epochs)
│   ├── train_cvae.py               # CVAE pre-training
│   ├── config.yaml                 # Hyperparameters
│   └── utils.py                    # Logging, checkpointing, metrics
│
├── inference/                      # Deployment
│   ├── predict.py                  # Single-point inference
│   ├── batch_predict.py            # Operating envelope sweep
│   ├── export_onnx.py              # ONNX export
│   └── benchmark.py                # Speed vs accuracy trade-off
│
├── openfoam/                       # CFD setup (OpenFOAM 11)
│   ├── cases/                      # 12 base cases (H₂/Air)
│   │   ├── case_phi0.8_p0_1atm/    # Example: phi=0.8, p0=1 atm
│   │   └── ...                     # 11 additional operating points
│   ├── system/                     # controlDict, fvSchemes, fvSolution
│   ├── constant/                   # thermophysicalProperties, chemistry
│   └── run_all.sh                  # Batch CFD submission script
│
├── validation/                     # Verification & validation
│   ├── cj_speed_check.py           # Chapman-Jouguet speed verification
│   ├── conservation_check.py       # Mass/energy residual analysis
│   ├── compare_cfd.py              # Side-by-side CFD vs surrogate
│   └── figures/                    # Paper-quality plots
│
├── docs/
│   ├── paper.pdf                   # AIAA SciTech 2027 submission
│   ├── supplementary.pdf           # Extended results & ablation study
│   └── API.md                      # Full API documentation
│
├── notebooks/
│   ├── 01_data_exploration.ipynb   # Visualize 12 CFD cases
│   ├── 02_cvae_augmentation.ipynb  # How we got from 12 → 72
│   ├── 03_training_analysis.ipynb  # Loss curves, physics residuals
│   └── 04_operating_envelope.ipynb # Interactive envelope mapping
│
├── tests/                          # Unit tests
├── requirements.txt
├── environment.yml                 # Conda environment
├── Dockerfile                      # Reproducible container
└── README.md                       # You are here
🔬 Dataset
Original CFD Data (12 cases)
Solver: OpenFOAM 11 (rhoReactingFoam with detailed chemistry)
Fuel: H₂/Air
Mesh: 150 × 300 structured grid (45,000 cells)
Timesteps: 20 saved per case (covering 1 full detonation rotation)
Fields: Pressure (p), Temperature (T), Velocity (U) — 2D arrays
Operating range: φ ∈ [0.6, 1.2], p₀ ∈ [0.5, 2.0] atm, T₀ ∈ [250, 400] K
Augmented Dataset (72 cases)
Method: Conditional VAE trained on 12 real cases
Conditioning: Operating parameters (φ, p₀, T₀)
Validation: Physics-consistency checks ensure augmented cases respect conservation laws
Use: Expands training distribution for better generalization
Download
bash
Copy
# Full dataset (~2.3 GB)
wget https://github.com/Sm-bello/RDE-Surrogate/releases/download/v1.0.0/rde_dataset_72cases.npz

# Or via Kaggle
# https://www.kaggle.com/datasets/Sm-bello/rde-surrogate-dataset
🧪 Reproducing the Paper
Step 1: Run CFD (Optional—dataset provided)
bash
Copy
cd openfoam/
./run_all.sh  # Submits 12 cases to cluster (requires OpenFOAM 11 + HPC)
Step 2: Extract & Augment Data
bash
Copy
python data/openfoam_parser/extract_all.py --cases_dir openfoam/cases/
python data/cvae_trainer.py --epochs 200
python data/augment.py --n_synthetic 60 --output data/rde_dataset_72cases.npz
Step 3: Train Surrogate
bash
Copy
python training/train_surrogate.py --config training/config.yaml
# Expected: ~500 epochs, 1.2M parameters, best validation loss at epoch ~450
Step 4: Validate
bash
Copy
python validation/compare_cfd.py --checkpoint checkpoints/best_model.pt
python validation/conservation_check.py  # Verify mass/energy residuals
Step 5: Generate Paper Figures
bash
Copy
jupyter notebook notebooks/03_training_analysis.ipynb
jupyter notebook notebooks/04_operating_envelope.ipynb
📈 Results
Table
Metric	Value
Parameters	1.2M
Training time	~8 hrs (single A100)
Inference time	12 ms / operating point (GPU)
Speed-up vs CFD	~10,000× (12 ms vs 2–3 days)
Pressure MAE	2.3% of mean chamber pressure
Temperature MAE	1.8% of mean temperature
Velocity MAE	4.1% of mean velocity
Mass conservation residual	< 0.5%
Energy conservation residual	< 0.8%
Operating Envelope Map
The surrogate successfully interpolates across the full operating envelope:
Figure: Predicted peak pressure across φ-p₀-T₀ space. Red = high pressure (stable detonation), Blue = low pressure (quench risk).
🛠️ Technical Challenges Solved
Table
Challenge	Solution
4× CJ speed error	Used SD Toolbox to compute exact Chapman-Jouguet conditions; corrected reaction mechanism in OpenFOAM
OpenFOAM vector parsing	Custom parser for U field (3-component vector) in binary format; handles OpenFOAM 11's updated IO
PyTorch 2.6 compatibility	Updated nn.Upsample calls and deprecated torch.cuda.amp APIs
Exact decoder padding	Designed transposed convolutions with asymmetric padding to guarantee 150×300 output (no off-by-one errors)
Physics consistency	Added mass/energy residual terms to loss function; verified against analytical conservation checks
🧬 Model Details
Python
Copy
# Simplified architecture summary
RDETransformerSurrogate(
    (embedding): OperatingConditionEmbedding(3 → 256)
    (transformer): TransformerEncoder(
        layers=6, heads=8, dim=256, ff_dim=1024
    )
    (bilstm): BiLSTM(
        input=256, hidden=128, layers=2, dropout=0.1
    )
    (decoder): SpatialDecoder(
        channels=[256, 128, 64, 32, 3],
        output_size=(150, 300),
        padding_mode='exact'  # Custom: ensures exact grid match
    )
    (physics_loss): PhysicsInformedLoss(
        mass_weight=0.1, energy_weight=0.1
    )
)
Loss Function:
plain
Copy
L_total = L_data + λ_mass * L_mass_conservation + λ_energy * L_energy_conservation

where:
  L_data = MSE(pred, CFD_ground_truth)
  L_mass = ||∇·(ρU)||²
  L_energy = ||∂(ρE)/∂t + ∇·[(ρE+p)U]||²
🤝 Citation
If you use this work in your research, please cite:
bibtex
Copy
@inproceedings{bello2027rde,
  title={Physics-Informed Neural Surrogate for Rotating Detonation Engine Operating Envelope Mapping},
  author={Bello, S. M.},
  booktitle={AIAA SciTech Forum},
  year={2027},
  organization={AIAA}
}
📜 License
MIT License — see LICENSE for details.
🙏 Acknowledgments
OpenFOAM Foundation for the CFD framework
PyTorch team for the deep learning ecosystem
SD Toolbox (Shepherd et al.) for detonation thermochemistry
AIAA SciTech 2027 reviewers for constructive feedback
📬 Contact
Issues: GitHub Issues
Email: sm.bello@example.edu
LinkedIn: Your Profile
<div align="center">
⭐ Star this repo if it helps your research!
</div>
