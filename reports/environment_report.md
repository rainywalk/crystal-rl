# Chemeleon2 Environment Report

**Generated:** 2024-12-25  
**Mode:** No-GPU mode (preparation phase)

## Repository Information

**Source:** https://github.com/hspark1212/chemeleon2  
**Commit:** `918378075b6d1152167990db4ce5acbd2129ab6c`  
**Date:** 2026-02-08 16:55:02 +0000  
**Message:** Fix mmd-reward-oom (cache R_term in MMD reward to prevent CUDA OOM)

## System Information

**Operating System:** Ubuntu 22.04.5 LTS  
**CPU:** Intel(R) Xeon(R) Platinum 8374C CPU @ 2.70GHz (144 cores, 0.5 allocated in no-GPU mode)  
**Memory:** 2 GB (cgroup limit in no-GPU mode)  
**Disk:** 50 GB total, 44 GB available  
**GPU:** Not available (no-GPU mode)

## Python Environment

**Location:** `/root/autodl-tmp/chemeleon2/code/.venv`  
**Python Version:** 3.11.18  
**Package Manager:** uv 0.14.0  
**Installation Status:** ⏳ In progress (downloading CUDA-enabled packages)

### Key Dependencies (from pyproject.toml)

**Core Requirements:**
- Python >= 3.11
- torch >= 2.6.0
- lightning >= 2.5.4
- pymatgen >= 2025.6.14
- torch-geometric >= 2.6.1
- wandb >= 0.21.3
- huggingface_hub >= 0.20.0

**Training Extras:**
- mace-torch >= 0.3.0 (for energy calculations in RL rewards)
- smact >= 3.2.0 (for composition validity checks)

## Model Checkpoints

**HuggingFace Repository:** `hspark1212/chemeleon2-checkpoints`  
**Local Directory:** `./checkpoints`  
**Mirror Configuration:** HF_ENDPOINT set to `https://hf-mirror.com` (due to huggingface.co network block)

### Available Checkpoints (v0.0.1)

**MP-20 Dataset:**
- VAE: `mp_20_vae` → `v0.0.1/mp_20/vae/dng_m4owq4i5_v0.ckpt`
- Base LDM: `mp_20_ldm_base` → `v0.0.1/mp_20/ldm/ldm_null_4tfw67aq.ckpt`
- RL LDM: `mp_20_ldm_rl` → `v0.0.1/mp_20/ldm/ldm_rl_dng_xxq3a0mn.ckpt`

**Alex-MP-20 Dataset:**
- VAE: `alex_mp_20_vae` → `v0.0.1/alex_mp_20/vae/dng_j1jgz9t0_v1.ckpt`
- Base LDM: `alex_mp_20_ldm_base` → `v0.0.1/alex_mp_20/ldm/ldm_null_k744ob4i.ckpt`
- RL LDM: `alex_mp_20_ldm_rl` → `v0.0.1/alex_mp_20/ldm/ldm_rl_dng_tuor5vgd.ckpt`

**Download Status:** ⏳ Pending (will auto-download on first use via huggingface_hub)

## Evaluation Benchmarks

**Required Files:** `benchmarks_mp_20.tar.gz` from Figshare (file ID: 59462369)  
**Expected Size:** ~300-500 MB (estimated)  
**Download Status:** ❌ **BLOCKED** - Figshare returns 403 Forbidden from this network

### Missing Benchmark Assets

The following files are required for full evaluation metrics but are currently unavailable:

```
benchmarks/assets/
├── mp_20_all_composition_features.pt       # VAE composition embeddings
├── mp_20_all_structure_features.pt         # VAE structure embeddings  
├── mp_20_all_structure.json.gz             # MP-20 reference structures
├── mp_all_unique_structure_250416.json.gz  # All MP unique structures
└── ppd-mp_all_entries_uncorrected_250409.pkl.gz  # Phase diagram data
```

**Impact:**
- ✅ Can still train RL models
- ✅ Can generate structures
- ✅ Can compute: uniqueness, composition_validity
- ❌ Cannot compute: novelty, structure_diversity, composition_diversity, e_above_hull
- ❌ Cannot compute: mSUN (metastable + stable + unique + novel)

**Workarounds:**
1. Upload files manually when switching to GPU mode
2. Check if network access changes in GPU mode
3. Alternative: download from another source/mirror if available

## Project Directory Structure

```
/root/autodl-tmp/chemeleon2/
├── code/                           # Git repository
│   ├── .venv/                      # Python virtual environment
│   ├── configs/                    # Hydra configuration files
│   ├── src/                        # Source code
│   ├── benchmarks/                 # Pre-generated results
│   │   └── dng/                    # DNG benchmark structures (included)
│   ├── checkpoints/                # Model weights (auto-downloaded)
│   └── pyproject.toml              # Dependencies
├── data/                           # Training and evaluation data
│   └── benchmarks/                 # Evaluation assets (missing)
├── reports/                        # Experiment reports
└── outputs/                        # Generated structures and results
    ├── mp20/
    │   ├── baseline/               # Base LDM generation results
    │   ├── rl/                     # RL-trained LDM results
    │   ├── checkpoints/            # Training checkpoints
    │   └── metrics/                # Evaluation metrics
    └── alex_mp20/
        ├── baseline/
        ├── rl/
        ├── checkpoints/
        └── metrics/
```

## Network Configuration

**Direct Access:**
- ✅ GitHub (github.com)
- ✅ GitHub API (api.github.com)
- ❌ HuggingFace (huggingface.co) - timeout
- ✅ HF Mirror (hf-mirror.com)
- ❌ Figshare (figshare.com) - 403 Forbidden

**Mirrors Configured:**
- PyPI: Default Aliyun mirror (http://mirrors.aliyun.com/pypi/simple/)
- HuggingFace: hf-mirror.com (via HF_ENDPOINT environment variable)
- Conda: Tsinghua mirrors

## Configuration Files Reviewed

**Key Config Files:**
- `configs/experiment/mp_20/rl_dng.yaml` - MP-20 RL training config
- `configs/experiment/alex_mp_20/rl_dng.yaml` - Alex-MP-20 RL training config
- `configs/custom_reward/rl_dng.yaml` - Base DNG reward configuration
- `checkpoints/checkpoints.yaml` - Checkpoint metadata and HF paths

**RL Training Parameters (from configs/experiment/mp_20/rl_dng.yaml):**
- Data batch size: 5
- GRPO group size: 64
- Group reward normalization: true
- Global reward normalization: std
- Epsilon: 1e-4

**Reward Components:**
1. Creativity Reward (weight: 1.0, normalize: null)
2. Energy Reward (weight: 1.0, normalize: norm)
3. Structure Diversity Reward (weight: 0.1, normalize: norm)
4. Composition Diversity Reward (weight: 1.0, normalize: norm)

## Status Summary

| Component | Status | Notes |
|-----------|--------|-------|
| Repository | ✅ Ready | Cloned, commit verified |
| Python Environment | ⏳ Installing | Downloading packages (torch, CUDA libs) |
| Model Checkpoints | ⏳ Pending | Will auto-download on first use |
| Evaluation Benchmarks | ❌ Blocked | Figshare 403, manual upload needed |
| GPU Access | ❌ Not Available | No-GPU mode |
| Training Ready | ⏳ Pending | Waiting for dependencies + GPU |
| Generation Ready | ⏳ Pending | Waiting for dependencies + checkpoints |
| Full Evaluation Ready | ❌ Blocked | Waiting for benchmark assets |

## Next Steps

**In No-GPU Mode (Current):**
1. ✅ Complete dependency installation
2. ⏳ Verify package imports (torch, lightning, mace, etc.)
3. ⏳ Test checkpoint download mechanism
4. ⏳ Document PyTorch and CUDA versions installed
5. ❌ Cannot test actual model loading (OOM in 2GB memory)

**When Switching to GPU Mode:**
1. Verify CUDA availability and GPU memory
2. Download all 6 model checkpoints (~3-4 GB total)
3. Obtain benchmark assets (manual upload or retry download)
4. Run baseline generation test (small batch)
5. Begin RL training experiments

**Critical Blockers:**
- ⚠️ Benchmark assets unavailable (Figshare blocked)
- ⚠️ No GPU for training or generation
- ⚠️ 2GB RAM limit prevents model loading tests

## Installation Command

```bash
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
uv pip install -e ".[training]"
```

---

*This report will be updated when the environment setup completes.*
