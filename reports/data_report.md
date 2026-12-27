# Chemeleon2 Data Report

**Generated:** 2024-12-25  
**Purpose:** Document data requirements, availability, and blockers for reproduction

---

## 1. Training Data

### Not Required for This Reproduction

According to the reproduction plan, we are **NOT** retraining the VAE or base LDM models. We will:
- Load pre-trained VAE checkpoints
- Load pre-trained base LDM checkpoints
- Fine-tune LDM with GRPO (RL training)

**Conclusion:** No training dataset download required. RL training generates structures on-the-fly.

---

## 2. Model Checkpoints

### 2.1 Source

**HuggingFace Repository:** https://huggingface.co/hspark1212/chemeleon2-checkpoints  
**Version:** v0.0.1  
**Total Size:** ~3-4 GB (estimated, 6 checkpoints)

### 2.2 Checkpoint Inventory

#### MP-20 Models

| Component | Name | Filename | HF Path | Description |
|-----------|------|----------|---------|-------------|
| VAE | `mp_20_vae` | dng_m4owq4i5_v0.ckpt | v0.0.1/mp_20/vae/dng_m4owq4i5_v0.ckpt | VAE trained on MP-20 |
| Base LDM | `mp_20_ldm_base` | ldm_null_4tfw67aq.ckpt | v0.0.1/mp_20/ldm/ldm_null_4tfw67aq.ckpt | Base diffusion model |
| RL LDM | `mp_20_ldm_rl` | ldm_rl_dng_xxq3a0mn.ckpt | v0.0.1/mp_20/ldm/ldm_rl_dng_xxq3a0mn.ckpt | RL-trained model (reference) |

#### Alex-MP-20 Models

| Component | Name | Filename | HF Path | Description |
|-----------|------|----------|---------|-------------|
| VAE | `alex_mp_20_vae` | dng_j1jgz9t0_v1.ckpt | v0.0.1/alex_mp_20/vae/dng_j1jgz9t0_v1.ckpt | VAE trained on Alex-MP-20 |
| Base LDM | `alex_mp_20_ldm_base` | ldm_null_k744ob4i.ckpt | v0.0.1/alex_mp_20/ldm/ldm_null_k744ob4i.ckpt | Base diffusion model |
| RL LDM | `alex_mp_20_ldm_rl` | ldm_rl_dng_tuor5vgd.ckpt | v0.0.1/alex_mp_20/ldm/ldm_rl_dng_tuor5vgd.ckpt | RL-trained model (reference) |

### 2.3 Download Mechanism

**Method:** Automatic download via `huggingface_hub.hf_hub_download()`  
**Trigger:** First use with `${hub:checkpoint_name}` resolver in config  
**Cache Location:** `./checkpoints/` (relative to project root)

**Network Issue:** Direct access to huggingface.co is **blocked** (timeout)  
**Solution:** Use HF mirror via `export HF_ENDPOINT=https://hf-mirror.com`

### 2.4 Usage in Experiments

**Baseline Generation (Experiment 1):**
- Load: `mp_20_vae` + `mp_20_ldm_base`
- Load: `alex_mp_20_vae` + `alex_mp_20_ldm_base`
- Also load RL checkpoints for validation testing

**RL Training (Experiment 2):**
- Initialize from: `mp_20_vae` (frozen) + `mp_20_ldm_base` (trainable)
- Initialize from: `alex_mp_20_vae` (frozen) + `alex_mp_20_ldm_base` (trainable)

**Final Generation (Experiment 3):**
- Load: Our trained RL checkpoints from Experiment 2

**Status:** ⏳ Will download on first use (requires GPU mode and completed environment)

---

## 3. Evaluation Benchmarks

### 3.1 Required Files

**Source:** Figshare  
**URL:** https://figshare.com/ndownloader/files/59462369  
**Package:** `benchmarks_mp_20.tar.gz`  
**Article:** https://figshare.com/articles/dataset/Assets_for_implementation_benchmarking_in_Chemeleon2_repo_https_github_com_hspark1212_chemeleon2_/30589436

### 3.2 Expected Contents

After extraction to `benchmarks/assets/`:

```
benchmarks/assets/
├── mp_20_all_composition_features.pt              # Torch tensor, VAE composition embeddings
├── mp_20_all_structure_features.pt                # Torch tensor, VAE structure embeddings
├── mp_20_all_structure.json.gz                    # MP-20 reference structures (~45k)
├── mp_all_unique_structure_250416.json.gz         # All MP unique structures (~149k)
└── ppd-mp_all_entries_uncorrected_250409.pkl.gz   # Pickled PatchedPhaseDiagram
```

**Estimated Total Size:** 300-500 MB (compressed)

### 3.3 Usage in Evaluation

| Metric | Requires | File(s) Used |
|--------|----------|--------------|
| Unique | None | (computed within generated set) |
| Novel | Reference structures | `mp_20_all_structure.json.gz` or `mp_all_unique_structure_250416.json.gz` |
| E Above Hull | Phase diagram | `ppd-mp_all_entries_uncorrected_250409.pkl.gz` |
| Metastability | Phase diagram + threshold | `ppd-mp_all_entries_uncorrected_250409.pkl.gz` |
| Stability | Phase diagram + threshold | `ppd-mp_all_entries_uncorrected_250409.pkl.gz` |
| Composition Validity | None | (SMACT check, no reference data) |
| Structure Diversity | VAE embeddings | `mp_20_all_structure_features.pt` |
| Composition Diversity | VAE embeddings | `mp_20_all_composition_features.pt` |
| **mSUN** | All above | All files (metastable + stable + unique + novel) |

### 3.4 Download Status: **BLOCKED** ❌

**Problem:** Figshare returns `403 Forbidden` from AutoDL network

**Evidence:**
```bash
$ curl -I https://figshare.com/ndownloader/files/59462369
HTTP/2 403 
server: awselb/2.0

$ curl -I https://ndownloader.figshare.com/files/59462369
HTTP/2 403

$ curl -I https://s3-eu-west-1.amazonaws.com/pfigshare-u-files/59462369
HTTP/1.1 403 Forbidden
Server: AmazonS3
```

**Root Cause:** Figshare and its S3 backend are blocked from Chinese cloud provider networks (common issue)

### 3.5 Impact Analysis

**Can Still Do:**
- ✅ Install environment
- ✅ Download model checkpoints (via HF mirror)
- ✅ Run RL training (generates structures, computes rewards)
- ✅ Generate 10,000 structures per model
- ✅ Save generated structures
- ✅ Compute basic metrics: Uniqueness, Composition Validity

**Cannot Do Without Benchmarks:**
- ❌ Compute Novelty (needs reference structures)
- ❌ Compute E Above Hull (needs phase diagram)
- ❌ Compute Metastability/Stability (needs phase diagram)
- ❌ Compute Structure Diversity (needs reference embeddings)
- ❌ Compute Composition Diversity (needs reference embeddings)
- ❌ **Compute mSUN** (needs all above)
- ❌ Compare with paper results (incomplete metrics)

**Training Impact:** ⚠️ **Significant**

The RL training **reward function** uses these evaluation components:
- **Creativity Reward:** Requires uniqueness + novelty → **needs reference structures**
- **Energy Reward:** Requires MACE energy calculations → **works without benchmarks**
- **Structure Diversity Reward:** Requires structure embeddings → **needs `mp_20_all_structure_features.pt`**
- **Composition Diversity Reward:** Requires composition embeddings → **needs `mp_20_all_composition_features.pt`**

**Conclusion:** ⚠️ RL training **will fail** without at least the feature files for diversity rewards.

### 3.6 Workarounds

**Option 1: Manual Upload (Recommended)**
1. Download `benchmarks_mp_20.tar.gz` from Figshare using a different network
2. Upload to AutoDL via web interface or SCP
3. Extract to `benchmarks/assets/`

**Option 2: Alternative Source**
- Check if author can provide via Google Drive, Baidu Pan, or other China-accessible CDN
- Check if files are mirrored elsewhere

**Option 3: Generate Reference Features**
- Requires MP-20 dataset CSV files
- Requires loading VAE checkpoint
- Encode all MP-20 structures to generate features
- More complex, time-consuming, may not match official features exactly

**Option 4: Partial Reproduction**
- Train with Energy Reward only (remove diversity rewards)
- Skip Creativity Reward (requires novelty checking)
- Limits reproducibility and comparison with paper

**Recommendation:** Pursue Option 1 when switching to GPU mode. Check if network access or upload capability improves.

---

## 4. Alex-MP-20 Reference Data

### 4.1 Requirement

For Alex-MP-20 RL training, the reward functions need:
- Alex-MP-20 reference structures (for novelty)
- Alex-MP-20 structure/composition features (for diversity)
- Alex-MP-20 phase diagram (for energy above hull)

### 4.2 Status

**Unknown:** The `benchmarks_mp_20.tar.gz` package name suggests it only contains MP-20 assets.

**Investigation Needed:**
1. Check if Alex-MP-20 assets are included in the same package
2. Check `benchmarks/README.md` for Alex-MP-20 asset generation instructions
3. May require separate download or generation from Alexandria database

**Current Plan:**
1. First complete MP-20 reproduction
2. Then investigate Alex-MP-20 data requirements
3. If unavailable, focus MP-20 results only

---

## 5. Pre-generated Benchmark Structures

### 5.1 Available in Repository

The repository includes pre-generated structures from the paper:

```
benchmarks/dng/
├── chemeleon2_rl_dng_mp_20.json.gz       # 10k structures, 6.7 MB
└── chemeleon2_rl_dng_alex_mp_20.json.gz  # 10k structures, 6.6 MB
```

**Purpose:**
- Validate evaluation pipeline against known results
- Compare our generated structures with paper's structures
- Verify metric calculations are correct

**Usage:**
```python
from monty.serialization import loadfn
structures = loadfn("benchmarks/dng/chemeleon2_rl_dng_mp_20.json.gz")
# structures is a list of pymatgen Structure objects
```

**Status:** ✅ Available locally

---

## 6. Data Acquisition Summary

| Data Type | Required For | Status | Blocker |
|-----------|--------------|--------|---------|
| Training Data | VAE/LDM training | ⊗ Not needed | Using pre-trained models |
| MP-20 VAE checkpoint | All experiments | ⏳ Pending | Auto-download when ready |
| MP-20 Base LDM | All experiments | ⏳ Pending | Auto-download when ready |
| MP-20 RL LDM | Validation | ⏳ Pending | Auto-download when ready |
| Alex-MP-20 VAE | All experiments | ⏳ Pending | Auto-download when ready |
| Alex-MP-20 Base LDM | All experiments | ⏳ Pending | Auto-download when ready |
| Alex-MP-20 RL LDM | Validation | ⏳ Pending | Auto-download when ready |
| MP-20 eval assets | Metrics + RL rewards | ❌ Blocked | Figshare 403 |
| Alex-MP-20 eval assets | Metrics + RL rewards | ❓ Unknown | Need to investigate |
| Paper benchmark structures | Validation | ✅ Available | Included in repo |

**Critical Path Blocker:** Evaluation benchmark assets (MP-20 and potentially Alex-MP-20)

---

## 7. Action Plan

### Immediate (No-GPU Mode)
- [x] Document data requirements
- [x] Identify figshare blocker
- [ ] Complete environment installation
- [ ] Verify HF checkpoint download mechanism with mirror

### GPU Mode - Phase 1
- [ ] Obtain `benchmarks_mp_20.tar.gz` via manual upload
- [ ] Extract and verify all 5 required files
- [ ] Download all 6 model checkpoints (~3-4 GB)
- [ ] Verify checkpoint loading with minimal test

### GPU Mode - Phase 2
- [ ] Investigate Alex-MP-20 reference data availability
- [ ] If unavailable, focus on MP-20 experiments only
- [ ] Run baseline generation test with paper's RL checkpoint
- [ ] Verify evaluation pipeline produces metrics

### GPU Mode - Phase 3
- [ ] Begin RL training experiments per reproduction plan

---

## 8. File Size Estimates

| Component | Size | Notes |
|-----------|------|-------|
| Model Checkpoints (6 total) | ~3-4 GB | LDM checkpoints are large |
| MP-20 Eval Benchmarks | ~300-500 MB | Compressed tar.gz |
| Alex-MP-20 Eval Benchmarks | Unknown | May be separate or included |
| Generated Structures (20k total) | ~20 MB | Compressed JSON |
| RL Training Checkpoints | ~2 GB | Per experiment (interim saves) |
| **Total Disk Need** | ~6-8 GB | Plus temporary space for training |

**Current Disk:** 44 GB available → Sufficient

---

*This report documents the data acquisition status as of environment preparation phase.*
