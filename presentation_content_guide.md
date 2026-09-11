# 3DGR-CAR — Technical Presentation Content Guide

---

## PART 1: PROJECT OVERVIEW

---

### 1. The Clinical Problem (Set the Stage)

**Talk about why this matters before any tech.**

- Coronary Artery Disease (CAD) is the leading cause of death globally
- Accurate 3D reconstruction of coronary arteries is critical for:
  - Diagnosis (finding stenosis/blockages)
  - Treatment planning (stent placement, bypass surgery)
  - Surgical navigation (real-time guidance)
- **Current reality**: Traditional CT reconstruction (FBP/FDK) needs **hundreds of X-ray projections** → high radiation dose to the patient
- **The question the paper asks**: Can we reconstruct 3D coronary arteries from just **2 X-ray views**?

> **Key stat to mention**: Coronary arteries occupy only ~0.1% of an entire cardiac CT volume. The object is *extremely sparse* in 3D space.

---

### 2. Why Existing Methods Fail

**Walk through the landscape of prior work and their limitations.**

| Method | Approach | Problem with Ultra-Sparse Views |
|--------|----------|-------------------------------|
| **FBP/FDK** | Analytical reconstruction from projections | Severe streak artifacts with <16 views; completely fails at 2 views |
| **NeRF/NeRP** | Implicit neural representation (MLP maps xyz → density) | Extremely slow convergence; wastes compute on empty 99.9% of volume; poor with sparse input |
| **Vanilla 3DGS** | 3D Gaussians initialized from SfM/FBP | Initialization is too noisy from 2 views → optimization gets trapped in bad local minima |

**Key insight to emphasize**: The bottleneck isn't the representation — it's the *initialization*. With only 2 views, FBP produces extremely noisy reconstructions, and Gaussians initialized from that noise can't recover.

---

### 3. The 3DGR-CAR Solution — Two-Stage Architecture

**This is the core contribution slide. Reference the framework diagram.**

```
┌─────────────────────────────────────────────────────────┐
│  STAGE 1: Gaussian Center Predictor (GCP)               │
│  ┌──────┐    ┌─────────────┐    ┌──────────────────┐    │
│  │Single│───▶│  U-Net      │───▶│ N × (d, Δx,Δy,Δz)│   │
│  │X-ray │    │  (Encoder-  │    │ = Gaussian Center │   │
│  │View  │    │   Decoder)  │    │   Positions       │   │
│  └──────┘    └─────────────┘    └────────┬─────────┘    │
│  Trained on 960 ImageCAS samples         │              │
│  with GT point clouds + depth maps       │              │
└──────────────────────────────────────────┼──────────────┘
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────┐
│  STAGE 2: 3D Gaussian Optimization                       │
│  ┌─────────────┐   ┌──────────┐   ┌──────────────────┐  │
│  │ Initialize  │──▶│ Render   │──▶│ Forward Project   │  │
│  │ Gaussians   │   │ to Volume│   │ (Cone-Beam CT)    │  │
│  │ G(xyz,Σ,I)  │   │ 128³     │   │                   │  │
│  └─────────────┘   └──────────┘   └────────┬──────────┘  │
│        ▲                                    │             │
│        │    ┌──────────────┐    ┌───────────▼──────────┐  │
│        └────│ Densify /    │◀───│ MSE Loss vs Input    │  │
│             │ Prune        │    │ Projections          │  │
│             └──────────────┘    └──────────────────────┘  │
│  Per-patient optimization, no training data needed        │
└──────────────────────────────────────────────────────────┘
```

**Three key contributions to highlight:**

1. **3D Gaussian Representation for medical CT** — first successful application to coronary arteries. Sparse representation matches sparse anatomy.
2. **U-Net Gaussian Center Predictor** — learns priors from data to provide clean initialization, overcoming the noisy FBP problem.
3. **Fast and accurate** — significantly outperforms NeRP in quality while being much faster (minutes vs hours).

---

### 4. Why 3D Gaussians Are a Good Fit for This Problem

**Explain the intuition — this is what separates a good talk from a great one.**

- **Sparsity alignment**: Arteries are thin tubular structures occupying 0.1% of the volume. Gaussians only exist *where the artery is*, unlike voxel grids or NeRFs which represent the entire 128³ = 2M voxel space.
- **Anisotropic shape**: Each Gaussian is an *oriented ellipsoid* (3 scales + quaternion rotation). Ellipsoids can naturally model elongated tubular structures like arteries.
- **Differentiable**: Every parameter (position, scale, rotation, density) has smooth gradients → standard gradient descent optimization works.
- **Adaptive density control**: The densify/prune mechanism automatically adds resolution where needed (at vessel bifurcations) and removes unnecessary Gaussians.

> **Analogy for the audience**: "Think of it as placing ~10,000 tiny oriented blobs in 3D space, each with a position, shape, and opacity. We adjust them until the shadows they cast (X-ray projections) match the real X-rays."

---

### 5. The Mathematical Formulation

**Cover these equations — they're compact and important.**

**Gaussian definition:**
$$G_i(X) = I_i \cdot \exp\left(-\frac{1}{2}(X - \mu_i)^T \Sigma_i^{-1} (X - \mu_i)\right)$$

Where:
- $\mu_i \in \mathbb{R}^3$ — center position
- $\Sigma_i = R \cdot S \cdot S^T \cdot R^T$ — covariance (from rotation $R$ and scale $S$)
- $I_i$ — intensity (X-ray attenuation, replaces color in standard 3DGS)

**Voxel rendering:**
$$V(X) = \sum_{i \in \text{local}} G_i(X)$$

Each voxel's value is the sum of contributions from nearby Gaussians.

**Loss function (optimization stage):**
$$\mathcal{L}_G = \alpha \cdot \mathcal{L}_{L2} + (1 - \alpha) \cdot \mathcal{L}_{clL2}$$

- $\mathcal{L}_{L2}$: MSE between predicted and real projections
- $\mathcal{L}_{clL2}$: MSE weighted by vessel centerline mask (focuses on artery regions)
- $\alpha = 0.5$

**Loss function (GCP training):**
$$\mathcal{L}_{GCP} = \gamma_1 \mathcal{L}_{cham} + \gamma_2 \mathcal{L}_{clDice} + \gamma_3 \mathcal{L}_{depth}$$

- Chamfer distance for point cloud matching
- Soft-clDice for preserving tubular topology
- Depth loss (SILog + gradient L1 + masked L2)

---

### 6. Results Summary

**Hit these key numbers:**

| Metric | FBP | NeRP | 3DGR-FBP | 3DGR-GCP (Full) |
|--------|-----|------|----------|-----------------|
| DSC (Volume) | Low | Moderate | Good | **Best** |
| PSNR (Projections) | Low | Moderate | Good | **Best** |
| Speed | Fast | Very Slow | Fast | **Fast** |

- 3DGR-GCP significantly outperforms all baselines at 2 views
- Gap between GCP and FBP initialization shrinks as views increase (8-16)
- This confirms that initialization quality is the critical bottleneck for ultra-sparse reconstruction

---

---

## PART 2: IMPLEMENTATION DEEP-DIVE

---

### 7. Codebase Architecture

**Show the file map and how data flows through it.**

```
3dgs-car/
├── train.py                          # Entry point & training loop
├── gaussian_model_anisotropic.py     # Core: 3D Gaussian model (633 lines)
├── ct_geometry_projector.py          # CT physics simulation (190 lines)
├── arguments_init.py                 # Hyperparameter configuration
└── utils/
    ├── general_utils.py              # Quaternion math, LR scheduling
    ├── Compute_intensity.py          # PyTorch ↔ CUDA bridge
    ├── discretize_grid.cu            # Custom CUDA kernel (372 lines)
    ├── graphics_utils.py             # Point cloud data structures
    ├── image_utils.py                # Depth/normal processing
    ├── sh_utils.py                   # Spherical harmonics (unused here)
    └── vis_utils.py                  # Visualization grid/comparison tools
```

> **Important caveat**: The released code only implements **Stage 2 (3DGR-FBP)** — the Gaussian optimization with FBP initialization. The **U-Net GCP (Stage 1)** is not included in this open-source release.

---

### 8. CT Projection Simulation — `ct_geometry_projector.py`

**Explain how the "virtual X-ray machine" works.**

The code simulates cone-beam CT using the **ODL library** (Operator Discretization Library) with **ASTRA CUDA** backend.

**Geometry setup:**
```
                    X-ray Source
                        ●
                       /|\
                      / | \
                     /  |  \         Source-to-Origin: 1000 × reso
                    /   |   \
                   /    |    \
              ────/─────●─────\────  Origin (object center)
                 /      |      \
                /       |       \    Origin-to-Detector: 500 × reso
               /        |        \
              ──────────┼──────────  Detector plane (128 × 128)
                     
              Full 360° rotation around Z-axis
              N views (2, 4, 8, or 16) uniformly spaced
```

**Two operators are created:**
1. **Forward projector** (`Projection_ConeBeam`): Volume → 2D projections (simulates X-rays)
2. **FBP operator** (`FBP_ConeBeam`): 2D projections → Volume (Ram-Lak filtered back-projection)

**Key implementation detail**: Both operators are wrapped as PyTorch `nn.Module` via `odl_torch.OperatorModule`, making them differentiable and GPU-accelerated. This is critical — gradients flow *through* the projection operator during optimization.

**Talk about**: The `ConeBeam3DProjector` class that wraps both into a clean interface:
```python
projector = ConeBeam3DProjector(image_size=[128,128,128], 
                                 proj_size=[128,128,128], 
                                 num_proj=4)
projections = projector.forward_project(volume)   # 3D → 2D
volume_fbp  = projector.backward_project(projections)  # 2D → 3D
```

---

### 9. Gaussian Model — `gaussian_model_anisotropic.py`

**This is the heart of the implementation. Break it into sub-sections.**

#### 9a. Gaussian Parameters

```
Each Gaussian G_i has 4 learnable parameter tensors:
┌──────────────┬───────────┬─────────────┬──────────────────────────┐
│ Parameter    │ Shape     │ Activation  │ What it controls         │
├──────────────┼───────────┼─────────────┼──────────────────────────┤
│ _xyz         │ [N, 3]    │ None        │ 3D center position       │
│ _density     │ [N, 1]    │ sigmoid     │ X-ray attenuation coeff. │
│ _scaling     │ [N, 3]    │ sigmoid     │ Ellipsoid axis lengths   │
│ _rotation    │ [N, 4]    │ normalize   │ Quaternion orientation   │
└──────────────┴───────────┴─────────────┴──────────────────────────┘
                       ↓ Covariance Construction
        Σ = L · Lᵀ,  where  L = R(quaternion) × S(diagonal scaling)
        → Guarantees Σ is always positive semi-definite
```

**Talk about**: Why sigmoid for scaling (bounds it to [0,1]), why sigmoid for density (bounded probability), and why the covariance decomposition ensures valid Gaussians.

#### 9b. Initialization from FBP (`create_from_fbp`)

**Walk through the algorithm step by step:**

```
Input: FBP reconstruction (noisy 128³ volume)
                    │
                    ▼
    ┌─── Compute 3D gradients ───┐
    │  grad_x = |V[x] - V[x+1]| │
    │  grad_y = |V[y] - V[y+1]| │     Finite differences
    │  grad_z = |V[z] - V[z+1]| │     in each direction
    └────────────┬───────────────┘
                 ▼
    ┌─── Gradient magnitude ───────┐
    │  ||∇V|| = √(gx² + gy² + gz²) │
    └────────────┬─────────────────┘
                 ▼
    ┌─── Top-K selection ──────────┐
    │  Select 10,000 voxels with   │   ← These are at artery
    │  highest gradient magnitude  │     edges/boundaries!
    └────────────┬─────────────────┘
                 ▼
    ┌─── Initialize parameters ────┐
    │  xyz = normalized coords     │
    │  density ∝ FBP intensity     │   Bright voxels = dense tissue
    │  scale = f(KNN distances)    │   Nearby points → small scale
    │  rotation = [1,0,0,0]        │   Identity quaternion
    └──────────────────────────────┘
```

**Key insight to highlight**: Selecting by *gradient magnitude* rather than *intensity* is clever — it places Gaussians at **boundaries** of structures (where reconstruction needs the most detail), not just at bright regions.

#### 9c. Density Computation (`compute_density`)

**This is the most computationally expensive operation — explain the optimization.**

The naive approach would be: for each of 128³ = 2M grid points, evaluate all 10,000 Gaussians → 20 billion operations per iteration. Instead:

```
For each Gaussian:
  1. Convert center to voxel coordinates
  2. Define a LOCAL PATCH around it (expand = [5, 15, 15] during training)
  3. Only compute Gaussian values within this patch
  4. Accumulate into global grid via scatter_add_

This reduces computation by ~99% since each Gaussian
only affects a small local neighborhood.
```

**The actual Gaussian evaluation (vectorized PyTorch):**
```python
density_patch = density * exp(-0.5 * (x-μ)ᵀ · Σ⁻¹ · (x-μ))
```

**Talk about**: The `expand` parameter tradeoff — `[5,15,15]` during training (speed) vs `[15,15,15]` during evaluation (accuracy). The CUDA kernel in `discretize_grid.cu` provides a faster alternative using shared memory and atomic operations.

#### 9d. Adaptive Density Control (Densify & Prune)

**Explain the three operations that happen every 100 iterations (iter 500–15,000):**

```
                    Positional Gradient
                    ||∇loss/∇xyz||
                         │
              ┌──────────┼──────────┐
              │          │          │
         High grad    High grad   Low grad
         Small scale  Large scale  or
              │          │        Low density
              ▼          ▼          ▼
           CLONE       SPLIT      PRUNE
         (duplicate   (replace   (remove
          as-is)     with 2      Gaussian)
                    smaller)

CLONE: Under-reconstructed region → need more Gaussians there
SPLIT: Over-sized Gaussian → break into finer detail  
PRUNE: Unnecessary Gaussian (density < 0.005) → remove noise
```

**Implementation detail**: Split caps at 12,000 total Gaussians to prevent memory explosion. New Gaussians are sampled around the parent with `std = parent_scale`, and the parent is removed.

---

### 10. Training Loop — `train.py`

**Walk through one iteration of the optimization loop:**

```
┌─ Iteration i ──────────────────────────────────────────┐
│                                                         │
│  1. Update learning rate (exponential decay for xyz)    │
│                                                         │
│  2. Create 128³ query grid: grid[z,x,y] = (z/128,      │
│                                             x/128,      │
│                                             y/128)      │
│                                                         │
│  3. Evaluate Gaussians on grid → density volume         │
│     volume = gaussians.grid_sample(grid)                │
│     Shape: [1, 128, 128, 128, 1]                        │
│                                                         │
│  4. Forward project volume → predicted projections      │
│     pred_projs = ct_projector.forward_project(volume)   │
│     Shape: [1, N_views, 128, 128]                       │
│                                                         │
│  5. Compute loss                                        │
│     loss = MSE(pred_projs, input_projs)                 │
│                                                         │
│  6. Backpropagate                                       │
│     loss.backward()  ← Gradients flow through:          │
│     projector → volume → grid_sample → Gaussian params  │
│                                                         │
│  7. Every 100 iters: densify_and_prune()                │
│                                                         │
│  8. Optimizer step (Adam)                               │
│     - xyz:      lr decays 1.6e-4 → 1.6e-6              │
│     - density:  lr = 0.01 (fixed)                       │
│     - scaling:  lr = 0.005 (fixed)                      │
│     - rotation: lr = 0.001 (fixed)                      │
│                                                         │
│  9. Early stopping: if PSNR doesn't improve for         │
│     6 consecutive 100-iter checks → stop                │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

**Key talking point**: The supervision is entirely in **2D projection space** — the 3D structure *emerges* from matching projections. This mimics the clinical scenario where only X-rays are available, not ground truth volumes.

---

### 11. The CUDA Kernel — `discretize_grid.cu`

**For the deep-tech audience members.**

The custom CUDA kernel accelerates the density computation (Section 9c) on GPU:

```
Architecture:
- Each CUDA thread handles one Gaussian
- Shared memory caches: inverse covariance (9 floats), 
  center (3 floats), scale (3 floats) per thread
- Dynamic work queue via atomicAdd counter for load balancing
- Local patch iteration: only voxels within 2σ of center
- atomicAdd for thread-safe accumulation into density grid

Forward pass:
  intensity_value = I_i × exp(-0.5 × Δᵀ Σ⁻¹ Δ)
  atomicAdd(&grid[z,x,y], intensity_value)

Backward pass (custom gradients):
  ∂L/∂μ  → via chain rule through the Mahalanobis distance
  ∂L/∂I  → exp(-0.5 × Δᵀ Σ⁻¹ Δ) × ∂L/∂grid
  ∂L/∂Σ⁻¹ → outer product of displacement vectors × intensity
```

---

### 12. What's Missing from the Open-Source Code

**Be transparent about this — audiences respect honesty.**

| Component | In Paper | In Code |
|-----------|----------|---------|
| 3D Gaussian optimization | ✅ | ✅ |
| FBP initialization (3DGR-FBP) | ✅ | ✅ |
| Cone-beam CT projector | ✅ | ✅ |
| CUDA kernel for density | ✅ | ✅ |
| U-Net GCP (Stage 1) | ✅ | ❌ |
| Centerline loss $\mathcal{L}_{clL2}$ | ✅ | ❌ (only plain MSE) |
| clDice loss for GCP | ✅ | ❌ |
| Chamfer distance loss for GCP | ✅ | ❌ |
| Depth loss for GCP | ✅ | ❌ |

The released code is essentially the **3DGR-FBP ablation baseline**, not the full 3DGR-GCP pipeline.

---

### 13. Suggested Talking Points for Q&A Prep

| Likely Question | Key Points to Address |
|-----------------|----------------------|
| "Why not just use a better NeRF?" | NeRF represents the entire volume implicitly — wasteful for 0.1% occupancy. Gaussians are sparse by design. Also much faster convergence. |
| "How does this generalize to new patients?" | Stage 1 (GCP) generalizes via learned priors. Stage 2 is per-patient optimization — no generalization needed, it fits to that patient's X-rays. |
| "What about real X-rays (not simulated)?" | Current work uses DRR (digitally reconstructed radiographs). Real X-ray domain gap is an open challenge — scatter, noise, calibration differences. |
| "Why quaternions for rotation?" | 4 parameters vs 9 for rotation matrix. Normalization ensures valid rotations. No gimbal lock (unlike Euler angles). Standard in 3DGS. |
| "Can this work for other anatomies?" | Yes, any sparse structure — lung airways, vasculature, bones. Dense organs (liver, brain) would lose the sparsity advantage. |
| "What's the inference time?" | ~Minutes per patient for Stage 2 optimization (vs hours for NeRP). Stage 1 U-Net is a single forward pass (~milliseconds). |

---

### 14. Suggested Presentation Flow

```
 5 min  │ Clinical motivation + problem statement
 3 min  │ Why existing methods fail (FBP, NeRF, vanilla 3DGS)
 5 min  │ 3DGR-CAR architecture (two-stage overview)
 3 min  │ Why Gaussians fit this problem (sparsity argument)
 3 min  │ Math: Gaussian formulation + loss functions
 5 min  │ Implementation: CT projector + Gaussian model
 5 min  │ Training loop + densification walkthrough
 3 min  │ Results + ablation (GCP vs FBP init)
 3 min  │ Limitations + what's missing + future work
 5 min  │ Q&A
─────────
40 min    Total
```

Adjust timings based on your slot — for a 15-minute talk, collapse sections 6–7 into a single "implementation highlights" section and skip the CUDA kernel details.
