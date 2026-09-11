# 3DGR-CAR Codebase Explanation

## What This Project Does

This codebase performs **3D reconstruction of coronary arteries** from a small number of 2D X-ray-like projection images (as few as 2–4 views). It uses **3D Gaussian Splatting** — a technique originally designed for novel-view synthesis in computer vision — and adapts it for **medical CT reconstruction**.

> [!IMPORTANT]
> The core idea: Instead of representing a 3D volume as a dense voxel grid, represent it as a sparse set of **3D Gaussians** (each with a position, shape, orientation, and density). Then optimize these Gaussians so that when you simulate X-ray projections through them, the result matches the real projection images.

---

## High-Level Pipeline

```mermaid
flowchart TD
    A["Ground Truth 3D Volume<br/>(CCTA .pt file)"] --> B["Forward Project<br/>(Cone-Beam CT Geometry)"]
    B --> C["2D Projection Images<br/>(Simulated X-rays, 2-16 views)"]
    C --> D["FBP Reconstruction<br/>(Filtered Back-Projection)"]
    D --> E["Initialize 3D Gaussians<br/>(from FBP volume)"]
    E --> F["Optimization Loop"]
    F --> G["Grid Sample: Render Gaussians → 3D Volume"]
    G --> H["Forward Project Volume → 2D Projections"]
    H --> I{"MSE Loss vs<br/>Input Projections"}
    I -->|Backpropagate| F
    I -->|Densify & Prune| F
    F --> J["Final 3D Reconstruction<br/>(.nii.gz output)"]
```

The pipeline has **three major stages**:
1. **Data preparation**: Load a 3D CCTA volume, simulate X-ray projections
2. **Initialization**: Use Filtered Back-Projection (FBP) to create a rough 3D volume, then sample 3D Gaussian primitives from it
3. **Optimization**: Iteratively refine the Gaussians so their rendered projections match the input

---

## File-by-File Breakdown

### 1. [train.py](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/train.py) — The Main Training Script

This is the entry point. The key function is [evaluate_gaussian_fbp](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/train.py#L89-L197).

#### What it does step by step:

| Step | Lines | What Happens |
|------|-------|-------------|
| **1. Setup projectors** | L95-96 | Creates two `ConeBeam3DProjector` objects — one for training (start_angle=0) and one for evaluation (start_angle=5, slightly offset) |
| **2. Load ground truth** | L111-112 | Loads a 3D CCTA coronary artery volume from a `.pt` file |
| **3. Create projections** | L113 | Forward-projects the GT volume into 2D X-ray-like images (the "input data") |
| **4. FBP initialization** | L115-116 | Runs Filtered Back-Projection to get a rough initial 3D reconstruction, then creates Gaussians from it |
| **5. Training loop** | L123-169 | The core optimization loop (up to 8000 iterations) |
| **6. Save results** | L186-197 | Saves the final 3D reconstruction as a NIfTI file (.nii.gz) |

#### The Training Loop (L123-169):

```
For each iteration:
  1. Create a 3D grid of query points [128×128×128]
  2. Evaluate all Gaussians at each grid point → get a density volume
  3. Forward-project this volume → get predicted 2D projections
  4. Compute MSE loss between predicted and input projections
  5. Backpropagate gradients
  6. Periodically densify (clone/split) and prune Gaussians
  7. Early stopping if PSNR doesn't improve for 6 checks
```

> [!NOTE]
> **Key insight**: The supervision signal is entirely in **2D projection space**. The 3D volume is never directly supervised — it emerges from optimizing the Gaussians to match the projections.

---

### 2. [ct_geometry_projector.py](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/ct_geometry_projector.py) — CT Projection Physics

This file simulates the X-ray imaging process using **cone-beam CT geometry**. It uses the [ODL library](https://odlgroup.github.io/) (Operator Discretization Library) with the ASTRA CUDA backend.

#### Key Classes:

| Class | Purpose |
|-------|---------|
| [Initialization_ConeBeam](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/ct_geometry_projector.py#L9-L46) | Computes all geometric parameters for the cone-beam setup (source distance, detector size, voxel resolution, etc.) |
| [Projection_ConeBeam](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/ct_geometry_projector.py#L87-L108) | **Forward projector** — simulates X-rays passing through a 3D volume to create 2D images (like a virtual X-ray machine) |
| [FBP_ConeBeam](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/ct_geometry_projector.py#L112-L131) | **Filtered Back-Projection** — reconstructs a 3D volume from 2D projections (the classic CT reconstruction algorithm) |
| [ConeBeam3DProjector](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/ct_geometry_projector.py#L134-L175) | Combines both into a single convenient interface with `forward_project()` and `backward_project()` methods |

#### Cone-Beam Geometry Parameters:
- **Source-to-origin distance**: 1000 × resolution
- **Origin-to-detector distance**: 500 × resolution
- **Rotation**: Full 360° sweep (configurable number of angles)
- **Rotation axis**: Z-axis `[0, 0, 1]`
- **Filter**: Ram-Lak filter for FBP

> [!TIP]
> The `build_conebeam_geometry` function (L48-83) is where the actual ODL ray transform and FBP operators are constructed. This is the mathematical core of the X-ray simulation.

---

### 3. [gaussian_model_anisotropic.py](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/gaussian_model_anisotropic.py) — The 3D Gaussian Model (Core)

This is the **heart of the codebase** — it defines the [GaussianModelAnisotropic](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/gaussian_model_anisotropic.py#L16) class.

#### Each Gaussian Has 4 Learnable Parameters:

| Parameter | Shape | Activation | Purpose |
|-----------|-------|------------|---------|
| `_xyz` | `[N, 3]` | None | 3D position (center) in normalized [0,1] space |
| `_density` | `[N, 1]` | Sigmoid | How "opaque" the Gaussian is (like X-ray attenuation) |
| `_scaling` | `[N, 3]` | Sigmoid | Size along each axis (anisotropic — can be ellipsoidal) |
| `_rotation` | `[N, 4]` | Normalize | Quaternion rotation (orientation of the ellipsoid) |

> [!IMPORTANT]
> Unlike standard 3DGS for images which uses **color/spherical harmonics**, this medical variant replaces color with **density** (X-ray attenuation coefficient). There are no colors — only intensity values.

#### Key Methods:

**[create_from_fbp](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/gaussian_model_anisotropic.py#L107-L180)** — Initialization from FBP volume:
1. Compute 3D intensity gradients in x, y, z directions
2. Compute gradient magnitude at each voxel
3. Select the top `num_samples` (default 10,000) voxels with highest gradients (these are at edges/boundaries — where arteries are!)
4. Count local density of selected points using 3D convolution
5. Set initial density proportional to the FBP intensity value
6. Compute initial scales using K-nearest-neighbor distances (`distCUDA2`)
7. Initialize rotations to identity quaternions `[1, 0, 0, 0]`

**[grid_sample](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/gaussian_model_anisotropic.py#L564-L575)** — Rendering to a voxel grid:
- Takes a 3D grid of query points
- Calls `compute_density` to evaluate all Gaussians at each grid point
- Returns a 3D density volume

**[compute_density](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/gaussian_model_anisotropic.py#L577-L611)** — The mathematical core:
```
For each Gaussian:
  1. Compute its center in voxel coordinates
  2. Extract a local patch around it (size controlled by `expand` parameter)
  3. Compute: density × exp(-0.5 × (x-μ)ᵀ Σ⁻¹ (x-μ))
  4. Accumulate into the density grid using scatter_add_
```

> [!NOTE]
> The `expand` parameter `[5, 15, 15]` during training (and `[15, 15, 15]` during evaluation) controls how large a local neighborhood each Gaussian affects. This is an optimization trick — instead of evaluating every Gaussian at every voxel, only evaluate within a local patch.

**[densify_and_prune](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/gaussian_model_anisotropic.py#L509-L525)** — Adaptive density control:
- **Clone**: Gaussians with high positional gradients but small scale → duplicate them (under-reconstruction)
- **Split**: Gaussians with high gradients AND large scale → split into 2 smaller ones (over-reconstruction)
- **Prune**: Remove Gaussians with density below threshold (0.005)
- Runs every 100 iterations, from iteration 500 to 15,000

**[Covariance Construction](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/gaussian_model_anisotropic.py#L19-L25)**:
```
Covariance Σ = L × Lᵀ, where L = R × S
R = rotation matrix (from quaternion)
S = diagonal scaling matrix
```
This ensures the covariance is always positive semi-definite.

---

### 4. [arguments_init.py](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/arguments_init.py) — Configuration

Defines three parameter groups (from the original 3DGS codebase):

| Group | Key Parameters |
|-------|---------------|
| [ModelParams](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/arguments_init.py#L36-L51) | `sh_degree`, `source_path`, `model_path` |
| [OptimizationParams](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/arguments_init.py#L60-L84) | Learning rates, densification schedule, thresholds |
| [PipelineParams](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/arguments_init.py#L53-L58) | Debug flags |

Key optimization defaults:
- `density_lr = 0.01`, `sigma_lr = 0.01`
- `densify_from_iter = 500`, `densify_until_iter = 15,000`
- `densification_interval = 100`
- Position learning rate decays exponentially from `0.00016` to `0.0000016`

---

### 5. Utils Directory

#### [general_utils.py](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/utils/general_utils.py) — Mathematical Utilities
- `inverse_sigmoid` — Inverse of sigmoid activation (for parameter initialization)
- `build_rotation` — Converts quaternion `[r, x, y, z]` → 3×3 rotation matrix
- `build_scaling_rotation` — Constructs `L = R × S` matrix for covariance computation
- `get_expon_lr_func` — Exponential learning rate decay schedule (from Plenoxels/JaxNeRF)
- Quaternion ↔ rotation matrix conversion utilities

#### [Compute_intensity.py](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/utils/Compute_intensity.py) — CUDA-Accelerated Density Computation
- Wraps the custom CUDA kernel as a PyTorch autograd `Function`
- Provides differentiable forward and backward passes
- Used as an **alternative** to the Python `compute_density` method for GPU acceleration

#### [discretize_grid.cu](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/utils/discretize_grid.cu) — Custom CUDA Kernel
- **Forward kernel**: For each Gaussian, compute its contribution to nearby grid voxels using the Gaussian function with full 3×3 inverse covariance
- **Backward kernel**: Computes gradients w.r.t. Gaussian centers, intensities, and inverse covariances
- Uses shared memory for per-thread caching of covariance, center, and scale data
- Uses `atomicAdd` for thread-safe accumulation into the density grid
- Work queue pattern with `atomicAdd` counter for dynamic load balancing

---

## How the Pieces Fit Together

```mermaid
flowchart LR
    subgraph Input
        VOL["3D Volume (.pt)"]
    end
    
    subgraph CT_Projector["ct_geometry_projector.py"]
        FP["Forward Project"]
        FBP["FBP Reconstruct"]
    end
    
    subgraph Gaussian_Model["gaussian_model_anisotropic.py"]
        INIT["create_from_fbp()"]
        GS["grid_sample()"]
        DP["densify_and_prune()"]
    end
    
    subgraph Training["train.py"]
        LOOP["Optimization Loop"]
        LOSS["MSE Loss"]
    end
    
    subgraph CUDA["discretize_grid.cu"]
        KERN["GPU Density Kernel"]
    end
    
    VOL --> FP --> PROJS["2D Projections"]
    VOL --> FBP --> INIT
    INIT --> LOOP
    LOOP --> GS --> RENDERED["Rendered Volume"]
    RENDERED --> FP
    FP --> LOSS
    PROJS --> LOSS
    LOSS -->|Gradients| DP
    DP --> LOOP
    GS -.->|Optional GPU path| KERN
```

---

## Key Design Decisions

### Why Gaussians Instead of Voxels?
1. **Sparsity**: Coronary arteries occupy a tiny fraction of the 3D volume. Gaussians naturally represent sparse structures with far fewer parameters than a full 128³ voxel grid.
2. **Differentiability**: Every Gaussian parameter (position, scale, rotation, density) is differentiable, enabling gradient-based optimization.
3. **Adaptive resolution**: Densification automatically adds more Gaussians where detail is needed (at vessel boundaries).

### Why FBP for Initialization?
FBP gives a reasonable (if noisy) initial estimate from the projections. By sampling Gaussians from high-gradient regions of the FBP reconstruction, the model starts with Gaussians already roughly where the arteries are. This dramatically speeds up convergence versus random initialization.

### Why MSE Loss in Projection Space?
The model is supervised in 2D projection space (not 3D voxel space) because in real clinical scenarios you only have X-ray projections, not the ground truth 3D volume. This makes the approach clinically applicable.

---

## About the U-Net Mention

> [!NOTE]
> The **U-Net component is not present in this codebase**. This repository implements only the **3D Gaussian reconstruction** stage. In the full 3DGR-CAR paper pipeline, a U-Net may be used as a separate preprocessing step (e.g., for segmenting arteries from the projections or for generating initial depth maps). The depth-map-based pruning methods ([densify_based_on_depth_torch](file:///d:/Yehen_Folder/GitHub/3DGR-CAR-recreation/3DGR-CAR-main/3dgs-car/gaussian_model_anisotropic.py#L493-L507)) suggest the architecture was designed to accept U-Net-generated depth predictions, but the U-Net itself would be in a separate module.

---

## Running the Code

```bash
python train.py --num_proj 4 --max_iter 8000 --num_init_gaussian 10000
```

The script loops over `[2, 4]` projection views by default, training a separate Gaussian model for each view count and saving:
- Reconstructed volume: `{filename}-views-{N}.nii.gz`
- Predicted projections: `{filename}-views-{N}-new_projs_train.pt`
- Ground truth projections: `{filename}-views-{N}-new_projs_label.pt`
