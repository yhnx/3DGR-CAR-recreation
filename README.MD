# 3DGR-CAR Recreation

A notebook-based reimplementation of the method in *3DGR-CAR: Coronary Artery Reconstruction from Ultra-Sparse 2D X-ray Views with a 3D Gaussians Representation* (MICCAI 2024). The project reconstructs 3D coronary anatomy from only 2 or 4 simulated X-ray projections.

This is a research reproduction, not the paper authors' official implementation. The authors' code is at [windrise/3DGR-CAR](https://github.com/windrise/3DGR-CAR). That repository covers the reconstruction stage with an FBP initialization and depends on ODL/ASTRA and a custom CUDA kernel. Here, the Gaussian Center Predictor, the cone-beam projector and the Gaussian renderer are all written in PyTorch, so the whole pipeline runs in a Kaggle notebook.

![Viewer showing a ground-truth coronary tree next to its 2-view reconstruction](results/viewer.png)

*Ground truth (blue) and a reconstruction from two X-ray views (red), shown in the included viewer. Test case 0, GCP initialization, volume DSC 63.5%.*

## How it works

1. **Data preparation.** ImageCAS coronary masks are cropped around the vessels and resampled to 128³ binary volumes.
2. **Projection.** A differentiable cone-beam projector renders 128×128 synthetic X-rays from any angle.
3. **Stage 1: Gaussian Center Predictor (GCP).** A U-Net takes one projection and predicts a depth and a 3D offset for each cell of a 64×64 grid, giving 4,096 Gaussian centers per view. It is trained with Chamfer, soft-clDice and depth losses.
4. **Stage 2: Gaussian fitting.** The position, scale, rotation and intensity of each Gaussian are optimized for up to 8,000 iterations to match the input projections. The loss combines a full-image L2 term with an L2 term on the vessel centerlines, and Gaussians are cloned, split and pruned along the way.
5. **Evaluation.** Each reconstruction is compared with the ground-truth volume and with projections from angles that were not used for fitting.

Each case is fitted twice, once from the GCP centers and once from an FBP-style (filtered back-projection) baseline, to measure what the learned initialization adds.

## Results

Mean ± standard deviation over 10 held-out ImageCAS test cases. Bold marks the better initialization for each view count.

| Input views | Initialization | New-projection DSC (%) | New-projection PSNR (dB) | Volume DSC (%) | Volume SSIM (%) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 2 | FBP | 73.35 ± 4.08 | 17.26 ± 1.01 | 39.81 ± 3.69 | 93.96 ± 1.23 |
| 2 | GCP | **88.53 ± 1.69** | **20.92 ± 1.63** | **61.61 ± 4.20** | **96.27 ± 0.83** |
| 4 | FBP | 97.05 ± 0.28 | 28.18 ± 1.30 | **93.68 ± 1.51** | **99.29 ± 0.20** |
| 4 | GCP | **97.37 ± 0.29** | **29.65 ± 1.90** | 91.59 ± 1.69 | 98.66 ± 0.24 |

![Bar charts of the four metrics for 2 and 4 views](results/metrics_2_vs_4_views.png)

- **With 2 views, GCP initialization is clearly better.** It raises volume DSC by about 22 points and wins on all four metrics, which agrees with the paper's main finding.
- **With 4 views, the two are close.** GCP is slightly ahead on new projections, while FBP is slightly ahead on the volume metrics. All GCP fits were still improving when they reached the 8,000-iteration limit, so a longer run might change this comparison.

### Reconstructions from 2 views

![Inputs, held-out projections and volume overlays for two test cases](results/results_2view.png)

*Test cases 0 and 1. Left to right: the two input X-rays; a held-out view (ground truth, reconstruction, absolute difference); and maximum-intensity projections of the volume along each axis. In the projections, blue is ground truth, red is reconstruction and magenta is overlap.*

The red haze in the "MIP axis 0" column is false density. That direction is not covered by either input view, so depth errors show up there. GCP initialization reduces the haze but does not remove it.

### 2 views compared with 4 views

![Held-out projection of one test case for 2 and 4 input views](results/heldout_2_vs_4_views.png)

*Test case 0 seen from a held-out angle (286°).*

### Comparison with the paper

2-view results on ImageCAS. The paper's values are from its Table 2.

| Method | Source | New-projection DSC (%) | New-projection PSNR (dB) | Volume DSC (%) | Volume SSIM (%) |
|:---|:---|:---:|:---:|:---:|:---:|
| 3DGR-FBP | Paper | 52.86 | 28.90 | 63.84 | 97.15 |
| 3DGR-FBP | This project | 73.35 | 17.26 | 39.81 | 93.96 |
| 3DGR-GCP | Paper | 56.24 | 30.56 | 70.03 | 98.69 |
| 3DGR-GCP | This project | 88.53 | 20.92 | 61.61 | 96.27 |

## Differences from the paper

| | Paper | This project |
|:---|:---|:---|
| ImageCAS split (train / validation / test) | 960 / 20 / 20 | 560 / 20 / 20, with 10 test cases evaluated |
| Datasets | ImageCAS and ASOCA | ImageCAS only |
| Input views | 2, 4, 8, 16 | 2, 4 |
| Methods compared | FBP, NeRP, 3DGR-CAR | FBP and GCP initialization of the Gaussian model |
| Chamfer loss weight | 2·log(iter / 20000) | 2·log(iter / 15000), held at 0 for the first 15,000 of 30,000 iterations |

Compared with the authors' code, densification also starts later (iteration 1,500 instead of 500) and uses a higher gradient threshold (4e-4 instead of 2e-4), to keep the number of Gaussians under control.

The X-rays are simulated from vessel masks alone. They contain no other anatomy, noise or heart motion, so these results do not show how the method would perform on real angiograms.

## Repository contents

| Path | Description |
|:---|:---|
| `car-recreation.ipynb` | Data preparation, projection, GCP training, Gaussian fitting and evaluation, with saved outputs |
| `3DGR-CAR.pdf` | Reference paper |
| `visualizer/recon_viewer.html` | Interactive viewer with all 10 test cases built in (about 40 MB) |
| `visualizer/_viewer_template.html` | The same viewer without data; loads a sample JSON file |
| `visualizer/recon_samples_2_4.json` | 10 test cases, 2 and 4 views (the data built into `recon_viewer.html`) |
| `visualizer/recon_samples_2.json` | 3 cases from an earlier 2-view run |
| `results/` | Images used in this README |

## Run the notebook

1. Open `car-recreation.ipynb` in a Kaggle Notebook and select a GPU. The saved run used a Tesla T4.
2. Attach the [ImageCAS dataset](https://www.kaggle.com/datasets/xiaoweixumedicalai/imagecas) as an input. If its path differs, update `CFG.data_dir` in the setup cell.
3. Run the cells in order.

Approximate times from the saved run:

| Step | Time |
|:---|:---|
| Preparing 600 volumes (after extraction) | 30 minutes |
| GCP training, 30,000 iterations | 2 hours 25 minutes |
| Fitting one case, 2 views | 5–6 minutes |
| Fitting one case, 4 views | 7 minutes (FBP), 11 minutes (GCP) |
| Fitting all 10 cases, both view counts and initializations | 4 hours 45 minutes |

For a shorter run, lower `n_cases`, `gcp_iters` or `n_test_run` in `CFG`. The cell before GCP training deletes any saved checkpoint, so skip it if you want to reuse `gcp_best.pt`.

The notebook saves the model checkpoint and `results.csv` to `/kaggle/working/out`. It does not currently include the code that exported the viewer's JSON files.

## View the reconstructions

Download `visualizer/recon_viewer.html` and open it in a browser. The 10 test cases load automatically. You need an internet connection because the viewer loads Three.js from a CDN.

You can:

- switch between test cases, view counts and initializations;
- compare ground truth and reconstruction side by side or overlaid;
- show the fitted Gaussians, the initial centers and the X-ray geometry;
- color the surfaces by error, and inspect the metrics and held-out projections.

To view a separate sample file, open `visualizer/_viewer_template.html` and choose or drop in one of the JSON files.

## Reference

Xueming Fu, Yingtai Li, Fenghe Tang, Jun Li, Mingyue Zhao, Gao-Jun Teng and S. Kevin Zhou. *3DGR-CAR: Coronary artery reconstruction from ultra-sparse 2D X-ray views with a 3D Gaussians representation.* MICCAI 2024, pp. 14–24. [arXiv:2410.00404](https://arxiv.org/abs/2410.00404). See [`3DGR-CAR.pdf`](3DGR-CAR.pdf).

The vessel masks come from the ImageCAS dataset.
