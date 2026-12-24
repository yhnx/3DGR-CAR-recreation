# 3DGR-CAR Recreation

A notebook-based reimplementation of the methodology in _3DGR-CAR: Coronary Artery Reconstruction from Ultra-Sparse 2D X-ray Views with a 3D Gaussians Representation_ (MICCAI 2024). The project explores reconstructing 3D coronary anatomy from a small number of 2D projections.

The pipeline uses ImageCAS vessel masks to generate synthetic cone-beam projections, predicts Gaussian centers, and optimizes a 3D Gaussian representation to fit the projections. It also compares Gaussian Center Predictor (GCP) initialization with an FBP-style baseline and evaluates reconstructions on held-out views.

> This is a research reproduction, not the paper authors’ official implementation. The reconstruction and projection workflow is implemented in PyTorch in the notebook.

## Repository contents

- [`car-recreation.ipynb`](./car-recreation.ipynb) — data preparation, projection generation, GCP training, Gaussian fitting, evaluation, and export.
- [`3DGR-CAR.pdf`](./3DGR-CAR.pdf) — reference paper.
- [`visualizer/recon_viewer.html`](./visualizer/recon_viewer.html) — interactive viewer for comparing ground truth and reconstructions.
- [`visualizer/recon_samples_2.json`](./visualizer/recon_samples_2.json) and [`visualizer/recon_samples_2_4.json`](./visualizer/recon_samples_2_4.json) — sample reconstruction data for the viewer.

## Run the notebook

The notebook is configured for Kaggle and expects the ImageCAS dataset to be attached as an input at the configured path. Open `car-recreation.ipynb` in a Kaggle Notebook with the dataset available, then run the cells in order. A GPU is recommended for the reconstruction and training workload.

The notebook prepares and caches vessel volumes, trains or loads the GCP model, fits reconstructions using sparse views, and evaluates them on held-out projections. Its configuration includes 2- and 4-view experiments.

## View sample reconstructions

Open [`visualizer/recon_viewer.html`](./visualizer/recon_viewer.html) in a browser. Choose a sample JSON file from the `visualizer` folder when prompted, or drop it into the viewer. The viewer supports side-by-side ground-truth and reconstruction comparison, fitted Gaussian visualization, and projection/metric inspection.

The viewer loads Three.js modules from a CDN, so an internet connection is required.

## Reference

_3DGR-CAR: Coronary Artery Reconstruction from Ultra-Sparse 2D X-ray Views with a 3D Gaussians Representation._ MICCAI 2024. See [`3DGR-CAR.pdf`](./3DGR-CAR.pdf).
