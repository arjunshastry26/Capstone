# Hyperspectral Image Classification of Mineral Data using Tree Tensor Networks

Capstone project (UE23CS441A), Team 88, Department of Computer Science and Engineering (AIML), PES University.

This repository contains the code used to classify minerals in airborne AVIRIS hyperspectral imagery with Tree Tensor Networks (TTNs). The scene has no pixel-level ground truth, so the pipeline first generates mineral pseudo-labels with Gaussian mixture clustering and Spectral Angle Mapper (SAM) matching against the USGS spectral library, and then trains tensor-network classifiers on 7 x 7 spatial-spectral patches. All tensor networks are implemented from scratch in NumPy with hand-derived gradients.

![End-to-end workflow](docs/figures/workflow.png)

## Results

Results on 200,000 held-out patches of the AVIRIS scene `f250812t01p00r14_rfl` with eight GMM+SAM classes. Accuracy measures agreement with the pseudo-labels, not field-verified mineral identification.

| Model | Branching | Bond dim. | Depth | Parameters | OA (%) | AA (%) | Kappa | Mean SAM (deg) |
|---|---|---|---|---|---|---|---|---|
| MPS chain, 49 sites | - | 8 | 48 | 52,360 | 42.50 | 46.75 | 0.3232 | 7.69 |
| 4-ary tree | 4 | 4 | 3 | 26,880 | 97.54 | 96.01 | 0.9697 | 7.89 |
| Binary tree | 2 | 16 | 6 | 273,408 | 98.06 | 97.30 | 0.9761 | 7.83 |
| Ternary tree | 3 | 8 | 4 | 174,856 | 98.07 | 97.84 | 0.9762 | 7.82 |

Other reference results:

- 8-site MPS (restricted input, see notes below): 70.16% OA, 28,560 parameters.
- RBF-SVM on the 16 PCA features of the centre pixel: 99.86% OA. The labels are defined from single-pixel spectra, so a spectral-only kernel method reproduces them closely.
- Bond-dimension study (binary tree, 50,000-sample subset, 15 epochs): 36.57%, 95.99%, 97.71% and 97.66% test accuracy for chi = 2, 4, 8 and 16. Accuracy saturates at chi = 8.

![Accuracy against model size](docs/figures/fig_acc_params.png)

## Method

1. **Preprocessing.** No-data values are set to zero and reflectance is clipped to [0, 1]. Bands below 400 nm, in the water-absorption windows 1340-1450 nm and 1800-2000 nm, and above 2450 nm are removed (224 to 182 bands). Bands at or below the 5th percentile of variance are dropped (182 to 172 bands). Pixels whose maximum reflectance is below 0.01 are treated as no-data (9,359,791 valid pixels remain).
2. **Pseudo-labels.** A Gaussian mixture model (diagonal covariance) clusters the valid pixel spectra. Each cluster mean is named after the closest spectrum, by spectral angle, in the USGS splib07b library resampled to AVIRIS (Minerals and Soils-and-Mixtures chapters), with unique assignment.
3. **Dataset.** Up to one million pixels are sampled in proportion to class size, each with its 7 x 7 neighbourhood (reflection padding at the border). A stratified 80/20 split with seed 42 gives 799,996 training and 200,000 test patches, stored as memory-mapped `.npy` files.
4. **Features.** Incremental PCA reduces each pixel spectrum to 16 components (99.6% of the variance). Each pixel becomes a 17-dimensional site vector `phi = [1, z1, ..., z16]`. The 49 sites of a patch enter the leaves of the tree; unused leaves are padded with `[1, 0, ..., 0]`.
5. **Tree tensor network.** Leaves project their site vectors to the bond dimension, every internal node contracts its children with a node tensor, and the root outputs eight class scores. Every node output is L2-normalised. Tensors use orthogonal initialisation, gradients are clipped to [-5, 5], and all tensors are updated with Adam (learning rate 1e-3, batch size 512). The checkpoint with the best validation accuracy is kept.
6. **Evaluation.** Overall accuracy, average accuracy, Cohen's kappa, per-class accuracy, and a SAM check between correctly classified pixels and the library spectrum of the predicted class.

![Tree topologies](docs/figures/trees.png)

## Repository structure

```
.
|-- notebooks/
|   |-- 01_gmm_sam_pipeline.ipynb       Preprocessing, GMM clustering, SAM naming, patch extraction and split
|   |-- 02_ttn_binary_tree.ipynb        Binary tree tensor network: training, evaluation, SAM validation, ablation
|   |-- 03_mps_baseline.ipynb           Matrix product state (chain) baseline and its bond-dimension ablation
|   `-- 04_tensor_ring_prototype.ipynb  Tensor-ring prototype (not yet trained to completion)
|-- docs/figures/                       Figures used in this README
|-- requirements.txt
`-- README.md
```

The notebooks are committed with the outputs of the runs used in the report, so the printed metrics and plots can be inspected without rerunning them.

## Setup

Python 3.9 or newer is recommended. A GPU is not required.

```
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Hardware used for the reported runs: a CPU workstation with about 137 GB of RAM. The full patch set takes about 34 GB on disk as float32. One training epoch over 800,000 patches took about 22 minutes for the binary tree, 21 minutes for the 4-ary tree and 60 minutes for the ternary tree.

## Data

The data files are not part of this repository. Place them as follows (paths are relative to the repository root):

```
data/
|-- f250812t01p00r14rfl/
|   |-- f250812t01p00r14_rfl.hdr
|   `-- f250812t01p00r14_rfl
`-- usgs_splib07/ASCIIdata/ASCIIdata_splib07b_cvAVIRISc2014/
outputs/                         Created automatically by the notebooks
```

- AVIRIS reflectance scene `f250812t01p00r14_rfl` (ENVI header and binary image), available from the AVIRIS data portal of NASA JPL.
- USGS Spectral Library Version 7 (Kokaly et al., 2017), ASCII data resampled to AVIRIS 2014 (`ASCIIdata_splib07b_cvAVIRISc2014`), available from the USGS ScienceBase catalogue.

If your files are elsewhere, edit the path variables in the first cell of each notebook (`HDR_PATH`, `IMG_PATH`, `OUTPUT_DIR`, `LIBRARY_DIR`, `TTN_DIR`).

## Running

Run the notebooks from the `notebooks/` folder, in order.

1. `01_gmm_sam_pipeline.ipynb` writes `band_metadata.npz`, `class_info.npz`, `gmm_centers.npy`, `patches_train.npy`, `patches_test.npy`, `labels_train.npy` and `labels_test.npy` to `outputs/aviris_refl_outputs/`. The reported results use eight clusters; set `N_CLUSTERS = 8` in the first cell to reproduce them (the committed configuration shows the earlier 12-cluster run).
2. `02_ttn_binary_tree.ipynb` trains the binary tree (`N_SITES = 64`, `N_LEVELS = 6`, `BOND_DIM = 16`, 10 epochs), saves `ttn_best.npz` and `training_history.npz`, and prints the classification report, extended metrics and SAM validation. The last cell runs the optional bond-dimension ablation.
3. `03_mps_baseline.ipynb` trains the matrix product state baseline.
4. `04_tensor_ring_prototype.ipynb` contains the tensor-ring prototype.

## Notes and limitations

- The labels are pseudo-labels from GMM clustering and SAM naming. Mineral names indicate the closest library spectrum and have not been verified in the field.
- The train/test split is stratified and random, so overlapping neighbouring patches can appear in both sets. The validation set used for checkpoint selection is drawn from the held-out set. Each configuration was run once with seed 42.
- In `03_mps_baseline.ipynb`, `N_SITES = 8` builds an eight-tensor chain that reads sites 0 to 6 and site 48 of the row-major patch (the top row and the bottom-right corner), so it does not see the centre pixel. The 49-site chain result in the table was obtained with `N_SITES = 49`.
- The tensor-ring notebook contracts the chain sequentially from a learned boundary vector, so its effective depth is still 48 rather than the N/2 stated in its configuration printout. It has not been trained to completion and no results are reported for it.
- The ternary and 4-ary tree notebooks are not included in this upload yet; their results in the table come from the project training logs.

## Team

| Name | SRN |
|---|---|
| Arjun M Vandur | PES2UG24AM801 |
| Vittal D C | PES2UG23AM116 |
| Yuktha P | PES2UG23AM120 |
| Saanvi B K | PES2UG24CS821 |

Guide: Dr. Divya Ebenezer Nathaniel, Assistant Professor, PES University.

## References

1. E. M. Stoudenmire and D. J. Schwab, "Supervised Learning with Tensor Networks," NeurIPS, 2016.
2. M. L. Wall and G. D'Aguanno, "Tree-Tensor-Network Classifiers for Machine Learning: From Quantum Inspired to Quantum Assisted," Physical Review A, 104, 042408, 2021.
3. H. Chen and T. Barthel, "Machine Learning With Tree Tensor Networks, CP Rank Constraints, and Tensor Dropout," IEEE TPAMI, 46(12), 2024.
4. F. A. Kruse et al., "The Spectral Image Processing System (SIPS)," Remote Sensing of Environment, 44, 1993.
5. R. F. Kokaly et al., "USGS Spectral Library Version 7," U.S. Geological Survey Data Series 1035, 2017.
6. R. O. Green et al., "Imaging Spectroscopy and the Airborne Visible/Infrared Imaging Spectrometer (AVIRIS)," Remote Sensing of Environment, 65(3), 1998.
