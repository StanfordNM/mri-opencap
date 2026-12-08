This repository contains the code required to replicate the results from the following paper:

> **Video-derived biomechanical function reflects whole-body MRI composition in neuromuscular disease**
>
> Audrey S. Chun, Anna M. Yao, Shelby Vogt-Domke, Sydney C. Covitz, Parker S. Ruth,
> Anoosha Pai S, Jade He, Raj Attariwala, Melina Rogers, Evert O. Wesselink, Kenneth A. Weber,
> John W. Day, Constance M. de Monts, Tina Duong

**Data availability:** De-identified MRI data (stitched water and fat volumes and MuscleMap segmentations) and OpenCap kinematic outputs analyzed in this study are hosted on [Zenodo](https://doi.org/10.5281/zenodo.24912223) under restricted access to protect participant privacy. Access will be granted upon request to researchers at academic or non-profit institutions for non-commercial research.

## Setup

```
conda env create -f environment.yml
conda activate mri-opencap
```

Then download the data from Zenodo and unzip it from the repository root (see [Data](#data)):

```
unzip data_tabular_opencap.zip
```

## Reproduce the results

From the repository root:

```
python src/create_wide_df.py
jupyter nbconvert --to notebook --execute --inplace main.ipynb
```

`src/create_wide_df.py` builds `data/derived/mri_opencap_wide.csv`. `main.ipynb` follows Results 3.1-3.4 and writes figures to `outputs/figures/` and tables to `outputs/tables/`.

### Regenerate the OpenCap features (optional)

`data/opencap/opencap_features_nmd.csv` is included in the data download. To regenerate it from the OpenCap `.trc`, `.mot` and `model.osim` files, run:

```
python src/opencap_features/featurize_opencap.py data/opencap/nmd --out data/opencap/opencap_features_nmd.csv --overwrite
```

## Data

The Zenodo dataset provides two archives; both unzip into `data/`:

- `data_tabular_opencap.zip` (~220 MB): everything needed to reproduce the results.
- `data_mri.zip` (~5 GB): the MRI images. These are not needed to reproduce the results.

```
data/
  metadata/participant_info.csv          diagnosis, sex, age at MRI, height, weight, BMI, timed function tests
  metadata/clinician_final_mapping.csv   clinician-selected features and their mapped muscle groups
  mri/sub-###/0/                         MuscleMap metrics (*_dixon_metrics.csv); with data_mri.zip, also
                                         Dixon fat and water images and segmentation masks (*.nii.gz)
  opencap/nmd/sub-###/0/<task>/          OpenCap .trc, .mot and model.osim per task (10mwt, 10mwrt, tug_cone, 5xsts)
  opencap/opencap_features_nmd.csv       OpenCap features
  derived/mri_opencap_wide.csv           merged MRI + OpenCap table, built by src/create_wide_df.py
```

To regenerate the `*_dixon_metrics.csv` files from the images, please follow the [MuscleMap](https://github.com/MuscleMap/MuscleMap) instructions and use its [`mm_extract_metrics.py`](https://github.com/MuscleMap/MuscleMap/blob/main/scripts/mm_extract_metrics.py) script.

## OpenCap feature code

The feature-extraction code in `src/opencap_features/` is adapted from [github.com/stanfordnmbl/opencap-fshd-dm-analysis](https://github.com/stanfordnmbl/opencap-fshd-dm-analysis) (commit `4e99f06c791e73dc7d400aff9f2d92c6f24b4c7b`). Each adapted file lists its modifications from the original in its header.

If you use this code, please also cite:

> P. S. Ruth, S. D. Uhlrich, et al., "Video-Based Biomechanical Analysis Captures
> Disease-Specific Movement Signatures of Different Neuromuscular Diseases,"
> *NEJM AI*, vol. 2, no. 9, p. AIoa2401137, Aug. 2025. doi:10.1056/AIoa2401137
