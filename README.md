# orphan-receptor-opioid-snRNAseq-spatialseq

Analysis code for:

**Fillinger et al. — "An orphan receptor reshapes opioid signaling and controls opioid intake"**

---

## Contents

- `single_cell_analysis.py` — snRNA-seq pipeline (full dataset + MHb subclustering)
- `spatial_analysis.py` — Visium HD spatial transcriptomics pipeline (cell2location)

---

## snRNA-seq Pipeline

### Overview

Single-nucleus RNA sequencing data was processed using a standard Scanpy-based pipeline.
Ambient RNA removal was performed with CellBender (FPR = 0.01) prior to downstream analysis.
The pipeline covers doublet detection, normalization, dimensionality reduction,
Harmony batch correction, clustering, and differential gene expression —
including subclustering of the medial habenula (MHb).

### Dependencies

```
scanpy
scrublet
harmonypy
numpy
pandas
matplotlib
seaborn
openpyxl
```

### Data Availability

Raw and processed data will be made available on GEO upon publication (accession number pending).

### Usage

Update `BaseDirectory` and `sample_name` at the top of the script to point to your local data directory.
CellBender-filtered `.h5` files and barcode `.csv` files are expected as input.

---

## Spatial Transcriptomics Pipeline

### Overview

Visium HD spatial transcriptomics data was processed using a Scanpy-based pipeline with cell type
deconvolution performed using cell2location. The snRNA-seq dataset (Food Control animals only) was
used as a reference to deconvolve cell type abundances across Visium HD bins. The medial habenula
(MHb) region of interest was manually delineated on each tissue section using an interactive polygon
ROI tool. Two tissue slices were processed and combined for downstream analysis.

### Dependencies

```
scanpy
cell2location
numpy
pandas
matplotlib
seaborn
scikit-image
ipywidgets
openpyxl
torch
```

### Usage

Update `BaseDirectory` and `SpatialBaseDirectory` at the top of the script to point to your local
data directories. Outputs from `single_cell_analysis.py` (`full_dataset.h5ad`, `mhb_subclustered.h5ad`,
and `_scanpy_adata_preMITO.h5ad`) are required as input. Visium HD data is expected in standard
10x Genomics output format. The interactive ROI tool requires a Jupyter environment with
`%matplotlib widget` enabled.

---

## Citation

Fillinger et al. (in submission). *An orphan receptor reshapes opioid signaling and controls opioid intake.*
