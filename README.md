# orphan-receptor-opioid-snRNAseq-spatialseq

Analysis code for:

**Fillinger et al. — "An orphan receptor reshapes opioid signaling and controls opioid intake"**

---

## Contents

- `single_cell_analysis.py` — snRNA-seq pipeline (full dataset + MHb subclustering)
- `spatial_analysis.py` — Visium HD spatial transcriptomics pipeline *(coming soon)*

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

## Citation

Fillinger et al. (in submission). *An orphan receptor reshapes opioid signaling and controls opioid intake.*
