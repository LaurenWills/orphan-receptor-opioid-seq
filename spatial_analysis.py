# =============================================================================
# An orphan receptor reshapes opioid signaling and controls opioid intake
# Spatial transcriptomics analysis pipeline — Visium HD
# =============================================================================

# --- Imports ---
%matplotlib widget

import numpy as np
import pandas as pd
import scanpy as sc
import scanpy.external as sce
from skimage import io
import os
import glob
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import openpyxl
from matplotlib.widgets import PolygonSelector
from matplotlib.path import Path
import ipywidgets as widgets
from IPython.display import display

# --- Configuration ---
BaseDirectory = '/path/to/data/'
sample_name = 'sample_name'

# =============================================================================
# PREPARE snRNA-seq REFERENCE FOR CELL2LOCATION
# =============================================================================

# --- Load snRNA-seq outputs ---
# Final processed AnnData objects from single_cell_analysis.py
adata_mhb_sub = sc.read(os.path.join(BaseDirectory, 'mhb_subclustered.h5ad'))
adata          = sc.read(os.path.join(BaseDirectory, 'full_dataset.h5ad'))

# --- Build cell2location annotation ---
# Start with broad cell type labels from the full dataset
adata.obs['cell2loc_annotation'] = adata.obs['cell_type'].astype(str)

# Replace MHb cluster labels with refined MHb subcluster annotations from adata_mhb_sub
mhb_labels = adata_mhb_sub.obs['MHb_final'].astype(str)
adata.obs.loc[mhb_labels.index, 'cell2loc_annotation'] = mhb_labels

# --- Filter to cell types used as cell2location reference ---
keep_groups = [
    'LHb_1', 'LHb_2', 'LHb_3', 'GABAergic/LHb',
    'Ventral', 'Lateral', 'Dorsal', 'Superior', 'HbX', 'Dorsal (Glut)',
    'ODCs', 'ASTs', 'OPCs', 'Microglia', 'Ependymal', 'Endothelial Cells',
    'Non Hb_1', 'Non Hb_2'
]

adata_ref = adata[adata.obs['cell2loc_annotation'].isin(keep_groups)].copy()

# --- Load pre-mitochondrial filtering checkpoint (raw counts) for cell2location reference ---
# Raw counts required as cell2location model input
adata_premito = sc.read(os.path.join(BaseDirectory, sample_name + '_scanpy_adata_preMITO.h5ad'))

# --- Subset raw counts to reference cell barcodes ---
ref_barcodes  = adata_ref.obs_names
adata_ref_raw = adata_premito[ref_barcodes].copy()

# Transfer annotation
adata_ref_raw.obs['cell2loc_annotation'] = adata_ref.obs['cell2loc_annotation']

# =============================================================================
# LOAD VISIUM HD DATA
# =============================================================================

# Note: Visium HD output requires preprocessing before loading:
# - Move tissue_positions.parquet into the spatial folder
# - Rename 1_tissue_positions_list to tissue_positions_list
# - Ensure filtered_feature_bc_matrix.h5 is in the main data directory

# --- Spatial Data Configuration ---
SpatialBaseDirectory = '/path/to/spatial/data/'
sample_name = 'sample_name'
os.chdir(SpatialBaseDirectory)

# --- Scanpy Settings ---
results_file = os.path.join(SpatialBaseDirectory, sample_name + '_spatial_results.h5ad')
sc.settings.verbosity = 3
sc.settings.n_jobs = 8
sc.logging.print_header()
sc.set_figure_params(fontsize=14, dpi=80, dpi_save=300, format='svg')
matplotlib.rcParams.update({
    'text.usetex': False,
    'font.family': 'stixgeneral',
    'mathtext.fontset': 'stix',
})

# Convert parquet tissue positions to CSV format required by scanpy
df = pd.read_parquet(os.path.join(SpatialBaseDirectory, 'tissue_positions.parquet'))
df = df.set_index('barcode')
df.to_csv('tissue_positions_list.csv')

# Load Visium HD data
adata_spatial = sc.read_visium(SpatialBaseDirectory,
                                count_file=os.path.join(SpatialBaseDirectory, 'filtered_feature_bc_matrix.h5'),
                                library_id='library_id')
adata_spatial.var_names_make_unique()
adata_spatial.obs['sample'] = sample_name

# --- Load second Visium HD slice ---
adata_spatial_2 = sc.read_visium(SpatialBaseDirectory,
                                  count_file=os.path.join(SpatialBaseDirectory, 'filtered_feature_bc_matrix.h5'),
                                  library_id='library_id')
adata_spatial_2.var_names_make_unique()
adata_spatial_2.obs['sample'] = sample_name + '_2'

# --- Concatenate slices ---
adata_spatial = adata_spatial.concatenate(adata_spatial_2, batch_key='slice')

# --- Visium HD QC Metrics ---
color_map = 'inferno'
adata_spatial.var["mt"] = adata_spatial.var_names.str.startswith("mt-")
sc.pp.calculate_qc_metrics(adata_spatial, qc_vars=["mt"], inplace=True)

sc.pl.spatial(adata_spatial, vmin=100, vmax=1500, color=['total_counts'],
              color_map=color_map, title=sample_name + ' Total Counts',
              save=sample_name + '_total_counts')

# --- Initial QC Exploration ---
# Visium HD data used directly from 10x output — CellBender not applied
sc.pl.highest_expr_genes(adata_spatial, n_top=50,
                          save='_' + sample_name + '_spatial_highestExpressingGenes')

# --- QC Plots ---
sc.pl.violin(adata_spatial, ['n_genes_by_counts', 'total_counts', 'pct_counts_mt'],
             jitter=0.4, multi_panel=True,
             save='_' + sample_name + '_spatial_percentMito_raw')
sc.pl.scatter(adata_spatial, x='total_counts', y='pct_counts_mt',
              save='_' + sample_name + '_spatial_mito_counts_raw')
sc.pl.scatter(adata_spatial, x='total_counts', y='n_genes_by_counts',
              save='_' + sample_name + '_spatial_genes_counts_raw')

# --- Raw QC Histograms ---
# Axis limits adjusted to best reflect the distribution for this dataset
fig, axs = plt.subplots(1, 4, figsize=(15, 4))
sns.histplot(adata_spatial.obs["total_counts"], kde=False, ax=axs[0])
sns.histplot(adata_spatial.obs["total_counts"][adata_spatial.obs["total_counts"] < 2000], kde=False, bins=40, ax=axs[1])
sns.histplot(adata_spatial.obs["n_genes_by_counts"], kde=False, bins=60, ax=axs[2])
sns.histplot(adata_spatial.obs["n_genes_by_counts"][adata_spatial.obs["n_genes_by_counts"] < 2000], kde=False, bins=60, ax=axs[3])
plt.savefig('figures/' + sample_name + '_spatial_Counts_Genes_raw.png')

# --- Save checkpoint before filtering ---
# Note: no additional cell/gene filtering is applied in this pipeline prior to mitochondrial filtering.
# This checkpoint is included as a restore point for pipelines where additional QC filtering is implemented here.
results_file_partial1 = os.path.join(SpatialBaseDirectory, sample_name + '_spatial_preFILTERING.h5ad')
adata_spatial.write(results_file_partial1)
# To restore: adata_spatial = sc.read(results_file_partial1)

# --- Save checkpoint before mitochondrial filtering ---
results_file_partial2 = os.path.join(SpatialBaseDirectory, sample_name + '_spatial_preMITO.h5ad')
adata_spatial.write(results_file_partial2)
# To restore: adata_spatial = sc.read(results_file_partial2)

# --- Mitochondrial Filtering ---
max_mito = 20
adata_spatial = adata_spatial[adata_spatial.obs["pct_counts_mt"] < max_mito].copy()

# --- Save mito-filtered data for ROI selection ---
results_file_postmito = os.path.join(SpatialBaseDirectory, sample_name + '_spatial_postMITO.h5ad')
adata_spatial.write(results_file_postmito)
# To restore: adata_spatial = sc.read(results_file_postmito)

# =============================================================================
# INTERACTIVE ROI SELECTION
# =============================================================================
# Used to manually delineate the medial habenula on a Visium HD tissue section.
# Run in a Jupyter environment with %matplotlib widget enabled.
# ROI tool design adapted from adamcatto (GitHub: adamcatto)

class ScanpyInteractivePolygonApp:
    def __init__(self, adata, spot_size=5, color=None):
        self.adata = adata
        self.selected_spots = None
        self.color = color
        self.fig, self.ax = plt.subplots(figsize=(8, 8))

        # Extract the scale factor for transforming spatial coordinates to pixel space
        if 'spatial' in adata.uns.keys():
            library_id = list(adata.uns['spatial'].keys())[0]
            self.scale_factor = adata.uns["spatial"][library_id]["scalefactors"]["tissue_hires_scalef"]
            self.has_native_spot_size = True
        else:
            self.scale_factor = 1.0
            self.has_native_spot_size = False
            self.spot_size = spot_size

        # Display the initial image
        self.plot_slide()

        # Initialize Polygon Selector for ROI
        self.polygon_selector = PolygonSelector(
            self.ax, self.on_select, useblit=True, props=dict(color="red", linewidth=2)
        )

        # Filter Button
        self.filter_button = widgets.Button(description="Filter ROI")
        self.filter_button.on_click(self.filter_spots)
        display(self.filter_button)

        # Clear Button
        self.clear_button = widgets.Button(description="Clear ROI")
        self.clear_button.on_click(self.clear_selection)
        display(self.clear_button)

    def plot_slide(self):
        # Plot the spatial slide image and spot positions
        if self.has_native_spot_size:
            sc.pl.spatial(self.adata[::1], color=self.color, ax=self.ax, show=False, title="Select ROI")
        else:
            sc.pl.spatial(self.adata[::1], color=self.color, ax=self.ax, show=False,
                          title="Select ROI", spot_size=self.spot_size)
        self.ax.set_title("Draw Polygon ROI on Spots")
        plt.show()

    def on_select(self, verts):
        # Capture the vertices of the polygon ROI
        self.polygon_path = Path(verts)
        # Draw the selected polygon for feedback
        polygon = plt.Polygon(verts, closed=True, fill=False, edgecolor="red", linewidth=2)
        self.ax.add_patch(polygon)
        plt.draw()

    def filter_spots(self, _):
        # Filter spots within the selected polygon ROI
        coords = self.adata.obsm["spatial"] * self.scale_factor
        in_roi = self.polygon_path.contains_points(coords)
        self.selected_spots = self.adata[in_roi].copy()
        print(coords.shape)
        # Update visualization to show filtered spots
        if self.has_native_spot_size:
            sc.pl.spatial(self.selected_spots[::20], color=None, show=True, title="Filtered ROI Spots")
        else:
            sc.pl.spatial(self.selected_spots[::20], color=None, show=True,
                          title="Filtered ROI Spots", spot_size=self.spot_size)
        print("Filtered spots based on selected ROI. New adata object is stored in self.selected_spots.")

    def clear_selection(self, _):
        # Clear any existing ROI and selections
        self.ax.patches.clear()  # Remove drawn polygon
        self.selected_spots = None
        plt.draw()
        print("Cleared the ROI selection.")

# --- Run ROI selection on each slice and save ---
# Launch interactive tool, draw polygon around MHb, click Filter ROI, then save
app = ScanpyInteractivePolygonApp(adata_spatial, color='total_counts')

adata_roi_1 = app.selected_spots.copy()
adata_roi_1.write(os.path.join(SpatialBaseDirectory, 'habenula_roi_slice1.h5ad'))

# Repeat for second slice, then read both back in
adata_roi_1 = sc.read(os.path.join(SpatialBaseDirectory, 'habenula_roi_slice1.h5ad'))
adata_roi_2 = sc.read(os.path.join(SpatialBaseDirectory, 'habenula_roi_slice2.h5ad'))

# --- Combine ROI barcodes from both slices ---
barcodes_1   = adata_roi_1.obs_names.tolist()
barcodes_2   = adata_roi_2.obs_names.tolist()
roi_barcodes = set(barcodes_1 + barcodes_2)

# Filter to MHb ROI spots
adata_spatial_roi = adata_spatial[adata_spatial.obs_names.isin(roi_barcodes)].copy()

# =============================================================================
# PREPARE CELL2LOCATION INPUTS
# =============================================================================

# --- Filter snRNA-seq reference to Food Control only ---
# Visium HD slices are from control animals only
adata_ref_ctrl = adata_ref_raw[adata_ref_raw.obs['condition'] == 3].copy()

# --- Align genes between reference and spatial data ---
common_genes = np.intersect1d(adata_ref_ctrl.var_names, adata_spatial_roi.var_names)

adata_ref_cell2location = adata_ref_ctrl[:, common_genes].copy()
adata_sp_cell2location  = adata_spatial_roi[:, common_genes].copy()

print(f"Shared genes: {len(common_genes)}")

# =============================================================================
# CELL2LOCATION
# =============================================================================
from cell2location.models import RegressionModel

# --- Train regression model on snRNA-seq reference ---
RegressionModel.setup_anndata(
    adata=adata_ref_cell2location,
    labels_key='cell2loc_annotation',
    batch_key='batch'
)

reg_model = RegressionModel(adata_ref_cell2location)
reg_model.view_anndata_setup()

reg_model.train(
    max_epochs=250,
    accelerator='gpu'
)

# --- Export posterior and extract cell type signatures ---
adata_ref_cell2location = reg_model.export_posterior(
    adata_ref_cell2location,
    sample_kwargs={"num_samples": 1000, "batch_size": 2500}
)

inf_aver = adata_ref_cell2location.varm["means_per_cluster_mu_fg"]

# --- Set up and train Cell2location spatial model ---
from cell2location.models import Cell2location

Cell2location.setup_anndata(
    adata=adata_sp_cell2location,
    batch_key='sample'
)

mod = Cell2location(
    adata_sp_cell2location,
    cell_state_df=inf_aver,
    N_cells_per_location=2,
    detection_alpha=20
)

mod.view_anndata_setup()

import torch
torch.set_num_threads(64)

mod.train(
    max_epochs=2000,
    batch_size=8192,
    train_size=1,
    accelerator='gpu'
)

# --- Export spatial posterior ---
adata_sp_cell2location = mod.export_posterior(
    adata_sp_cell2location,
    sample_kwargs={"num_samples": 100, "batch_size": 2048}
)

q05_cell_abundance = adata_sp_cell2location.obsm["q05_cell_abundance_w_sf"]

# --- Clean up cell abundance column names ---
q05_cell_abundance = q05_cell_abundance.copy()
q05_cell_abundance.columns = [
    c.replace("q05cell_abundance_w_sf_means_per_cluster_mu_fg_", "")
    for c in q05_cell_abundance.columns
]

# --- Assign dominant cell type per spot ---
adata_sp_cell2location.obs["cell2location_top_type"]  = q05_cell_abundance.idxmax(axis=1)
adata_sp_cell2location.obs["cell2location_top_score"] = q05_cell_abundance.max(axis=1)

# --- Store per-cell-type abundance scores in obs ---
for ct in q05_cell_abundance.columns:
    adata_sp_cell2location.obs[ct] = q05_cell_abundance[ct]

# --- Save cell2location results ---
results_file = os.path.join(SpatialBaseDirectory, sample_name + '_cell2location_results.h5ad')
adata_sp_cell2location.write(results_file)
