# =============================================================================
# An orphan receptor reshapes opioid signaling and controls opioid intake
# Single-cell RNA sequencing analysis pipeline
# =============================================================================

# --- Imports ---
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import scanpy as sc

# --- Configuration ---
BaseDirectory = '/path/to/data/'
sample_name = 'sample_name'
os.chdir(BaseDirectory)

# --- Scanpy Settings ---
results_file = os.path.join(BaseDirectory, sample_name + '_scanpy_results.h5ad')
results_file_partial = os.path.join(BaseDirectory, sample_name + '_scanpy_adata_preHVGselection.h5ad')
sc.settings.verbosity = 3
sc.settings.n_jobs = 8
sc.logging.print_header()
sc.set_figure_params(fontsize=14, dpi=80, dpi_save=300, format='svg')
matplotlib.rcParams.update({
    'text.usetex': False,
    'font.family': 'stixgeneral',
    'mathtext.fontset': 'stix',
})
color_map = 'inferno'

# --- Data Loading ---
# CellBender FPR=0.01 filtered outputs used as input.
# Repeat for each sample (2 oxycodone, 3 food control).
adata_oxy_1 = sc.read_10x_h5('/path/to/cellbender/SAMPLE_OXY_1/cellbender_feature_bc_matrix_FPR_0.01_filtered.h5')
# adata_oxy_2  = sc.read_10x_h5('/path/to/cellbender/SAMPLE_OXY_2/...')
# adata_food_1 = sc.read_10x_h5('/path/to/cellbender/SAMPLE_FOOD_1/...')
# etc.

for ad in [adata_oxy_1, adata_oxy_2, adata_food_1, adata_food_2, adata_food_3]:
    ad.var_names_make_unique()

# --- Barcode Loading ---
# CellBender cell barcodes used to validate that AnnData cells match expected barcodes.
# Repeat for each sample.
cells_oxy_1 = pd.read_csv('/path/to/cellbender/SAMPLE_OXY_1/cellbender_feature_bc_matrix_FPR_0.01_cell_barcodes.csv',
                           sep='\t', names=['barcode'])
# cells_oxy_2  = pd.read_csv('/path/to/cellbender/SAMPLE_OXY_2/...')
# cells_food_1 = pd.read_csv('/path/to/cellbender/SAMPLE_FOOD_1/...')
# etc.

# --- Barcode Validation ---
pairs = [
    ("OXY_1",  adata_oxy_1,  cells_oxy_1),
    ("OXY_2",  adata_oxy_2,  cells_oxy_2),
    ("FOOD_1", adata_food_1, cells_food_1),
    ("FOOD_2", adata_food_2, cells_food_2),
    ("FOOD_3", adata_food_3, cells_food_3),
]
for label, ad, df in pairs:
    n_adata = ad.n_obs
    n_cells = len(df)
    match = "MATCH" if n_adata == n_cells else "MISMATCH"
    print(f"{label}: AnnData cells = {n_adata}, Barcodes = {n_cells} -> {match}")

# --- Barcode Annotation ---
barcode_dict = {
    "OXY_1":  cells_oxy_1,
    "OXY_2":  cells_oxy_2,
    "FOOD_1": cells_food_1,
    "FOOD_2": cells_food_2,
    "FOOD_3": cells_food_3,
}
sample_map = {"OXY_1": 1, "OXY_2": 2, "FOOD_1": 3, "FOOD_2": 4, "FOOD_3": 5}
anno_dict = {}
for name, df in barcode_dict.items():
    base_barcode = df["barcode"].astype(str).str.split("-", n=1).str[0]
    anno_dict[name] = pd.DataFrame({
        "barcode": base_barcode.values,
        "sample":  sample_map[name]
    })

anno_oxy_1  = anno_dict["OXY_1"]
anno_oxy_2  = anno_dict["OXY_2"]
anno_food_1 = anno_dict["FOOD_1"]
anno_food_2 = anno_dict["FOOD_2"]
anno_food_3 = anno_dict["FOOD_3"]

# --- Condition Assignment ---
# Condition 1: Oxycodone
# Condition 3: Food Control
for df in [anno_oxy_1, anno_oxy_2]:
    df["condition"] = 1

for df in [anno_food_1, anno_food_2, anno_food_3]:
    df["condition"] = 3

# --- Convert condition to categorical ---
for df in [anno_oxy_1, anno_oxy_2, anno_food_1, anno_food_2, anno_food_3]:
    df["condition"] = pd.Categorical(df["condition"], categories=[1, 3])

# --- Apply condition labels to each AnnData object ---
adata_oxy_1.obs["condition"]  = anno_oxy_1["condition"].values
adata_oxy_2.obs["condition"]  = anno_oxy_2["condition"].values
adata_food_1.obs["condition"] = anno_food_1["condition"].values
adata_food_2.obs["condition"] = anno_food_2["condition"].values
adata_food_3.obs["condition"] = anno_food_3["condition"].values

# --- Make barcodes unique across samples by appending sample suffix ---
adata_oxy_1.obs.index  = adata_oxy_1.obs.index.str[:-2]  + "-1"
adata_oxy_2.obs.index  = adata_oxy_2.obs.index.str[:-2]  + "-9"
adata_food_1.obs.index = adata_food_1.obs.index.str[:-2] + "-5"
adata_food_2.obs.index = adata_food_2.obs.index.str[:-2] + "-10"
adata_food_3.obs.index = adata_food_3.obs.index.str[:-2] + "-11"

# --- Concatenate all samples into a single AnnData object ---
adata = adata_oxy_1.concatenate(
    adata_oxy_2,
    adata_food_1, adata_food_2, adata_food_3
)

# --- Extract batch from barcode suffix ---
adata.obs["batch"] = (
    adata.obs.index
    .to_series()
    .astype(str)
    .str.split("-", expand=True)
    .iloc[:, 1]
    .astype(int)
)

# --- Initial QC Exploration ---
# Standard CellBender output — no additional ambient RNA correction applied
sc.pl.highest_expr_genes(adata, n_top=50, save='_' + sample_name + '_highestExpressingGenes')
sc.pp.calculate_qc_metrics(adata, inplace=True)

# --- Plot Raw QC Histograms ---
# Axis limits are adjusted per dataset to best reflect the distribution
fig, axs = plt.subplots(1, 4, figsize=(15, 4))
sns.histplot(adata.obs["total_counts"], kde=False, ax=axs[0])
sns.histplot(adata.obs["total_counts"][adata.obs["total_counts"] < 18000], kde=False, bins=40, ax=axs[1])
sns.histplot(adata.obs["n_genes_by_counts"], kde=False, bins=60, ax=axs[2])
sns.histplot(adata.obs["n_genes_by_counts"][adata.obs["n_genes_by_counts"] < 7000], kde=False, bins=60, ax=axs[3])
plt.savefig('figures/' + sample_name + '_Counts_Genes_CellBenderRaw.' + sc.settings.file_format_figs)

# --- Save checkpoint before filtering ---
results_file_partial1 = os.path.join(BaseDirectory, sample_name + '_scanpy_adata_preFILTERCELLSANDGENES.h5ad')
adata.write(results_file_partial1)
# To restore: adata = sc.read(results_file_partial1)

# --- Filter Cells and Genes ---
# Thresholds determined by inspection of QC histograms above
min_genes  = 300
max_genes  = 6000
min_counts = 350
max_counts = 15000
min_cells  = 3

sc.pp.filter_cells(adata, min_genes=min_genes)
sc.pp.filter_cells(adata, max_genes=max_genes)
sc.pp.filter_cells(adata, min_counts=min_counts)
sc.pp.filter_cells(adata, max_counts=max_counts)
sc.pp.filter_genes(adata, min_cells=min_cells)

# --- Calculate Mitochondrial Content ---
mito_genes = adata.var_names.str.startswith('mt-')
adata.obs['percent_mito'] = np.sum(adata[:, mito_genes].X, axis=1).A1 / np.sum(adata.X, axis=1).A1
adata.obs['n_counts'] = adata.X.sum(axis=1).A1

sc.pl.violin(adata, ['n_genes', 'n_counts', 'percent_mito'],
             jitter=0.4, multi_panel=True,
             save='_' + sample_name + '_plot_percentMito')
sc.pl.scatter(adata, x='n_counts', y='percent_mito',
              save='_' + sample_name + '_mito_counts')
sc.pl.scatter(adata, x='n_counts', y='n_genes',
              save='_' + sample_name + '_genes_counts')

# --- Save checkpoint before mitochondrial filtering ---
# Raw counts preserved here — used as input for cell2location reference
results_file_premito = os.path.join(BaseDirectory, sample_name + '_scanpy_adata_preMITO.h5ad')
adata.write(results_file_premito)
# To restore: adata = sc.read(results_file_premito)

# --- Mitochondrial Filtering ---
max_mito = 0.05
adata = adata[adata.obs['percent_mito'] < max_mito, :].copy()

sc.pl.scatter(adata, x='n_counts', y='percent_mito',
              save='_' + sample_name + '_filtered_mito_counts',
              title='Filtered < ' + str(max_mito) + ' percent mito')

sc.pl.violin(adata, ['n_genes', 'n_counts', 'percent_mito'],
             jitter=0.4, multi_panel=True,
             save='_' + sample_name + '_plot_mitoCountsGenes_filtered' + str(max_mito))

sc.pl.violin(adata, ['n_genes', 'n_counts', 'percent_mito'],
             jitter=0.4, multi_panel=True,
             save='_' + sample_name + '_plot_GenesCountsMito_MaxMito' + str(max_mito) + '_MinCounts' + str(min_counts))

sc.pl.scatter(adata, x='n_counts', y='percent_mito',
              save='_' + sample_name + '_mito_Max' + str(max_mito) + '_MinCounts' + str(min_counts))

sc.pl.scatter(adata, x='n_counts', y='n_genes',
              save='_' + sample_name + '_genes_filtered_MaxMito' + str(max_mito) + '_MinCounts' + str(min_counts))

# =============================================================================
# DOUBLET DETECTION
# =============================================================================
import scrublet as scr

# Initialise doublet columns
adata.obs['doublet_score'] = 0.0
adata.obs['predicted_doublet'] = False

# Run Scrublet per batch
for batch in adata.obs['batch'].unique():
    print(f'\nProcessing batch: {batch}')
    mask = adata.obs['batch'] == batch
    adata_batch = adata[mask].copy()

    scrub = scr.Scrublet(adata_batch.X, expected_doublet_rate=0.06)
    doublet_scores, predicted_doublets = scrub.scrub_doublets()

    results_df = pd.DataFrame({
        'doublet_score': doublet_scores,
        'predicted_doublet': predicted_doublets
    }, index=adata_batch.obs_names)

    adata.obs.loc[adata_batch.obs_names, 'doublet_score'] = results_df['doublet_score']
    adata.obs.loc[adata_batch.obs_names, 'predicted_doublet'] = results_df['predicted_doublet']

    print(f'  Threshold: {scrub.threshold_}')
    print(f'  Doublets: {predicted_doublets.sum()} ({predicted_doublets.mean()*100:.2f}%)')

# Remove predicted doublets
adata_fresh = adata[adata.obs["predicted_doublet"] == False].copy()
print(f'Total doublets removed: {adata.obs["predicted_doublet"].sum()}')
print(f'Cells remaining: {adata_fresh.n_obs}')

adata = adata_fresh

# =============================================================================
# NORMALIZATION AND PREPROCESSING
# =============================================================================

# --- Normalize and Log Transform ---
sc.pp.normalize_total(adata, target_sum=1e4, max_fraction=0.05, exclude_highly_expressed=True)
sc.pp.log1p(adata)

# --- Convert batch to categorical ---
adata.obs["batch"] = adata.obs["batch"].astype("category")

# --- Highly Variable Gene Selection ---
# batch_key ensures HVGs are selected consistently across samples
min_mean = 0.1
max_mean = 1.5
min_disp = 0.2

sc.pp.highly_variable_genes(adata, min_mean=min_mean, max_mean=max_mean,
                             min_disp=min_disp, batch_key='batch')
# Adds to adata.var: 'highly_variable', 'means', 'dispersions', 'dispersions_norm'

# Plot dispersions and means to inform parameter refinement
sc.pl.scatter(adata, x='n_cells', y='dispersions',
              save='_' + sample_name + '_dispersions', title='Dispersions')
sc.pl.scatter(adata, x='n_cells', y='dispersions_norm',
              save='_' + sample_name + '_dispersions_norm', title='Dispersions Normalized')
sc.pl.scatter(adata, x='n_cells', y='means',
              save='_' + sample_name + '_means', title='Means')

# --- Summarise HVG Selection ---
adata.var.to_excel(os.path.join(BaseDirectory, 'Adata_var_raw_preFiltering.xlsx'))

num_hvgs     = adata.var.loc[adata.var.highly_variable == 1].shape[0]
total_genes  = adata.var.shape[0]
hvg_fraction = round((num_hvgs / total_genes), 4)
print(f"{hvg_fraction * 100}% of genes marked highly variable with current parameters")

# --- Filter to Highly Variable Genes ---
sc.pl.highly_variable_genes(adata, save='_' + sample_name + '_highlyVariableGenes')
adata.raw = adata   # store full normalized gene set before HVG subsetting
adata = adata[:, adata.var['highly_variable']].copy()

# --- Export HVG List ---
adata.var.to_excel(os.path.join(BaseDirectory,
    sample_name + '_HighlyVariableGenes_minMean' + str(min_mean) +
    '_maxMean' + str(max_mean) + '_minDisp' + str(min_disp) + '.xlsx'))

# --- Scale Data ---
sc.pp.scale(adata, max_value=10)

# --- PCA ---
# n_comps between 15–30 is typical; inspect variance ratio plot to find the elbow
n_comps = 30
sc.tl.pca(adata, n_comps=n_comps, svd_solver='arpack')

sc.pl.pca_variance_ratio(adata, log=True,
                          save='_' + str(n_comps) + '_ncomps_PCA_VarianceRatio_log')
sc.pl.pca_variance_ratio(adata, log=False,
                          save='_' + str(n_comps) + '_ncomps_PCA_VarianceRatio_linear')

# --- Select Number of PCs ---
# Choose n_pcs based on the elbow in the linear variance ratio plot above
n_pcs = 15
sc.pl.pca_overview(adata, save='_' + sample_name + '_' + str(n_pcs) + 'PCs_PCA_Overview')
sc.pl.pca_loadings(adata, components=list(np.arange(1, n_pcs + 1)),
                   save='_' + sample_name + '_' + str(n_pcs) + '_PCs')

# =============================================================================
# HARMONY BATCH CORRECTION
# =============================================================================
import harmonypy as hm

Z = adata.obsm["X_pca"][:, :n_pcs]
ho = hm.run_harmony(Z, adata.obs, vars_use=["batch"], max_iter_harmony=30)
adata.obsm["X_pca_harmony"] = ho.Z_corr.T

# =============================================================================
# CLUSTERING
# =============================================================================

# --- Neighborhood Graph ---
n_neighbors = 30
sc.pp.neighbors(adata, use_rep="X_pca_harmony", n_neighbors=n_neighbors, n_pcs=n_pcs)

# --- UMAP Embedding ---
min_dist = 0.1
sc.tl.umap(adata, min_dist=min_dist)

# --- Leiden Clustering ---
# Resolution controls cluster granularity — lower = fewer clusters
# n_iterations=-1 runs until convergence
resolution = 0.4
iterations = -1
sc.tl.leiden(adata, resolution=resolution, n_iterations=iterations)

sc.pl.umap(adata, color=['leiden'], use_raw=False, wspace=0.5,
           save='_' + sample_name + '_' + str(resolution) + 'resolution_clusters_leiden')

# --- Save Processed AnnData ---
results_file = os.path.join(BaseDirectory, sample_name + '_processed.h5ad')
adata.write(results_file)

# --- Condition-Leiden Pairs ---
pairs_leid = list(zip(adata.obs['condition'], adata.obs['leiden'].astype('int')))
adata.obs['pairs_leiden'] = pairs_leid
adata.obs['leiden'] = adata.obs['leiden'].values.remove_unused_categories()

# Count cells per condition-cluster combination
counts_leid = adata.obs['pairs_leiden'].value_counts().sort_index()
print(counts_leid)

adata.obs['pairs_leiden'] = adata.obs['pairs_leiden'].astype('category')

# --- Differential Gene Expression ---
adata.obs['condition'] = adata.obs['condition'].astype('category')
sc.settings.verbosity = 2
method = 't-test'  # alternatives: 't-test_overestim_var', 'wilcoxon', 'logreg'

# DEGs by condition (all cells)
sc.tl.rank_genes_groups(adata, 'condition', method=method, use_raw=False)
sc.pl.rank_genes_groups(adata, groupby='condition', n_genes=25, sharey=False,
                        save='_' + sample_name + '_' + method + '_conditions')

# DEGs by Leiden cluster
sc.tl.rank_genes_groups(adata, 'leiden', method=method, use_raw=False)
sc.pl.rank_genes_groups(adata, groupby='leiden', n_genes=25, sharey=False,
                        save='_' + sample_name + '_' + method + '_clusters_leiden')

# DEGs by condition within each Leiden cluster
sc.tl.rank_genes_groups(adata, 'pairs_leiden', method=method, use_raw=False)
sc.pl.rank_genes_groups(adata, groupby='pairs_leiden', n_genes=25, sharey=False,
                        save='_' + sample_name + '_' + method + '_clusters_grouped_leiden')

# --- Cluster Marker Genes (HVG-filtered) ---
method         = 't-test'
cluster_method = 'leiden'
n_genes        = adata.var.shape[0]

sc.tl.rank_genes_groups(adata, cluster_method, use_raw=False, pts=True, n_genes=n_genes, method=method)
sc.pl.rank_genes_groups(adata, groupby=cluster_method, use_raw=False, n_genes=25, sharey=False,
                        save='_' + sample_name + '_' + method + '_' + cluster_method + '_clusters')

table = pd.DataFrame(adata.uns['rank_genes_groups']['names']).head(n_genes)
table.to_excel(os.path.join(BaseDirectory,
    sample_name + '_' + method + '_' + cluster_method + '_cluster_table_' + str(n_genes) + 'genes.xlsx'),
    engine='openpyxl')

result = adata.uns['rank_genes_groups']
groups = result['names'].dtype.names
pval_table = pd.DataFrame(
    {group + '_' + key[:1]: result[key][group]
     for group in groups for key in ['names', 'pvals_adj']}).head(n_genes)
pval_table.to_excel(os.path.join(BaseDirectory,
    sample_name + '_' + method + '_pval_table_' + cluster_method + '_clusters_' + str(n_genes) + 'genes_corrected.xlsx'),
    engine='openpyxl')

# --- Cluster Marker Genes (raw counts) ---
sc.tl.rank_genes_groups(adata, cluster_method, use_raw=True, pts=True, n_genes=n_genes, method=method)
sc.pl.rank_genes_groups(adata, groupby=cluster_method, use_raw=True, n_genes=25, sharey=False,
                        save='_' + sample_name + '_' + method + '_' + cluster_method + '_clustersRAW')

table = pd.DataFrame(adata.uns['rank_genes_groups']['names']).head(n_genes)
table.to_excel(os.path.join(BaseDirectory,
    sample_name + '_' + method + '_' + cluster_method + '_cluster_table_' + str(n_genes) + 'genesRAW.xlsx'),
    engine='openpyxl')

result = adata.uns['rank_genes_groups']
groups = result['names'].dtype.names
pval_table = pd.DataFrame(
    {group + '_' + key[:1]: result[key][group]
     for group in groups for key in ['names', 'pvals_adj']}).head(n_genes)
pval_table.to_excel(os.path.join(BaseDirectory,
    sample_name + '_' + method + '_pval_table_' + cluster_method + '_clusters_' + str(n_genes) + 'genesRAW_corrected.xlsx'),
    engine='openpyxl')

# --- Condition-Cluster Pair Setup for DEG Comparisons ---
g1n = 'ControlOxy'
g3n = 'ControlFood'
groupNames = {"1": g1n, "3": g3n}

cluster_method = 'leiden'

pairs = list(zip(adata.obs['condition'], adata.obs[cluster_method].astype('str')))
adata.obs['pairs_' + cluster_method] = pairs
adata.obs['pairs_leiden'] = adata.obs['pairs_leiden'].astype('str')

pairs     = adata.obs['pairs_' + cluster_method].tolist()
pairs_set = list(set(pairs))
s         = sorted(pairs_set)

# --- Split pairs by condition ---
list1 = [x for x in s if x.startswith("(1,")]   # oxycodone
list3 = [x for x in s if x.startswith("(3,")]   # food control

for label, lst in [("Oxycodone", list1), ("Food Control", list3)]:
    print(f"{label}: {len(lst)} clusters")

# --- Define Pairwise Comparisons ---
# Oxycodone vs Food Control (conditions 1 vs 3)
lz_leiden_13 = list(zip(list1, list3))

# --- Create DEG Output Directory ---
subfolder_name = f"DiffExp_{g1n}_vs_{g3n}"
output_dir = os.path.join(BaseDirectory, subfolder_name)
os.makedirs(output_dir, exist_ok=True)

lz_leiden = lz_leiden_13

# --- Pairwise DEG Analysis per Cluster ---
method       = 't-test'
n_genes      = adata.var.shape[0]
list2compare = lz_leiden

### GENES UPREGULATED IN FOOD CONTROL USING RAW DATA
cat = pd.DataFrame()
for i in list2compare:
    sc.tl.rank_genes_groups(adata, 'pairs_leiden', groups=[str(i[1])], reference=str(i[0]),
                             use_raw=True, n_genes=n_genes, method=method)
    result = adata.uns['rank_genes_groups']
    groups = result['names'].dtype.names
    pval_table = pd.DataFrame({
        group + '_' + key[:1]: result[key][group]
        for group in groups for key in ['names', 'pvals_adj']
    }).head(n_genes)
    cat = pd.concat([cat, pval_table], axis=1)
cat.to_excel(os.path.join(output_dir,
    f'{sample_name}_DiffExp_Upregulated{g3n}_{method}_leiden_{n_genes}genes_rawData_adj.xlsx'))

### GENES UPREGULATED IN OXYCODONE USING RAW DATA
cat = pd.DataFrame()
for i in list2compare:
    sc.tl.rank_genes_groups(adata, 'pairs_leiden', groups=[str(i[0])], reference=str(i[1]),
                             use_raw=True, n_genes=n_genes, method=method)
    result = adata.uns['rank_genes_groups']
    groups = result['names'].dtype.names
    pval_table = pd.DataFrame({
        group + '_' + key[:1]: result[key][group]
        for group in groups for key in ['names', 'pvals_adj']
    }).head(n_genes)
    cat = pd.concat([cat, pval_table], axis=1)
cat.to_excel(os.path.join(output_dir,
    f'{sample_name}_DiffExp_Upregulated{g1n}_{method}_leiden_{n_genes}genes_rawData_adj.xlsx'))

### GENES UPREGULATED IN FOOD CONTROL USING HVGs
cat = pd.DataFrame()
for i in list2compare:
    sc.tl.rank_genes_groups(adata, 'pairs_leiden', groups=[str(i[1])], reference=str(i[0]),
                             use_raw=False, n_genes=n_genes, method=method)
    result = adata.uns['rank_genes_groups']
    groups = result['names'].dtype.names
    pval_table = pd.DataFrame({
        group + '_' + key[:1]: result[key][group]
        for group in groups for key in ['names', 'pvals_adj']
    }).head(n_genes)
    cat = pd.concat([cat, pval_table], axis=1)
cat.to_excel(os.path.join(output_dir,
    f'{sample_name}_DiffExp_Upregulated{g3n}_{method}_leiden_{n_genes}genes_filteredHVGs_adj.xlsx'))

### GENES UPREGULATED IN OXYCODONE USING HVGs
cat = pd.DataFrame()
for i in list2compare:
    sc.tl.rank_genes_groups(adata, 'pairs_leiden', groups=[str(i[0])], reference=str(i[1]),
                             use_raw=False, n_genes=n_genes, method=method)
    result = adata.uns['rank_genes_groups']
    groups = result['names'].dtype.names
    pval_table = pd.DataFrame({
        group + '_' + key[:1]: result[key][group]
        for group in groups for key in ['names', 'pvals_adj']
    }).head(n_genes)
    cat = pd.concat([cat, pval_table], axis=1)
cat.to_excel(os.path.join(output_dir,
    f'{sample_name}_DiffExp_Upregulated{g1n}_{method}_leiden_{n_genes}genes_filteredHVGs_adj.xlsx'))

# --- Save Final AnnData ---
results_file = os.path.join(BaseDirectory, sample_name + '_final.h5ad')
adata.write(results_file)

# =============================================================================
# MHb SUBCLUSTERING
# =============================================================================

# --- Isolate MHb Clusters ---
# Leiden clusters 8 and 9 correspond to the medial habenula
adata_mhb = adata[adata.obs['leiden'].isin(['8', '9'])].copy()

# --- Restore full gene set from raw ---
# Data is already normalized and log1p transformed — no renormalization needed
adata_mhb_full = adata_mhb.raw.to_adata()
adata_mhb_full.obs = adata_mhb.obs.copy()

# --- HVG Selection (initial pass to inform parameters) ---
sc.pp.highly_variable_genes(adata_mhb_full)

sc.pl.scatter(adata_mhb_full, x='n_cells', y='dispersions',
              save='_' + sample_name + '_MHb_dispersions', title='Dispersions')
sc.pl.scatter(adata_mhb_full, x='n_cells', y='dispersions_norm',
              save='_' + sample_name + '_MHb_dispersions_norm', title='Dispersions Normalized')
sc.pl.scatter(adata_mhb_full, x='n_cells', y='means',
              save='_' + sample_name + '_MHb_means', title='Means')

# --- HVG Selection with refined parameters ---
min_mean = 0.1
max_mean = 1.3
min_disp = 0.2

sc.pp.highly_variable_genes(adata_mhb_full, min_mean=min_mean, max_mean=max_mean,
                             min_disp=min_disp, batch_key='batch')
# Adds to adata.var: 'highly_variable', 'means', 'dispersions', 'dispersions_norm'

# --- Subset to HVGs and scale ---
adata_mhb_full.raw = adata_mhb_full
adata_mhb_sub = adata_mhb_full[:, adata_mhb_full.var['highly_variable']].copy()

sc.pp.scale(adata_mhb_sub, max_value=10)

# --- PCA ---
n_comps = 30
sc.tl.pca(adata_mhb_sub, n_comps=n_comps, svd_solver='arpack')

sc.pl.pca_variance_ratio(adata_mhb_sub, log=True,
                          save='_' + sample_name + '_MHb_' + str(n_comps) + '_PCA_VarianceRatio_log')
sc.pl.pca_variance_ratio(adata_mhb_sub, log=False,
                          save='_' + sample_name + '_MHb_' + str(n_comps) + '_PCA_VarianceRatio_linear')

# --- Select Number of PCs ---
# Choose n_pcs based on the elbow in the linear variance ratio plot above
n_pcs = 11
sc.pl.pca_overview(adata_mhb_sub, save='_' + sample_name + '_MHb_' + str(n_pcs) + 'PCs_PCA_Overview')
sc.pl.pca_loadings(adata_mhb_sub, components=list(np.arange(1, n_pcs + 1)),
                   save='_' + sample_name + '_MHb_' + str(n_pcs) + '_PCs')

# =============================================================================
# HARMONY BATCH CORRECTION (MHb)
# =============================================================================

Z = adata_mhb_sub.obsm["X_pca"][:, :n_pcs]
ho = hm.run_harmony(Z, adata_mhb_sub.obs, vars_use=["batch"], max_iter_harmony=30)
adata_mhb_sub.obsm["X_pca_harmony"] = ho.Z_corr.T

# =============================================================================
# CLUSTERING (MHb)
# =============================================================================

# --- Neighborhood Graph ---
n_neighbors = 30
sc.pp.neighbors(adata_mhb_sub, use_rep="X_pca_harmony", n_neighbors=n_neighbors, n_pcs=n_pcs)

# --- UMAP Embedding ---
min_dist = 0.1
sc.tl.umap(adata_mhb_sub, min_dist=min_dist)

# --- Leiden Clustering ---
# Resolution controls cluster granularity — lower = fewer clusters
resolution = 0.4
iterations = -1
sc.tl.leiden(adata_mhb_sub, resolution=resolution, n_iterations=iterations, key_added='leiden_mhb')

sc.pl.umap(adata_mhb_sub, color=['leiden_mhb'], use_raw=False, wspace=0.5,
           save='_' + sample_name + '_MHb_' + str(resolution) + 'resolution_clusters_leiden')

# --- Condition-Subcluster Pairs ---
pairs_leid_mhb = list(zip(adata_mhb_sub.obs['condition'], adata_mhb_sub.obs['leiden_mhb'].astype('int')))
adata_mhb_sub.obs['pairs_leiden_mhb'] = pairs_leid_mhb
adata_mhb_sub.obs['pairs_leiden_mhb'] = adata_mhb_sub.obs['pairs_leiden_mhb'].astype('category')

# --- Differential Gene Expression ---
adata_mhb_sub.obs['condition'] = adata_mhb_sub.obs['condition'].astype('category')
sc.settings.verbosity = 2
method = 't-test'  # alternatives: 't-test_overestim_var', 'wilcoxon', 'logreg'

# DEGs by condition (all MHb cells)
sc.tl.rank_genes_groups(adata_mhb_sub, 'condition', method=method, use_raw=False)
sc.pl.rank_genes_groups(adata_mhb_sub, groupby='condition', n_genes=25, sharey=False,
                        save='_' + sample_name + '_MHb_' + method + '_conditions')

# DEGs by MHb subcluster
sc.tl.rank_genes_groups(adata_mhb_sub, 'leiden_mhb', method=method, use_raw=False)
sc.pl.rank_genes_groups(adata_mhb_sub, groupby='leiden_mhb', n_genes=25, sharey=False,
                        save='_' + sample_name + '_MHb_' + method + '_clusters_leiden_mhb')

# DEGs by condition within each MHb subcluster
sc.tl.rank_genes_groups(adata_mhb_sub, 'pairs_leiden_mhb', method=method, use_raw=False)
sc.pl.rank_genes_groups(adata_mhb_sub, groupby='pairs_leiden_mhb', n_genes=25, sharey=False,
                        save='_' + sample_name + '_MHb_' + method + '_clusters_grouped_leiden_mhb')

# --- Cluster Marker Genes (HVG subset) ---
method         = 't-test'
cluster_method = 'leiden_mhb'
n_genes        = adata_mhb_sub.var.shape[0]

sc.tl.rank_genes_groups(adata_mhb_sub, cluster_method, use_raw=False, pts=True, n_genes=n_genes, method=method)
sc.pl.rank_genes_groups(adata_mhb_sub, groupby=cluster_method, use_raw=False, n_genes=25, sharey=False,
                        save='_' + sample_name + '_MHb_' + method + '_' + cluster_method + '_clusters')

table = pd.DataFrame(adata_mhb_sub.uns['rank_genes_groups']['names']).head(n_genes)
table.to_excel(os.path.join(BaseDirectory,
    sample_name + '_MHb_' + method + '_' + cluster_method + '_cluster_table_' + str(n_genes) + 'genes.xlsx'),
    engine='openpyxl')

result = adata_mhb_sub.uns['rank_genes_groups']
groups = result['names'].dtype.names
pval_table = pd.DataFrame(
    {group + '_' + key[:2]: result[key][group]
     for group in groups for key in ['names', 'pvals_adj']}).head(n_genes)
pval_table.to_excel(os.path.join(BaseDirectory,
    sample_name + '_MHb_' + method + '_pval_table_' + cluster_method + '_clusters_' + str(n_genes) + 'genes_corrected.xlsx'),
    engine='openpyxl')

# --- Cluster Marker Genes (raw counts) ---
sc.tl.rank_genes_groups(adata_mhb_sub, cluster_method, use_raw=True, pts=True, n_genes=n_genes, method=method)
sc.pl.rank_genes_groups(adata_mhb_sub, groupby=cluster_method, use_raw=True, n_genes=25, sharey=False,
                        save='_' + sample_name + '_MHb_' + method + '_' + cluster_method + '_clustersRAW')

table = pd.DataFrame(adata_mhb_sub.uns['rank_genes_groups']['names']).head(n_genes)
table.to_excel(os.path.join(BaseDirectory,
    sample_name + '_MHb_' + method + '_' + cluster_method + '_cluster_table_' + str(n_genes) + 'genesRAW.xlsx'),
    engine='openpyxl')

result = adata_mhb_sub.uns['rank_genes_groups']
groups = result['names'].dtype.names
pval_table = pd.DataFrame(
    {group + '_' + key[:2]: result[key][group]
     for group in groups for key in ['names', 'pvals_adj']}).head(n_genes)
pval_table.to_excel(os.path.join(BaseDirectory,
    sample_name + '_MHb_' + method + '_pval_table_' + cluster_method + '_clusters_' + str(n_genes) + 'genesRAW_corrected.xlsx'),
    engine='openpyxl')

# --- Condition-Subcluster Pair Setup for Pairwise DEGs ---
g1n = 'ControlOxy'
g3n = 'ControlFood'
groupNames = {"1": g1n, "3": g3n}

cluster_method = 'MHb_final'   # annotated subpopulation column

pairs = list(zip(adata_mhb_sub.obs['condition'], adata_mhb_sub.obs[cluster_method].astype('str')))
adata_mhb_sub.obs['pairs_' + cluster_method] = pairs
adata_mhb_sub.obs['pairs_' + cluster_method] = adata_mhb_sub.obs['pairs_' + cluster_method].astype('str')

pairs     = adata_mhb_sub.obs['pairs_' + cluster_method].tolist()
pairs_set = list(set(pairs))
s         = sorted(pairs_set)

# --- Split pairs by condition ---
list1 = [x for x in s if x.startswith("(1,")]   # oxycodone
list3 = [x for x in s if x.startswith("(3,")]   # food control

for label, lst in [("Oxycodone", list1), ("Food Control", list3)]:
    print(f"{label}: {len(lst)} subclusters")

# --- Define Pairwise Comparisons ---
lz_leiden_13  = list(zip(list1, list3))
lz_mhb_final  = lz_leiden_13

# --- Create MHb DEG Output Directory ---
subfolder_name = f"DiffExp_MHb_{g1n}_vs_{g3n}"
output_dir = os.path.join(BaseDirectory, subfolder_name)
os.makedirs(output_dir, exist_ok=True)

# --- Pairwise DEG Analysis per MHb Subcluster ---
method       = 't-test'
cluster_method = 'MHb_final'
n_genes      = adata_mhb_sub.var.shape[0]
list2compare = lz_mhb_final

### GENES UPREGULATED IN FOOD CONTROL — RAW DATA
cat = pd.DataFrame()
for i in list2compare:
    sc.tl.rank_genes_groups(adata_mhb_sub, 'pairs_' + cluster_method,
                             groups=[str(i[1])], reference=str(i[0]),
                             use_raw=True, n_genes=n_genes, method=method)
    result = adata_mhb_sub.uns['rank_genes_groups']
    groups = result['names'].dtype.names
    pval_table = pd.DataFrame({
        group + '_' + key[:1]: result[key][group]
        for group in groups for key in ['names', 'pvals_adj']
    }).head(n_genes)
    cat = pd.concat([cat, pval_table], axis=1)
cat.to_excel(os.path.join(output_dir,
    f'{sample_name}_DiffExp_Upregulated{g3n}_{method}_{cluster_method}_{n_genes}genes_rawData_adj.xlsx'))

### GENES UPREGULATED IN OXYCODONE — RAW DATA
cat = pd.DataFrame()
for i in list2compare:
    sc.tl.rank_genes_groups(adata_mhb_sub, 'pairs_' + cluster_method,
                             groups=[str(i[0])], reference=str(i[1]),
                             use_raw=True, n_genes=n_genes, method=method)
    result = adata_mhb_sub.uns['rank_genes_groups']
    groups = result['names'].dtype.names
    pval_table = pd.DataFrame({
        group + '_' + key[:1]: result[key][group]
        for group in groups for key in ['names', 'pvals_adj']
    }).head(n_genes)
    cat = pd.concat([cat, pval_table], axis=1)
cat.to_excel(os.path.join(output_dir,
    f'{sample_name}_DiffExp_Upregulated{g1n}_{method}_{cluster_method}_{n_genes}genes_rawData_adj.xlsx'))

### GENES UPREGULATED IN FOOD CONTROL — HVGs
cat = pd.DataFrame()
for i in list2compare:
    sc.tl.rank_genes_groups(adata_mhb_sub, 'pairs_' + cluster_method,
                             groups=[str(i[1])], reference=str(i[0]),
                             use_raw=False, n_genes=n_genes, method=method)
    result = adata_mhb_sub.uns['rank_genes_groups']
    groups = result['names'].dtype.names
    pval_table = pd.DataFrame({
        group + '_' + key[:1]: result[key][group]
        for group in groups for key in ['names', 'pvals_adj']
    }).head(n_genes)
    cat = pd.concat([cat, pval_table], axis=1)
cat.to_excel(os.path.join(output_dir,
    f'{sample_name}_DiffExp_Upregulated{g3n}_{method}_{cluster_method}_{n_genes}genes_filteredHVGs_adj.xlsx'))

### GENES UPREGULATED IN OXYCODONE — HVGs
cat = pd.DataFrame()
for i in list2compare:
    sc.tl.rank_genes_groups(adata_mhb_sub, 'pairs_' + cluster_method,
                             groups=[str(i[0])], reference=str(i[1]),
                             use_raw=False, n_genes=n_genes, method=method)
    result = adata_mhb_sub.uns['rank_genes_groups']
    groups = result['names'].dtype.names
    pval_table = pd.DataFrame({
        group + '_' + key[:1]: result[key][group]
        for group in groups for key in ['names', 'pvals_adj']
    }).head(n_genes)
    cat = pd.concat([cat, pval_table], axis=1)
cat.to_excel(os.path.join(output_dir,
    f'{sample_name}_DiffExp_Upregulated{g1n}_{method}_{cluster_method}_{n_genes}genes_filteredHVGs_adj.xlsx'))

# --- Save MHb Subclustered AnnData ---
results_file = os.path.join(BaseDirectory, sample_name + '_mhb_sub.h5ad')
adata_mhb_sub.write(results_file)
