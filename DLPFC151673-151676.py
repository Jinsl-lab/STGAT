import os

import anndata as ad
import dgl
import scanpy as sc
import numpy as np
from matplotlib import pyplot as plt, gridspec
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import scipy.sparse as sp
from sklearn.preprocessing import LabelEncoder
from Model.utils import plot_connection_distribution, coords2adjacentmat, set_global_seed
from Model.GCN_aug.train import STGAT
import torch

set_global_seed(2025)
used_device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
sample_ids = ['151673','151674', '151675', '151676']
adatas = []

for sample_id in sample_ids:
    adata_path = f'/gemini/data-1/dlpfc/human_DLPFC_spatial_{sample_id}.h5ad'
    adata = sc.read_h5ad(adata_path)
    sc.pp.filter_genes(adata, min_cells=50)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=9000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.X = adata.X.toarray()
    truth_path = f'/gemini/data-1/dlpfc/{sample_id}_truth.txt'
    Ann_df = pd.read_csv(truth_path, sep='\t', header=None, index_col=0)
    Ann_df.columns = ['Ground Truth']
    Ann_df[Ann_df.isna()] = "unknown"
    df = adata.obsm['spatial']
    adata.obsm['spatial'] = df[['imagerow', 'imagecol']].to_numpy()
    adata.obs['Ground Truth'] = Ann_df.loc[adata.obs_names, 'Ground Truth'].astype('category')
    adata = adata[:, adata.var['highly_variable']]
    adatas.append(adata)
import spateo as st
key_added = 'align_spatial'
st.align.group_pca(adatas, pca_key='X_pca')
aligned_slices, pis = st.align.morpho_align(
   models=adatas,
   spatial_key='spatial',
   key_added=key_added,
    device='cuda:0',
    verbose=False,
    rep_layer='X_pca',
    rep_field='obsm',
    dissimilarity='cos',
    beta=1,
    lambdaVF=1,
    max_iter=500,
   K=100,
)

adata = ad.concat(aligned_slices, label="slice_name", keys=sample_ids)
adata.obs['Ground Truth'] = adata.obs['Ground Truth'].astype('category')
adata.obs["batch_name"] = adata.obs["slice_name"].astype('category')
delaunay_graph = coords2adjacentmat(adata.obsm['align_spatial'])
adata.uns['adj'] = delaunay_graph
sparse_adj = sp.coo_matrix(delaunay_graph)
g = dgl.from_scipy(sparse_adj)
adata.uns['Spatial_Net'] = g
print(adata)
plot_connection_distribution(adata)
from dataclasses import field
class Args:
    gpu: int = 0
    epochs: int = 400
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = field(init=False)
    hidden_dim: int = 512
    output_dim: int = 64
    alpha : float= 0.01
    beta1 : float = 1
    beta2 : float = 1
    der = 0.5
    dfr = 0.3
    def __post_init__(self):
        if self.gpu != -1 and torch.cuda.is_available():
            self.device = 'cuda:{}'.format(self.gpu)
        else:
            self.device = 'cpu'

model = STGAT(adata, Args(), used_device, data_type='10X Visium')
adata_concat = model.train()

kmeans = KMeans(n_clusters=7, random_state=0)
labels = kmeans.fit_predict(adata_concat.obsm['spgat'])
adata_concat.obs['kmeans_labels'] = labels
ari_scores = []
nmi_socres = []
for sample_t in sample_ids:
    adata = adata_concat[adata_concat.obs['slice_name'] == sample_t]
    unique_domains = np.unique(adata.obs['kmeans_labels'])
    label_encoder = LabelEncoder()
    true_labels = adata_concat[adata_concat.obs['slice_name'] == sample_t].obs['Ground Truth']
    true_labels_encoded = label_encoder.fit_transform(true_labels)
    ari = adjusted_rand_score(true_labels_encoded, adata.obs['kmeans_labels'])
    nmi = normalized_mutual_info_score(true_labels_encoded, adata.obs['kmeans_labels'])
    print(f'Sample {sample_t} ARI Score: {ari}')
    print(f'Sample {sample_t} NMI Score: {nmi}')


#151673      0.66
#151674      0.63
#151675      0.57
#151676      0.64