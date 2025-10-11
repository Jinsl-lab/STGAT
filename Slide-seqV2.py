import dgl
import scanpy as sc
import numpy as np
from Model.utils import plot_connection_distribution, coords2adjacentmat, set_global_seed
from Model.GCN_aug.train import STGAT
import torch
import scipy.sparse as sp
set_global_seed(2025)
adata = sc.read_h5ad('/gemini/data-2/mob/Slide-seqV2_MoB.h5ad')
sc.pp.filter_genes(adata, min_cells=50)
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.X = np.asarray(adata.X)
adata = adata[:, adata.var['highly_variable']]
used_device = torch.device('cuda:0')
delaunay_graph = coords2adjacentmat(adata.obsm['spatial'])
adata.uns['adj'] = delaunay_graph
sparse_adj = sp.coo_matrix(delaunay_graph)
g = dgl.from_scipy(sparse_adj)
adata.uns['Spatial_Net'] = g
mean = np.mean(adata.X)
variance = np.var(adata.X)
plot_connection_distribution(adata)
from dataclasses import field
class Args:
    gpu: int = 1
    epochs: int = 400
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = field(init=False)
    hidden_dim: int = 512
    output_dim: int = 64
    alpha : float= 0.0015
    beta1 : float = 1
    beta2 : float = 1
    der = 0.5
    dfr = 0.3
    def __post_init__(self):
        if self.gpu != -1 and torch.cuda.is_available():
            self.device = 'cuda:{}'.format(self.gpu)
        else:
            self.device = 'cpu'
model = STGAT(adata, Args(), used_device, data_type='Slide-seqV2')
adata_concat = model.train()

sc.pp.neighbors(adata, use_rep='stgat')
sc.tl.leiden(adata, resolution=0.07, random_state=2025)
from sklearn.metrics import davies_bouldin_score, silhouette_score
db = davies_bouldin_score(adata.obsm['stgat'], adata.obs['leiden'])
sc = silhouette_score(adata.obsm['stgat'], adata.obs['leiden'])
print(f'Sample DB Score: {db}')#0.73749772
print(f'Sample SC Score: {sc}')#0.41490352
