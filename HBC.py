import dgl
import scanpy as sc
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import LabelEncoder
from Model.utils import coords2adjacentmat, set_global_seed
from Model.GCN_aug.train import STGAT
import torch
import scipy.sparse as sp
import pandas as pd
set_global_seed(3)
path = "/gemini/data-2/HBC/HBC_demo/"
labels_path = '/gemini/data-2/HBC/HBC_demo/metadata.tsv'
labels = pd.read_table(labels_path, sep='\t')
labels = labels["ground_truth"].copy()

ground = labels
ground = ground.replace('DCIS/LCIS_1', '0')
ground = ground.replace('DCIS/LCIS_2', '1')
ground = ground.replace('DCIS/LCIS_4', '2')
ground = ground.replace('DCIS/LCIS_5', '3')

ground = ground.replace('Healthy_1', '4')
ground = ground.replace('Healthy_2', '5')

ground = ground.replace('IDC_1', '6')
ground = ground.replace('IDC_2', '7')
ground = ground.replace('IDC_3', '8')
ground = ground.replace('IDC_4', '9')
ground = ground.replace('IDC_5', '10')
ground = ground.replace('IDC_6', '11')
ground = ground.replace('IDC_7', '12')
ground = ground.replace('IDC_8', '13')

ground = ground.replace('Tumor_edge_1', '14')
ground = ground.replace('Tumor_edge_2', '15')
ground = ground.replace('Tumor_edge_3', '16')
ground = ground.replace('Tumor_edge_4', '17')
ground = ground.replace('Tumor_edge_5', '18')
ground = ground.replace('Tumor_edge_6', '19')

cell_labels = labels.copy()
for j in range(len(cell_labels)):
    cell_labels[j] = cell_labels[j][0]
cell_labels = cell_labels.replace('D', '1')
cell_labels = cell_labels.replace('H', '0')
cell_labels = cell_labels.replace('I', '1')
cell_labels = cell_labels.replace('T', '1')

adata = sc.read_visium(path, count_file='filtered_feature_bc_matrix.h5', load_images=True)
adata.var_names_make_unique()

adata.obs['Ground Truth'] = labels.values
adata.obs['ground'] = ground.values.astype(int)
adata.obs['annot_type'] = cell_labels.values.astype(int)
adata.var_names_make_unique()

#adata.X = np.array(sp.csr_matrix(adata.X, dtype=np.float32).todense())
print(adata)
sc.pp.filter_genes(adata, min_cells=50)
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.X = adata.X.toarray()
adata = adata[:, adata.var['highly_variable']]
used_device = torch.device('cuda:0')
delaunay_graph = coords2adjacentmat(adata.obsm['spatial'])
adata.uns['adj'] = delaunay_graph
sparse_adj = sp.coo_matrix(delaunay_graph)
g = dgl.from_scipy(sparse_adj)
adata.uns['Spatial_Net'] = g
from dataclasses import field
class Args:
    gpu: int = 0
    epochs: int = 400
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = field(init=False)
    hidden_dim: int = 512
    output_dim: int = 64
    n_layers: int = 2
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

kmeans = KMeans(n_clusters=20, random_state=0)
adata.obs['kmeans_labels'] = kmeans.fit_predict(adata.obsm['stgat'])
label_encoder = LabelEncoder()
true_labels = label_encoder.fit_transform(adata.obs['Ground Truth'])
ari = adjusted_rand_score(true_labels, adata.obs['kmeans_labels'])
nmi = normalized_mutual_info_score(true_labels, adata.obs['kmeans_labels'])
print(f'Sample ARI Score: {ari}')
print(f'Sample NMI Score: {nmi}')
adata.obs['kmeans_labels'] = adata.obs['kmeans_labels'].astype('category')
fig, ax = plt.subplots(figsize=(10, 8))

sc.pl.spatial(
    adata,
    color='kmeans_labels',
    title=f"",
    legend_loc='right margin',  # 将图例放在右侧
    size=10,
    spot_size=20,# 调整点的大小
    ax=ax,
    show=False,
    frameon=False
)
ax.title.set_size(30)
ax.legend(
    title='',
    bbox_to_anchor=(1, 0.5),  # 向右偏移
    loc='center left',
    frameon=False,
    fontsize=10
)
plt.tight_layout()
plt.show()
