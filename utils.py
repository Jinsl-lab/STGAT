import copy
import random

import math
import networkx as nx
from annoy import AnnoyIndex
from matplotlib import pyplot as plt
from scipy.sparse import csr_matrix, issparse, csgraph
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import numpy as np
import anndata as ad
import dgl
import torch
import pandas as pd
from typing import Optional, Union
from anndata import AnnData
from torch import nn
import scanpy as sc

from torch.utils.data import Dataset



class GraphDataset(Dataset):
    def __init__(self, graphs, features, labels):
        self.graphs = graphs  # List[dgl.DGLGraph]
        self.features = features  # Tensor (num_nodes, feat_dim)
        self.labels = labels  # Tensor (num_nodes,)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.features, self.labels[idx]

def acquire_pairs(X, Y, k, metric):


    f = X.shape[1]
    t1 = AnnoyIndex(f, metric)
    t2 = AnnoyIndex(f, metric)
    for i in range(len(X)):
        t1.add_item(i, X[i])
    for i in range(len(Y)):
        t2.add_item(i, Y[i])
    t1.build(10)
    t2.build(10)

    mnn_mat = np.bool8(np.zeros((len(X), len(Y))))
    sorted_mat = np.array([t2.get_nns_by_vector(item, k) for item in X])
    for i in range(len(sorted_mat)):
        mnn_mat[i,sorted_mat[i]] = True
    _ = np.bool8(np.zeros((len(X), len(Y))))
    sorted_mat = np.array([t1.get_nns_by_vector(item, k) for item in Y])
    for i in range(len(sorted_mat)):
        _[sorted_mat[i],i] = True
    mnn_mat = np.logical_and(_, mnn_mat)
    pairs = [(x, y) for x, y in zip(*np.where(mnn_mat>0))]
    return pairs
def find_optimal_resolution(adata, n_clusters, use_rep,method='leiden',
                            initial_res=0.1, max_run=50, tol=0.001,
                            random_state=2025):

    low = 0.0
    high = 3.0
    res = initial_res
    best_res = res
    closest_diff = float('inf')
    history = []

    print(f"Target clusters: {n_clusters}")
    sc.pp.neighbors(adata, use_rep=use_rep)
    for run in range(max_run):
        # 执行聚类

        sc.tl.leiden(adata, resolution=res, random_state=random_state, key_added='leiden_temp')
        current_clusters = adata.obs['leiden_temp'].nunique()
        history.append((res, current_clusters))

        print(f"Iter {run + 1}: res={res:.4f}, clusters={current_clusters}")


        current_diff = abs(current_clusters - n_clusters)
        if current_diff < closest_diff:
            closest_diff = current_diff
            best_res = res

        if current_clusters == n_clusters:
            print(f"\nFound optimal resolution: {res:.4f}")
            adata.obs['leiden'] = adata.obs['leiden_temp']
            return res
        elif current_clusters < n_clusters:
            low = res
        else:
            high = res

        prev_res = res
        res = (low + high) / 2


        if abs(res - prev_res) < tol:
            print(
                f"\nConverged at precision {tol}. Closest result: res={best_res:.4f} (clusters={adata.obs['leiden_temp'].nunique()})")
            break
    print(f"\nWarning: Exact cluster number not found after {max_run} iterations.")
    print(f"Best approximation: res={best_res:.4f} gives {adata.obs['leiden_temp'].nunique()} clusters")

    adata.obs['leiden'] = adata.obs['leiden_temp']
    return best_res




def prune_spatial_net_dgl(graph: dgl.DGLGraph, labels) -> dgl.DGLGraph:
    print('------Pruning the graph...')
    print(f'{graph.num_edges()} edges before pruning.')
    src, dst = graph.edges()
    labels = torch.tensor(labels)

    mask = labels[src] == labels[dst]
    pruned_graph = dgl.remove_edges(graph, torch.where(~mask)[0])

    print(f'{pruned_graph.num_edges()} edges after pruning.')
    return pruned_graph


def morans_i_mtx(
        g_data: np.ndarray,
        g_indices: np.ndarray,#是一个数组，表示非零元素对应的列索引。中文可以称之为“列索引”
        g_indptr: np.ndarray,#是一个数组，表示CSR格式下，每一行的起始位置索引。中文可以称之为“行指针”或“行起始索引”。
        X: np.ndarray,
) -> np.ndarray:
    M, N = X.shape
    assert N == len(g_indptr) - 1
    W = g_data.sum()
    out = np.zeros(M, dtype=np.float_)
    #print(M)
    for k in range(M):
        x = X[k, :]


        print(k)
        out[k] = morans_i_vec_W(g_data, g_indices, g_indptr, x, W)
        print(out[k])
    return out

def morans_i_vec_W(
        g_data: np.ndarray,
        g_indices: np.ndarray,
        g_indptr: np.ndarray,
        x: np.ndarray,
        W: np.float_,
) -> float:
    z = x - x.mean()
    z2ss = (z * z).sum()
    N = len(x)
    inum = 0.0

    for i in range(N):
        s = slice(g_indptr[i], g_indptr[i + 1])

        i_indices = g_indices[s]
        i_data = g_data[s]
        if np.any(np.isnan(i_data)) or np.any(np.isnan(z[i_indices])):
            print("Warning: NaN values detected in i_data or z[i_indices].")
        i_data = np.nan_to_num(i_data, nan=0, posinf=0, neginf=0)
        z[i_indices] = np.nan_to_num(z[i_indices], nan=0, posinf=0, neginf=0)
        inum += (i_data * z[i_indices]).sum() * z[i]

    return len(x) / W * inum / z2ss

def cal_moran(ad, adj):
    moran_vals = morans_i_mtx(
        adj.data,
        adj.indices,
        adj.indptr,
        ad.obsm['spgat'].T
    )

    ad.uns['moran_vals'] = np.nan_to_num(moran_vals)

def checkInput(adata, batch_key, log):
    if not isinstance(adata, AnnData):
        log.info("adata is not an object of AnnData,please convert Input data to Anndata")
        raise IOError

    if batch_key is not None and batch_key not in adata.obs.columns:
        log.info(
            'Please check whether there is a {} column in adata.obs to identify batch information!'.format(batch_key))
        raise IOError
    elif batch_key is None:
        log.info("scDML cretate \"BATCH\" column to set all cell to one batch!!!")
        batch_key = "BATCH"
        adata.obs[batch_key] = "1"

    if (adata.obs[batch_key].dtype.name != "categroy"):
        adata.obs[batch_key] = adata.obs[batch_key].astype("category")
    return batch_key


def preprocess(adata, cluster_method="louvain", resolution=3.0, batch_key="batch_name", n_high_var=1000,
                   hvg_list=None, normalize_samples=True, target_sum=1e4, log_normalize=True,
                   normalize_features=True, pca_dim=100, scale_value=10.0, num_cluster=50, mode="unsupervised"):
        """
        Preprocessing raw dataset
        Argument:
        ------------------------------------------------------------------
        - adata: `anndata.AnnData`, the annotated data matrix of shape (n_obs, n_vars). Rows correspond to cells and columns to genes.

        - cluster_method: "str", the clustering algorithm to initizite celltype label["louvain","leiden","kmeans","minibatch-kmeans"]

        - resolution:'np.float', default:3.0, the resolution of louvain algorthm for scDML to initialize clustering

        - batch_key: `str`, string specifying the name of the column in the observation dataframe which identifies the batch of each cell. If this is left as None, then all cells are assumed to be from one batch.

        - n_high_var: `int`, integer specifying the number of genes to be idntified as highly variable. E.g. if n_high_var = 1000, then the 1000 genes with the highest variance are designated as highly variable.

        - hvg_list: 'list',  a list of highly variable genes for seqRNA data

        - normalize_samples: `bool`, If True, normalize expression of each gene in each cell by the sum of expression counts in that cell.

        - target_sum: 'int',default 1e4,Total counts after cell normalization,you can choose 1e6 to do CPM normalization

        - log_normalize: `bool`, If True, log transform expression. I.e., compute log(expression + 1) for each gene, cell expression count.

        - normalize_features: `bool`, If True, z-score normalize each gene's expression.

        - pca_dim: 'int', number of principal components

        - scale_value: parameter used in sc.pp.scale() which uses to truncate the outlier

        - num_cluster: "np.int", K parameter of kmeans

        Return:
        - normalized adata suitable for integration of scDML in following stage.
        """
        if (mode == "unsupervised"):
            batch_key = checkInput(adata, batch_key, log = None)
            batch_key = batch_key
            reso = resolution
            cluster_method = cluster_method
            nbatch = len(adata.obs[batch_key].value_counts())



            normalized_adata = adata
            sc.pp.neighbors(adata, use_rep='spgat', random_state=2025)
            sc.tl.leiden(adata, random_state=2025, key_added='labels', resolution=0.5)
            emb = adata
            batch_index = normalized_adata.obs[batch_key].values
            normalized_adata.obs["init_cluster"] = emb.obs['labels'].values.copy()
            num_init_cluster = len(emb.obs["init_cluster"].value_counts())

            return normalized_adata


def convertInput(adata, batch_key="batch_name", celltype_key=None, mode="unsupervised"):
    """
        convert normalized adata to training data
        Argument:
        ------------------------------------------------------------------
        - adata: `anndata.AnnData`, normalized adata
        - batch_key: `str`, string specifying the batch name in adata.obs
        - mode : "str", "unsupervised" or "supervised"
    """
    if (mode == "unsupervised"):
        checkInput(adata, batch_key=batch_key, log=None)  # check batch
        if ("X_pca" not in adata.obsm.keys()):  # check pca
            sc.tl.pca(adata)
        if ("init_cluster" not in adata.obs.columns):  # check init clustering
            sc.pp.neighbors(adata, random_state=0)
            sc.tl.louvain(adata, key_added="init_cluster", resolution=3.0)  #

        if (issparse(adata.X)):
            train_X = adata.X.toarray()
        else:
            train_X = adata.X.copy()
        nbatch = len(adata.obs[batch_key].value_counts())
        train_label = adata.obs["init_cluster"].values.copy()
        emb_matrix = adata.obsm["X_pca"].copy()
        batch_index = adata.obs[batch_key].values
        merge_df = pd.DataFrame(adata.obs["init_cluster"])

        if (celltype_key is not None):
            celltype = adata.obs[celltype_key].values  #
        else:
            celltype = None


def cal_sim_matrix(knn_in_batch, mnn_out_batch, cluster_label, verbose, log):
    """
    calculate similarity matrix of cluster with KNN and MNN

    Argument:
    ------------------------------------------------------------------
    - knn_in_batch: 'ndarray(N1*2)', knn pair found in PCA embedding space
    - mnn_out_batch: 'ndarray(N2*2)', mnn pair found in PCA embedding space
    - verbose,`bool`, print additional information
    ------------------------------------------------------------------
    """
    cluster_set = range(len(np.unique(cluster_label)))
    mnn_inbatch_df = pd.DataFrame({"pair1_clust": cluster_label[knn_in_batch[:, 0]].astype(int),
                                   "pair2_clust": cluster_label[knn_in_batch[:, 1]].astype(int),
                                   "pair1": knn_in_batch[:, 0],
                                   "pair2": knn_in_batch[:, 1]})
    knn_summary = pd.crosstab(mnn_inbatch_df.pair1_clust, mnn_inbatch_df.pair2_clust)

    knn_table = pd.DataFrame(0, index=cluster_set, columns=cluster_set)
    for ind in list(knn_summary.index):
        for col in list(knn_summary.columns):
            knn_table.loc[ind, col] = knn_summary.loc[ind, col]
    if (verbose):
        log.info("delete inner edge which link same cluster")
    np.fill_diagonal(knn_table.values, 0)
    if (verbose):
        log.info("{} knn pair in batch link different cluster".format(np.sum(knn_table.values)))

    if (len(mnn_out_batch) == 0):  # no mnn pair
        mnn_summary = pd.DataFrame(0, index=cluster_set, columns=cluster_set)
    else:  # have mnn pair
        mnn_bwbatch_df = pd.DataFrame({"pair1_clust": cluster_label[mnn_out_batch[:, 0]].astype(int),
                                       "pair2_clust": cluster_label[mnn_out_batch[:, 1]].astype(int),
                                       "pair1": mnn_out_batch[:, 0],
                                       "pair2": mnn_out_batch[:, 1]})
        mnn_summary = pd.crosstab(mnn_bwbatch_df.pair1_clust, mnn_bwbatch_df.pair2_clust)
    mnn_table = pd.DataFrame(0, index=cluster_set, columns=cluster_set)
    for ind in list(mnn_summary.index):
        for col in list(mnn_summary.columns):
            mnn_table.loc[ind, col] = mnn_summary.loc[ind, col]
    if (verbose):
        log.info("delete inner edge which link same cluster")
    np.fill_diagonal(mnn_table.values, 0)
    if (verbose):
        log.info("{} mnn pair in batch link different cluster".format(np.sum(mnn_table.values)))
        log.info("===================================================================================")
        log.info("NN pair ratio(number of MNN pairs/number of KNN pairs)={}".format(
            np.sum(mnn_table.values) / np.sum(knn_table.values)))
        log.info("===================================================================================")
        ## calucate link conectivity between cluster
    sum_matrix = knn_table.values + mnn_table.values
    link_nn = knn_table + mnn_table
    mnn_cor = np.zeros_like(sum_matrix, dtype=float)
    clu_size = np.array(cluster_label.value_counts())
    for i in range(len(mnn_cor)):
        for j in range(len(mnn_cor)):
            mnn_cor[i, j] = sum_matrix[i, j].astype(float) / min(clu_size[i], clu_size[j])

    cor = pd.DataFrame(data=mnn_cor)
    cor_mat = cor.values
    np.fill_diagonal(cor_mat, -1)
    return cor, link_nn


def eigenDecomposition(A, plot=True, topK=5, save_dir=None):
    """
    :param A: Affinity matrix
    :param plot: plots the sorted eigen values for visual inspection
    :return A tuple containing:
    - the optimal number of clusters by eigengap heuristic
    - all eigen values
    - all eigen vectors

    This method performs the eigen decomposition on a given affinity matrix,
    following the steps recommended in the paper:
    1. Construct the normalized affinity matrix: L = D−1/2ADˆ −1/2.
    2. Find the eigenvalues and their associated eigen vectors
    3. Identify the maximum gap which corresponds to the number of clusters
    by eigengap heuristic

    References:
    https://papers.nips.cc/paper/2619-self-tuning-spectral-clustering.pdf
    http://www.kyb.mpg.de/fileadmin/user_upload/files/publications/attachments/Luxburg07_tutorial_4488%5b0%5d.pdf
    """
    L = csgraph.laplacian(A, normed=True)
    n_components = A.shape[0]
    from numpy import linalg as LA
    # LM parameter : Eigenvalues with largest magnitude (eigs, eigsh), that is, largest eigenvalues in
    # the euclidean norm of complex numbers.
    #     eigenvalues, eigenvectors = eigsh(L, k=n_components, which="LM", sigma=1.0, maxiter=5000)
    eigenvalues, eigenvectors = LA.eig(L)

    # Identify the optimal number of clusters as the index corresponding
    # to the larger gap between eigen values
    index_largest_gap = np.argsort(np.diff(eigenvalues))[::-1][:topK]
    nb_clusters = index_largest_gap + 1

    return nb_clusters, eigenvalues, eigenvectors

def merge_cluster( merge_df, train_X, cor_matrix,nn_matrix, num_init_cluster, merge_rule="rule2",ncluster_list=[3] ):
        """
        merge small cluster to larger cluster and reassign cluster label
        Argument:
        ------------------------------------------------------------------
        - ncluster_list: 'list', you can set a list of fixed_ncluster to observe the merging producre of scDML.

        - merger_rule : 'str', default:"rule2", scDML implemented two type of merge rule, in mose case, two rules will generate same result.
        ------------------------------------------------------------------
        Return:
        merge_df: "pd.DataFrame", label of merge cluster with differnt number of cluster.
        """
        nc_list = pd.DataFrame()
        dis_cluster = [str(i) for i in ncluster_list]
        df = merge_df.copy()
        df["value"] = np.ones(train_X.shape[0])

        if (merge_rule == "rule1"):
            for n_cluster in ncluster_list:
                map_set = merge_rule1(cor_matrix.copy(), num_init_cluster, n_cluster=n_cluster
                                      )
                map_dict = {}
                for index, item in enumerate(map_set):
                    for c in item:
                        map_dict[str(c)] = index
                merge_df["nc_" + str(n_cluster)] = merge_df["init_cluster"].map(map_dict)
                df[str(n_cluster)] = str(n_cluster) + "(" + merge_df["nc_" + str(n_cluster)].astype(str) + ")"


        if (merge_rule == "rule2"):
            for n_cluster in ncluster_list:
                map_set = merge_rule2(cor_matrix.copy(), nn_matrix.copy(),
                                      merge_df["init_cluster"].value_counts().values.copy(), n_cluster=n_cluster,
                                      verbose=False, log=None)
                map_dict = {}
                for index, item in enumerate(map_set):
                    for c in item:
                        map_dict[str(c)] = index
                merge_df["nc_" + str(n_cluster)] = merge_df["init_cluster"].map(map_dict)
                df[str(n_cluster)] = str(n_cluster) + "(" + merge_df["nc_" + str(n_cluster)].astype(str) + ")"

        return df


def find_threshold(n_clusters, cor_mat):
    cor = cor_mat.copy()
    iteration = 0
    threhold = [0., 20.]
    obtained_clusters = -1

    while obtained_clusters != n_clusters and iteration < 50:
        current_thre = sum(threhold) / 2
        # print("threshold={}".format(current_thre))
        G = nx.Graph()
        near_cluster = dict()
        cluster_set = set()
        for i in range(cor.shape[0]):
            near_cluster[i] = i
        for i in range(len(cor)):
            for j in range(i + 1, len(cor)):
                if (cor.values[i, j] >= current_thre):
                    if (cor.values[j, i] > cor.values[j, near_cluster[j]]):
                        near_cluster[j] = i

        for i in near_cluster.keys():
            cluster_set.add((i, near_cluster[i]))
            cluster_set.add((near_cluster[i], i))

        edge_set = cluster_set.copy()
        G.add_edges_from(edge_set)
        obtained_clusters = nx.number_connected_components(G)
        if obtained_clusters < n_clusters:
            threhold[0] = current_thre
        else:
            threhold[1] = current_thre
        iteration = iteration + 1
    print("=================when ncluster={},threhold={}=====".format(n_clusters, current_thre))
    return current_thre
def merge_rule1(cor, num_init_cluster, n_cluster=None, threshold=None, save_dir=None):
    """
    """
    print("merge_rule1.....")
    if (n_cluster is None and threshold is None):
        print("please provide a fixed threshold or a fixed n_cluster")
        raise IOError
    if (n_cluster is None):  # suppose if don't provide n_cluster, the threshold muse be provided
        cluster_set = set()
        near_cluster = dict()
        for i in range(num_init_cluster):
            near_cluster[i] = i
        for i in range(len(cor)):
            for j in range(i + 1, len(cor)):
                if (cor.values[i, j] >= threshold):  ##
                    if (cor.values[j, i] > cor.values[j, near_cluster[j]]):
                        near_cluster[j] = i
        for i in near_cluster.keys():
            cluster_set.add((i, near_cluster[i]))
            cluster_set.add((near_cluster[i], i))
        G = nx.Graph()
        edge_set = cluster_set.copy()
        G.add_edges_from(edge_set)
        map_set = list(nx.connected_components(G))
        return map_set
    else:
        threshold = find_threshold(n_cluster, cor)
        cluster_set = set()
        near_cluster = dict()
        for i in range(num_init_cluster):
            near_cluster[i] = i

        for i in range(len(cor)):
            for j in range(i + 1, len(cor)):
                if (cor.values[i, j] >= threshold):  ##
                    if (cor.values[j, i] > cor.values[j, near_cluster[j]]):
                        near_cluster[j] = i
        for i in near_cluster.keys():
            cluster_set.add((i, near_cluster[i]))
            cluster_set.add((near_cluster[i], i))
        G = nx.Graph()
        edge_set = cluster_set.copy()
        G.add_edges_from(edge_set)
        map_set = list(nx.connected_components(G))
        return map_set

def merge_rule2(sim_matrix, NN_pair, cluster_size, n_cluster=None, verbose=False, threshold=None, log=None):
    """
    sim_matrix:initization for merge
    NN-pair:calculate new cosine
    cluster_size---record cluster number size
    n_cluster--- merge number of cluster
    map_set=connected_cluster2(sim_matrix.copy(),NN_pair.copy(),cluster_size.copy(),n_cluster=3)
    """
    if (threshold is None):
        if (verbose):
            log.info("merge_rule2....")
        if (type(list(sim_matrix.columns)[0]) != str):
            temp_col_names = list(sim_matrix.columns)
            sim_matrix.columns = [str(i) for i in temp_col_names]
        sim_matrix.columns = "cluster_" + sim_matrix.columns
        sim_matrix.index = list(sim_matrix.columns)

        NN_pair.columns = sim_matrix.columns
        NN_pair.index = list(sim_matrix.columns)

        cluster_size = pd.DataFrame(cluster_size)
        cluster_size.columns = ["init_cluster_num"]
        cluster_size.index = list(sim_matrix.columns)  ##convert to dataframe

        NN_pair_mat = NN_pair.values
        num_clu = len(cluster_size)
        cnt = 0
        max_clu = num_clu
        map_dict = {}
        for i in list(sim_matrix.index):
            map_dict[i] = None
        df = sim_matrix.copy()
        while (df.shape[1] > n_cluster):
            max_sim = -math.inf
            for i in list(df.index):
                for j in list(df.columns):
                    cnt = cnt + 1
                    val = df.loc[i, j]
                    if val > max_sim:
                        max_sim = val
                        closest_part = (i, j)

            # delete two merged cluster
            del_cluster = list(closest_part)
            df = df.drop(labels=del_cluster)
            df = df.drop(labels=del_cluster, axis=1)
            ind = list(df.index)
            ## add new cluster(cluster_size)
            new_cluster_name = "cluster_" + str(max_clu)
            # print(str(closest_part)+" merged to {}".format(new_cluster_name))
            map_dict[new_cluster_name] = list(closest_part)
            cluster_size.loc[new_cluster_name] = cluster_size.loc[closest_part[0], "init_cluster_num"] + \
                                                 cluster_size.loc[closest_part[1], "init_cluster_num"]
            # print(cluster_size)
            NN_pair.loc[new_cluster_name] = NN_pair.loc[closest_part[0]].values + NN_pair.loc[closest_part[1]].values
            row_val = np.append(NN_pair.loc[new_cluster_name].values, 0)
            NN_pair[new_cluster_name] = row_val
            if (df.empty):  # when ncluster=1,df is empy
                max_clu = max_clu + 1
                df = pd.DataFrame(np.array([[1]]), index=[new_cluster_name], columns=[new_cluster_name])
            else:
                df.loc[new_cluster_name] = -1
                for col in df.columns:
                    min_size = min(cluster_size.loc[new_cluster_name, "init_cluster_num"],
                                   cluster_size.loc[col, "init_cluster_num"])
                    df.loc[new_cluster_name, col] = NN_pair.loc[new_cluster_name, col] / min_size

                row_val = np.append(df.loc[new_cluster_name].values, 0)
                df[new_cluster_name] = row_val
                max_clu = max_clu + 1

        # define recurve function to find cluster connection
        def leaf_traversal(node, s):
            if map_dict[node] is None:
                # s.add(node)
                s.add(int(node.split("_")[1]))
            else:
                if map_dict[node][0] is not None:
                    leaf_traversal(map_dict[node][0], s)
                if map_dict[node][1] is not None:
                    leaf_traversal(map_dict[node][1], s)

        final_merged = list(df.columns)
        final_conected = [set() for _ in range(len(final_merged))]
        for i in range(len(final_merged)):
            leaf_traversal(final_merged[i], final_conected[i])
        map_set = final_conected.copy()
        return map_set
    else:
        print("thresold is set to {}".format(threshold))
        if (type(list(sim_matrix.columns)[0]) != str):
            temp_col_names = list(sim_matrix.columns)
            sim_matrix.columns = [str(i) for i in temp_col_names]
        sim_matrix.columns = "cluster_" + sim_matrix.columns
        sim_matrix.index = list(sim_matrix.columns)

        NN_pair.columns = sim_matrix.columns
        NN_pair.index = list(sim_matrix.columns)

        cluster_size = pd.DataFrame(cluster_size)
        cluster_size.columns = ["init_cluster_num"]
        cluster_size.index = list(sim_matrix.columns)  ##convert to dataframe

        NN_pair_mat = NN_pair.values
        num_clu = len(cluster_size)
        cnt = 0
        max_clu = num_clu
        map_dict = {}
        for i in list(sim_matrix.index):
            map_dict[i] = None
        df = sim_matrix.copy()
        while (max(df.max()) >= threshold):
            max_sim = -math.inf
            for i in list(df.index):
                for j in list(df.columns):
                    cnt = cnt + 1
                    val = df.loc[i, j]
                    if val > max_sim:
                        max_sim = val
                        closest_part = (i, j)

            # delete two merged cluster
            del_cluster = list(closest_part)
            df = df.drop(labels=del_cluster)
            df = df.drop(labels=del_cluster, axis=1)
            ind = list(df.index)
            ## add new cluster(cluster_size)
            new_cluster_name = "cluster_" + str(max_clu)
            # print(str(closest_part)+" merged to {}".format(new_cluster_name))
            map_dict[new_cluster_name] = list(closest_part)
            cluster_size.loc[new_cluster_name] = cluster_size.loc[closest_part[0], "init_cluster_num"] + \
                                                 cluster_size.loc[closest_part[1], "init_cluster_num"]
            # print(cluster_size)
            NN_pair.loc[new_cluster_name] = NN_pair.loc[closest_part[0]].values + NN_pair.loc[closest_part[1]].values
            row_val = np.append(NN_pair.loc[new_cluster_name].values, 0)
            NN_pair[new_cluster_name] = row_val
            if (df.empty):  # when ncluster=1,df is empy
                # print("df is empty...")
                max_clu = max_clu + 1
                df = pd.DataFrame(np.array([[1]]), index=[new_cluster_name], columns=[new_cluster_name])
            else:
                df.loc[new_cluster_name] = -1
                for col in df.columns:
                    min_size = min(cluster_size.loc[new_cluster_name, "init_cluster_num"],
                                   cluster_size.loc[col, "init_cluster_num"])
                    df.loc[new_cluster_name, col] = NN_pair.loc[new_cluster_name, col] / min_size

                row_val = np.append(df.loc[new_cluster_name].values, 0)
                df[new_cluster_name] = row_val
                max_clu = max_clu + 1

        # define recurve function to find cluster connection
        def leaf_traversal(node, s):
            if map_dict[node] is None:
                # s.add(node)
                s.add(int(node.split("_")[1]))
            else:
                if map_dict[node][0] is not None:
                    leaf_traversal(map_dict[node][0], s)
                if map_dict[node][1] is not None:
                    leaf_traversal(map_dict[node][1], s)

        final_merged = list(df.columns)
        final_conected = [set() for _ in range(len(final_merged))]
        for i in range(len(final_merged)):
            leaf_traversal(final_merged[i], final_conected[i])

        map_set = final_conected.copy()
        return map_set


class GradientReverseLayer(torch.autograd.Function):
    """Layer that reverses and scales gradients before
    passing them up to earlier ops in the computation graph
    during backpropogation.
    """

    @staticmethod
    def forward(ctx, x, weight):
        """
        Perform a no-op forward pass that stores a weight for later
        gradient scaling during backprop.
        Parameters
        ----------
        x : torch.FloatTensor
            [Batch, Features]
        weight : float
            weight for scaling gradients during backpropogation.
            stored in the "context" ctx variable.
        Notes
        -----
        We subclass `Function` and use only @staticmethod as specified
        in the newstyle pytorch autograd functions.
        https://pytorch.org/docs/stable/autograd.html#torch.autograd.Function
        We define a "context" ctx of the class that will hold any values
        passed during forward for use in the backward pass.
        `x.view_as(x)` and `*1` are necessary so that `GradReverse`
        is actually called
        `torch.autograd` tries to optimize backprop and
        excludes no-ops, so we have to trick it :)
        """
        # store the weight we'll use in backward in the context
        ctx.weight = weight
        return x.view_as(x) * 1.0

    @staticmethod
    def backward(ctx, grad_output):
        """Return gradients
        Returns
        -------
        rev_grad : torch.FloatTensor
            reversed gradients scaled by `weight` passed in `.forward()`
        None : None
            a dummy "gradient" required since we passed a weight float
            in `.forward()`.
        """
        # here scale the gradient and multiply by -1
        # to reverse the gradients
        return (grad_output * -1 * ctx.weight), None
def Cal_Spatial_Net_DGL(
        adata: AnnData,
        key,
        rad_cutoff: Optional[Union[None, int]] = None,
        k_cutoff: Optional[Union[None, int]] = None,
        model: Optional[str] = "Radius",
        return_dgl_graph: Optional[bool] = False,
    verbose: Optional[bool] = True,
):
    assert model in ["Radius", "KNN"], "Model must be either 'Radius' or 'KNN'."
    if verbose:
        print("Calculating spatial neighbor graph using DGL...")

    coords = torch.tensor(adata.obsm[key], dtype=torch.float32)

    if model == "KNN":
        if k_cutoff is None:
            raise ValueError("k_cutoff must be provided for the KNN model.")
        dgl_graph = dgl.knn_graph(coords, k=k_cutoff)
    elif model == "Radius":
        if rad_cutoff is None:
            raise ValueError("rad_cutoff must be provided for the Radius model.")
        dgl_graph = dgl.radius_graph(coords, r=rad_cutoff, compute_mode='use_mm_for_euclid_dist')
    #elif model == ''
    dgl_graph = dgl.add_self_loop(dgl_graph)
    src, dst = dgl_graph.edges()
    graph_df = pd.DataFrame({"Cell1": src.numpy(), "Cell2": dst.numpy()})
    id_cell_trans = dict(zip(range(adata.n_obs), adata.obs_names))
    graph_df["Cell1"] = graph_df["Cell1"].map(id_cell_trans)
    graph_df["Cell2"] = graph_df["Cell2"].map(id_cell_trans)
    adata.uns["Spatial_Net"] = dgl_graph
    adj_sparse = dgl_graph.adjacency_matrix()

    adata.uns['adj'] = adj_sparse

    if verbose:
        print(f"The graph contains {graph_df.shape[0]} edges, {adata.n_obs} cells.")
        print(f"{graph_df.shape[0] / adata.n_obs:.4f} neighbors per cell on average.")

    return adata


def set_global_seed(seed=2025):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def coords2adjacentmat(coords,output_mode = 'adjacent',strategy_t = 'convex'):
    if strategy_t == 'convex':
        from libpysal.cg import voronoi_frames
        from libpysal import weights
        cells, _ = voronoi_frames(coords, clip="convex hull")
        delaunay_graph = weights.Rook.from_dataframe(cells).to_networkx()
    elif strategy_t == 'delaunay':
        from scipy.spatial import Delaunay
        from collections import defaultdict
        tri = Delaunay(coords)
        delaunay_graph = nx.Graph()
        coords_dict = defaultdict(list)
        for i, coord in enumerate(coords):
            coords_dict[tuple(coord)].append(i)
        for simplex in tri.simplices:
            for i in range(3):
                for node1 in coords_dict[tuple(coords[simplex[i]])]:
                    for node2 in coords_dict[tuple(coords[simplex[(i+1)%3]])]:
                        if not delaunay_graph.has_edge(node1, node2):
                            delaunay_graph.add_edge(node1, node2)
    if output_mode == 'adjacent':
        return nx.to_scipy_sparse_array(delaunay_graph).todense()
    elif output_mode == 'raw':
        return delaunay_graph
    elif output_mode == 'adjacent_sparse':
        return nx.to_scipy_sparse_array(delaunay_graph)

def one_hot_encode(labels, unique_labels=None):
    if unique_labels is None:
        unique_labels = np.unique(labels)
    num_classes = len(unique_labels)
    label_map = {label: i for i, label in enumerate(unique_labels)}
    encoded = np.eye(num_classes)[np.array([label_map[label] for label in labels])]
    return encoded

def plot_connection_distribution(adata):
    dgl_graph = adata.uns["Spatial_Net"]

    degrees = dgl_graph.in_degrees().numpy()
    degree_counts = pd.Series(degrees).value_counts().sort_index()
    plt.figure(figsize=(12, 6))
    bars = plt.bar(degree_counts.index,
                   degree_counts.values,
                   color='#4CAF50',
                   edgecolor='darkgreen',
                   linewidth=0.5)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height}',
                 ha='center', va='bottom',
                 fontsize=8)
    plt.xlabel('Number of Connections', fontsize=12, labelpad=10)
    plt.ylabel('Number of Cells', fontsize=12, labelpad=10)
    plt.title('Spatial Network Connection Distribution', fontsize=14, pad=20)


    plt.xticks(np.arange(min(degree_counts.index),
                         max(degree_counts.index) + 1))
    plt.grid(axis='y', linestyle='--', alpha=0.7)


    plt.tight_layout()
    plt.show()

    adata.obs['connection_count'] = degrees
    print("Connection counts saved to adata.obs['connection_count']")

