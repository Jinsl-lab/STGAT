import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score
from torch.optim import Adam
from tqdm import tqdm
from CAST.models.aug import random_aug
from Model.GCN_aug.stgat import GAT, GAT2


def standardize(x, eps = 1e-12):
    return (x - x.mean(0)) / x.std(0).clamp(eps)

class STGAT(nn.Module):
    def __init__(self, adata, args, device, data_type):
        super(STGAT, self).__init__()
        self.args = args
        self.device = device
        self.input_dim = adata.X.shape[1]
        self.adata = adata
        self.data_type = data_type
        if data_type in ['Stereo-seq', 'Slide-seqV2', 'Merfish', 'Starmap']:
            self.gen = GAT(self.input_dim, args.hidden_dim, args.output_dim).to(device)
        elif data_type in ['10X Visium']:
            self.gen = GAT2(self.input_dim, args.hidden_dim, args.output_dim).to(device)
        self.optimizer_gen = Adam(
            self.gen.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

        self.feat = torch.tensor(adata.X, dtype=torch.float32).to(device)
        self.adj = adata.uns["Spatial_Net"].to(device)

    def train(self):
        if self.adata.X.shape[0] > 10000:
            theta = 7.5
            pre_epoch = 175
        else:
            theta = 3
            pre_epoch = 75
        num_cluster = len(self.adata.obs['Ground Truth'].unique())
        prev_db = None
        best_embedding = None
        for epoch in tqdm(range(self.args.epochs)):
            self.gen.train()
            self.optimizer_gen.zero_grad()
            x, x_rec = self.gen(self.adj, self.feat)
            with torch.no_grad():
                graph1, feat1 = random_aug(self.adj, self.feat,
                                           self.args.dfr, self.args.der)
                graph2, feat2 = random_aug(self.adj, self.feat,
                                           self.args.dfr, self.args.der)
                graph1 = graph1.add_self_loop().to(self.device)
                graph2 = graph2.add_self_loop().to(self.device)
                feat1 = feat1.to(self.device)
                feat2 = feat2.to(self.device)
            z1, _ = self.gen(graph1, feat1)
            z2, _ = self.gen(graph2, feat2)
            z1 = standardize(z1)
            z2 = standardize(z2)
            N = self.adata.uns["Spatial_Net"].number_of_nodes()
            c = torch.mm(z1.T, z2) / N
            c1 = torch.mm(z1.T, z1) / N
            c2 = torch.mm(z2.T, z2) / N
            loss_inv = -torch.diagonal(c).sum()
            iden = torch.eye(c.size(0), device=self.device)
            loss_dec = (iden - c1).pow(2).sum() + (iden - c2).pow(2).sum()
            rec_loss = F.mse_loss(self.feat, x_rec)
            total_loss = self.args.beta1 * (loss_inv + self.args.alpha * loss_dec) + self.args.beta2 * rec_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gen.parameters(), 5)

            if ((epoch + 1) % 1 == 0) & (epoch > pre_epoch) & (self.data_type == '10X Visium'):
                with torch.no_grad():
                    x, _ = self.gen(self.adj, self.feat)
                kmeans = KMeans(n_clusters=num_cluster-1, random_state=0)
                kmeans.fit(x.detach().cpu().numpy())
                label_pred = kmeans.labels_
                self.adata.obs['kmeans_labels'] = label_pred
                self.adata.obs['kmeans_labels'] = self.adata.obs['kmeans_labels'].astype('category')
                db_current = davies_bouldin_score(x.detach().cpu().numpy(), label_pred)
                if prev_db is not None:
                    change_percent = abs(round(((prev_db - db_current) / prev_db), 3)) * 100.0
                    if change_percent >= theta:
                        best_embedding = x.detach().cpu().numpy()
                        break
                prev_db = db_current
            self.optimizer_gen.step()
        self.gen.eval()
        with torch.no_grad():
            if best_embedding is None:
                final_emb, _ = self.gen(self.adj, self.feat)
                best_embedding = final_emb.detach().cpu().numpy()
            self.adata.obsm['stgat'] = best_embedding
            return self.adata




