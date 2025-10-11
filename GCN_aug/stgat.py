from dgl.nn.pytorch import GraphConv,GATv2Conv
from torch import nn
import torch.nn.functional as F

class GAT(nn.Module):
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,):
        super(GAT, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.encoder1 = GATv2Conv(input_dim, 1024, num_heads=1, share_weights=True)
        self.encoder2 = GATv2Conv(1024, hidden_dim, num_heads=1, share_weights=True)
        self.encoder3 = GATv2Conv(hidden_dim, output_dim, num_heads=1, share_weights=True)

        self.decoder1 = GATv2Conv(output_dim, hidden_dim, num_heads=1, share_weights=True)
        self.decoder2 = GATv2Conv(hidden_dim, 1024, num_heads=1, share_weights=True)
        self.decoder3 = GATv2Conv(1024, input_dim, num_heads=1, share_weights=True)
    def forward(self, adj, feat):
        x = feat.float()
        x = self.encoder1(adj, x)
        x = x.squeeze(1)
        x = F.leaky_relu(x)
        x = self.encoder2(adj, x)
        x = x.squeeze(1)
        x = F.leaky_relu(x)
        x = self.encoder3(adj, x)
        x1 = x.squeeze(1)

        x = self.decoder1(adj, x1)
        x = x.squeeze(1)
        x = F.leaky_relu(x)
        x = self.decoder2(adj, x)
        x = x.squeeze(1)
        x = F.leaky_relu(x)
        x = self.decoder3(adj, x)
        x_rec = x.squeeze(1)
        return x1, x_rec

class GAT2(nn.Module):
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int):
        super(GAT2, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.encoder2 = GATv2Conv(1024, hidden_dim, num_heads=1, share_weights=True)
        self.encoder3 = GATv2Conv(hidden_dim, output_dim, num_heads=1, share_weights=True)

        self.decoder1 = GATv2Conv(output_dim, hidden_dim, num_heads=1, share_weights=True)
        self.decoder2 = GATv2Conv(hidden_dim, 1024, num_heads=1, share_weights=True)
        self.encoder1 = GraphConv(input_dim, 1024)
        self.decoder3 = GraphConv(1024, input_dim)
    def forward(self, adj, feat):
        x = feat.float()
        x = self.encoder1(adj, x)
        x = F.leaky_relu(x)
        x = self.encoder2(adj, x)
        x = F.leaky_relu(x)
        x = x.squeeze(1)
        x = self.encoder3(adj, x)
        x1 = x.squeeze(1)

        x = self.decoder1(adj, x1)
        x = F.leaky_relu(x)
        x = x.squeeze(1)
        x = self.decoder2(adj, x)
        x = F.leaky_relu(x)
        x = x.squeeze(1)
        x = self.decoder3(adj, x)
        x_rec = x
        return x1, x_rec

