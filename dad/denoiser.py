import torch
from torch import nn
from torch_scatter import scatter_sum
from .linkernet import AtomEncoder, BondEncoder, NodeEdgeNet, PosUpdate
from .concrete_score import concrete
from .diffusion import T, schedule, diffusion_loss


class LinkerPosUpdate(PosUpdate):
    def forward(self, h_node, h_edge, edge_index, relative_vec, distance, edge_time):
        i, j = edge_index
        features = self.left_lin_edge(h_node[i]) * self.right_lin_edge(h_node[j])
        weight = self.edge_lin(h_edge, features, edge_time)
        delta = weight * relative_vec / (1 + distance[:, None])
        return scatter_sum(delta, i, dim=0, dim_size=h_node.size(0))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("keep", schedule())
        self.atom = AtomEncoder(256, [14, 2], 1)
        self.bond = BondEncoder(64, [5, 4], 1)
        self.net = NodeEdgeNet(
            256, 64, 3, 15.0, True, num_gaussians=20, expansion_mode="exp"
        )
        self.net.pos_blocks = nn.ModuleList(
            LinkerPosUpdate(256, 64, 64, True) for _ in range(self.net.num_blocks)
        )
        self.a = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 14))
        self.b = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 5))

    def forward(self, g, x, a, b, t, *, raw_xyz=False):
        m = g.fragment_mask == 0
        e = g.linker_bond_mask
        nt = t[g.batch, None] / T
        et = nt[g.edge_index[0]]
        y, h, z = self.net(
            x,
            self.atom(a, g.atom_feat, nt),
            self.bond(b, g.edge_feat.float(), et),
            g.edge_index,
            m,
            nt,
            et,
        )
        pairs = z[e].reshape(-1, 2, 64).mean(1)
        return (
            y[m] if raw_xyz else (y - x)[m],
            concrete(self.a(h[m]), a[m]),
            concrete(self.b(pairs), b[e][::2]),
        )

    def scores(self, g, x, a, b, t):
        eps, ca, cb = self(g, x, a, b, t)
        return (
            -eps / (1 - self.keep[t[g.batch[g.fragment_mask == 0]]]).sqrt()[:, None],
            ca,
            cb,
        )

    def loss(self, g, details=False):
        return diffusion_loss(self, g, details)
