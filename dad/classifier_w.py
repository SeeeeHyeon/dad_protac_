"""Independent domain logits in XYZ, atom, bond order. ZINC is positive."""
import torch
from torch import nn
from torch_geometric.utils import to_dense_batch
from torch_scatter import scatter_mean
from .diffusion import schedule, T

NAMES = ("xyz", "atom", "bond")


class DomainHead(nn.Module):
    def __init__(self, width, h):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(width, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU()
        )
        self.output = nn.Sequential(nn.Linear(h + 1, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, x, ids, time):
        n = len(time)
        if x.ndim == 1:
            # Pooling identical one-hot embeddings by frequency is exact.
            k = self.features[0].in_features
            counts = self.features[0].weight.new_zeros(n * k)
            counts.scatter_add_(0, ids * k + x, torch.ones_like(x, dtype=counts.dtype))
            counts = counts.view(n, k)
            h = (counts / counts.sum(1, keepdim=True)) @ self.features(
                torch.eye(k, device=x.device, dtype=counts.dtype)
            )
        else:
            h = scatter_mean(self.features(x), ids, dim=0, dim_size=n)
        return self.output(torch.cat([h, time], 1)).flatten()


def categorical(clean, keep, k, rng):
    # Uniform replacement has the same marginal as Eq. (7).
    reset = torch.rand(clean.shape, device=clean.device, generator=rng) >= keep
    return torch.where(
        reset, torch.randint(k, clean.shape, device=clean.device, generator=rng), clean
    )


def xyz_features(x, node_ids, n):
    """Fragment-centered radius and mean distance to other atoms of this linker."""
    # PyG batches group nodes by molecule. Exclude padding and self distances.
    dense, valid = to_dense_batch(x, node_ids, batch_size=n)
    distances = torch.cdist(dense, dense, compute_mode="donot_use_mm_for_euclid_dist")
    count = (valid.sum(1, keepdim=True) - 1).clamp_min(1)
    mean = (distances * valid[:, None, :]).sum(-1) / count
    return torch.stack((x.norm(dim=-1), mean[valid]), dim=1)


class ClassifierW(nn.Module):
    def __init__(self, hidden=512):
        super().__init__()
        self.register_buffer("keep", schedule())
        self.xyz = DomainHead(2, hidden)
        self.atom = DomainHead(14, hidden)
        self.bond = DomainHead(5, hidden)

    def forward(self, x, a, b, node_ids, bond_ids, t):
        time = t[:, None].float() / T
        return torch.stack(
            [
                self.xyz(xyz_features(x, node_ids, len(t)), node_ids, time),
                self.atom(a, node_ids, time),
                self.bond(b, bond_ids, time),
            ],
            1,
        )

    def noisy_logits(self, g, t, rng):
        return self(*self.perturb_inputs(g, t, rng))

    def perturb_inputs(self, g, t, rng):
        k = self.keep[t]
        kn = k[g.batch]
        noise = torch.randn(g.pos.shape, device=t.device, generator=rng)
        x = kn[:, None].sqrt() * g.pos + (1 - kn[:, None]).sqrt() * noise
        a = categorical(g.atom, kn, 14, rng)
        b = categorical(g.bond, k[g.bond_batch], 5, rng)
        return x, a, b, g.batch, g.bond_batch, t

    @staticmethod
    def log_ratio(logits):
        return -logits
