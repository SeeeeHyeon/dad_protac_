import torch
from torch_scatter import scatter_mean
from .concrete_score import perturb

T = 500


def schedule():
    f = (
        torch.cos(
            (torch.arange(T + 1, dtype=torch.float64) / T + 0.01) / 1.01 * torch.pi / 2
        )
        ** 2
    )
    return (f / f[0]).float()


def diffusion_loss(model, g, details=False):
    t = torch.randint(1, T + 1, (g.num_graphs,), device=g.pos.device)
    m, e = g.fragment_mask == 0, g.linker_bond_mask
    nodes = g.batch[m]
    pairs = g.batch[g.edge_index[0, e][::2]]
    keep = model.keep[t, None]
    x, a, b = g.pos.clone(), g.atom_type.clone(), g.edge_type.clone()
    noise = torch.randn_like(x[m])
    x[m] = keep[nodes].sqrt() * x[m] + (1 - keep[nodes]).sqrt() * noise
    a[m], ca = perturb(a[m], keep[nodes], 14)
    bonds, cb = perturb(b[e][::2], keep[pairs], 5)
    b[e] = bonds.repeat_interleave(2)
    pred = model(g, x, a, b, t)
    per_graph = torch.stack(
        [
            scatter_mean((p - q).square().mean(-1), ids, dim=0)
            for p, q, ids in zip(pred, (noise, ca, cb), (nodes, nodes, pairs))
        ],
        dim=1,
    )
    if details:
        return per_graph, t, torch.stack([ca.max(), cb.max()])
    return per_graph.mean(0)
