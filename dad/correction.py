"""Log-ratio guidance on centered linker coordinates and undirected candidate bonds."""
import torch
from .classifier_w import xyz_features, T


def xyz_gradient(psi, x, ids, t):
    # Sampling may be wrapped in inference_mode. Only differentiate linker XYZ.
    with torch.inference_mode(False), torch.enable_grad():
        pos = x.detach().to(psi.keep.dtype).clone().requires_grad_(True)
        features = xyz_features(pos, ids.clone(), len(t))
        f = psi.xyz(features, ids.clone(), t[:, None].float() / T)
        return torch.autograd.grad(f.sum(), pos)[0]


@torch.no_grad()
def differences(head, labels, ids, t):
    """Evaluate all single-site substitutions once per (graph, old, new) triple."""
    k = head.features[0].in_features
    emb = head.features(
        torch.eye(k, device=labels.device, dtype=head.features[0].weight.dtype)
    )
    counts = emb.new_zeros(len(t) * k)
    index = ids * k + labels
    counts.scatter_add_(0, index, torch.ones_like(labels, dtype=emb.dtype))
    counts = counts.view(-1, k)
    n = counts.sum(1, keepdim=True)
    pooled = (counts / n) @ emb
    time = t[:, None].float() / T
    current = head.output(torch.cat((pooled, time), 1)).flatten()
    graph, old = counts.nonzero(as_tuple=True)
    changed = (
        pooled[graph, None, :]
        + (emb[None, :, :] - emb[old, None, :]) / n[graph, None, :]
    )
    new = head.output(
        torch.cat((changed, time[graph, None, :].expand(-1, k, -1)), 2)
    ).squeeze(-1)
    table = emb.new_zeros(len(t), k, k)
    table[graph, old] = new - current[graph, None]
    return table[ids, labels].scatter_(1, labels[:, None], 0.0)


def combine(base, changes):
    x, a, b = base
    dx, da, db = changes
    # expm1 preserves small adjustments, including exact identity at zero.
    def correct(c, d):
        return c.double() + (1 + c.double()) * torch.expm1(d)

    return x.double() + dx, correct(a, da), correct(b, db)


@torch.no_grad()
def corrections(psi, g, x, a, b, t):
    if psi.objective != "log_ratio":
        raise ValueError("Expected log-ratio checkpoint")
    m = g.fragment_mask == 0
    e = g.linker_bond_mask
    nodes = g.batch[m]
    pairs = g.batch[g.edge_index[0, e][::2]]
    return (
        xyz_gradient(psi, x[m], nodes, t),
        differences(psi.atom, a[m], nodes, t),
        differences(psi.bond, b[e][::2], pairs, t),
    )


@torch.no_grad()
def corrected_scores(model, psi, g, x, a, b, t, strengths=(1.0, 1.0, 1.0)):
    base = model.scores(g, x, a, b, t)
    if not any(strengths):
        return base
    changes = corrections(psi, g, x, a, b, t)
    return combine(base, tuple(weight * d for weight, d in zip(strengths, changes)))
