"""Fixed-fragment sampling with reference linker length."""
import hashlib
from pathlib import Path
import torch
from torch_geometric.data import Batch
from .dataset import fingerprint


def identity(cfg):
    return dict(
        cfg,
        index_key=fingerprint(Path(cfg["index"])),
        checkpoint_sha256=hashlib.sha256(
            Path(cfg["checkpoint"]).read_bytes()
        ).hexdigest(),
        sampler_version=1,
    )


def coefficients(keep, start):
    k = keep.detach().cpu().double()
    if not 1 <= start < len(k):
        raise ValueError("Invalid starting timestep")
    steps = []
    for t in range(start, 0, -1):
        alpha = (k[t] / k[t - 1]).item()
        if not 1e-8 < alpha < 1:
            raise ValueError(f"Unstable transition at t={t}")
        beta = 1 - alpha
        sigma = (beta * (1 - k[t - 1]) / (1 - k[t])).sqrt().item()
        steps.append((t, alpha, beta, sigma))
    return steps


def posterior(current, score, alpha, beta):
    # Invert the uniform channel per site, project negative entries to
    # zero and condition on the observed class. Normalization of the
    # projected prior cancels in the final Bayesian normalization.
    ratio = 1 + score.double()
    p = ratio / ratio.sum(-1, keepdim=True)
    u = beta / score.size(-1)
    prior = ((p - u) / alpha).clamp_min(0)
    weights = prior * u
    idx = current[:, None]
    weights.scatter_add_(1, idx, alpha * prior.gather(1, idx))
    return weights / weights.sum(-1, keepdim=True)


def draw(current, score, alpha, beta, rng):
    prob = posterior(current, score, alpha, beta)
    return torch.multinomial(prob, 1, generator=rng).flatten()


@torch.inference_mode()
def sample_batch(
    model, graph, count, steps, rng, device, *, xyz_hook=None, state_hook=None
):
    g = Batch.from_data_list([graph] * count).to(device)
    m = g.fragment_mask == 0
    e = g.linker_bond_mask
    x, a, b = g.pos, g.atom_type, g.edge_type
    n = int((graph.fragment_mask == 0).sum()) * count
    pairs = int(graph.linker_bond_mask.sum()) * count // 2
    # Overwrite all target values before the first network call.
    x[m] = torch.randn(n, 3, device=device, generator=rng)
    a[m] = torch.randint(14, (n,), device=device, generator=rng)
    b[e] = torch.randint(5, (pairs,), device=device, generator=rng).repeat_interleave(2)
    finite = torch.tensor(True, device=device)
    for t, alpha, beta, sigma in steps:
        if state_hook is not None:
            state_hook(t, x, b, m, e)
        times = torch.full((count,), t, device=device, dtype=torch.long)
        sx, sa, sb = model.scores(g, x, a, b, times)
        if xyz_hook is not None:
            sx = xyz_hook(t, x[m], sx)
        coords = (x[m] + beta * sx) / alpha**0.5
        if t > 1:
            coords += sigma * torch.randn(n, 3, device=device, generator=rng)
        atoms = draw(a[m], sa, alpha, beta, rng)
        bonds = draw(b[e][::2], sb, alpha, beta, rng)
        finite &= torch.isfinite(coords).all()
        x[m], a[m], b[e] = coords, atoms, bonds.repeat_interleave(2)
    if state_hook is not None:
        state_hook(0, x, b, m, e)
    if not finite.item():
        raise FloatingPointError("Nonfinite coordinates")
    return dict(
        x=x[m].reshape(count, -1, 3).cpu(),
        a=a[m].reshape(count, -1).cpu(),
        b=b[e][::2].reshape(count, -1).cpu(),
    )


def sample_case(model, graph, case, cfg, steps, device):
    edges = graph.edge_index[:, graph.linker_bond_mask]
    if not torch.equal(edges[:, ::2], edges.flip(0)[:, 1::2]):
        raise ValueError("Missing paired directed edges")
    rng = torch.Generator(device=device).manual_seed(cfg["seed"] + case)
    chunks = [
        sample_batch(
            model, graph, min(cfg["batch"], cfg["samples"] - i), steps, rng, device
        )
        for i in range(0, cfg["samples"], cfg["batch"])
    ]
    return {k: torch.cat([chunk[k] for chunk in chunks]) for k in ("x", "a", "b")}
