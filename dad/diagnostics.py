import torch
from itertools import combinations

NAMES = ("xyz", "atom", "bond")


def diagnostics(model, losses):
    params = list(model.net.parameters())
    grads = {}
    for name, loss in zip(NAMES, losses):
        parts = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        grads[name] = torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).flatten()
                for p, g in zip(params, parts)
            ]
        )
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(grads[name])
            grads[name].div_(torch.distributed.get_world_size())
    stats = {"grad_" + k: v.norm().item() for k, v in grads.items()}
    for a, b in combinations(NAMES, 2):
        stats[a + "_" + b] = torch.cosine_similarity(grads[a], grads[b], dim=0).item()
    return stats


def summarize(records):
    errors, t, peak = [torch.cat(v) for v in zip(*records)]
    values = dict(zip(NAMES, errors.mean(0).tolist()))
    values.update(zip(("atom_max", "bond_max"), peak.amax(0).tolist()))
    for start in range(0, 500, 100):
        sel = errors[(t > start) & (t <= start + 100)]
        if len(sel):
            values.update(
                zip(
                    [f"{k}_t{start+1}_{start+100}" for k in NAMES], sel.mean(0).tolist()
                )
            )
    return values
