"""Paired conditional score checks on PROTAC validation molecules only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
from dad.correction import combine, corrections, corrected_scores
from dad.dataset import encode
from dad.denoiser import Denoiser
from dad.psi import CorrectionPsi
from dad.classifier_w import T, NAMES
from rdkit import Chem
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Batch
from torch_scatter import scatter_sum

OUT = ROOT / "runs/correction_001"
TIMES = [1, 10, 50, 100, 200, 250, 300, 400, 450, 480, 490, 499]
SEED = 2023
REPEATS = 3


def load():
    base = torch.load(
        ROOT / "runs/zinc_pretrain_001/checkpoints/best.pt", map_location="cpu"
    )
    state = torch.load(
        ROOT / "runs/psi_log_001/checkpoints/best.pt", map_location="cpu"
    )
    print("Steps", base["step"], state["w_step"], state["step"])
    model = Denoiser()
    model.load_state_dict(base["model"])
    cfg = state["config"]
    psi = CorrectionPsi(cfg["hidden"], cfg["objective"]).double()
    psi.load_state_dict(state["model"])
    assert torch.equal(model.keep.double(), psi.keep)
    for net in (model, psi):
        net.requires_grad_(False).eval().cuda()
    graphs = []
    for mol in Chem.ForwardSDMolSupplier(
        str(ROOT / "data/protacdb/conformers/val.sdf"), removeHs=False
    ):
        assert mol.GetProp("split") == "val"
        graph = encode(
            dict(mol=mol, fragment_mask=list(map(int, mol.GetProp("fragment_mask"))))
        )
        graph.key = mol.GetProp("_Name")
        edges = graph.edge_index[:, graph.linker_bond_mask]
        assert torch.equal(edges[:, ::2], edges.flip(0)[:, 1::2])
        graphs.append(graph)
    assert len(set(g.key for g in graphs)) == len(graphs) == 955
    return model, psi, graphs


def perturb(g, k, rng):
    def discrete(clean, n):
        p = k * torch.nn.functional.one_hot(clean, n).double() + (1 - k) / n
        z = torch.multinomial(p, 1, generator=rng)
        return z.flatten(), p / p.gather(1, z) - 1

    m = g.fragment_mask == 0
    e = g.linker_bond_mask
    x, a, b = g.pos.clone(), g.atom_type.clone(), g.edge_type.clone()
    noise = torch.randn(x[m].shape, device=x.device, generator=rng)
    x[m] = k**0.5 * x[m] + (1 - k) ** 0.5 * noise
    a[m], ca = discrete(a[m], 14)
    noisy, cb = discrete(b[e][::2], 5)
    b[e] = noisy.repeat_interleave(2)
    return (x, a, b), (-noise.double() / (1 - k) ** 0.5, ca, cb)


def metrics(base, after, target, ids, n):
    base = base.double()
    delta = after - base
    residual = target - base

    def dot(u, v):
        return scatter_sum((u * v).sum(-1), ids, dim_size=n)

    def norm(u):
        return dot(u, u).sqrt()

    bn, dn, rn = map(norm, (base, delta, residual))
    size = torch.bincount(ids, minlength=n) * base.size(1)
    cos = dot(delta, residual) / (dn * rn).clamp_min(1e-300)
    return torch.stack(
        [
            rn.square() / size,
            dot(target - after, target - after) / size,
            bn,
            dn,
            dn / bn.clamp_min(1e-300),
            cos,
        ],
        1,
    )


@torch.no_grad()
def run(model, psi, graphs):
    frames = []
    for j in range(0, len(graphs), 32):
        g = Batch.from_data_list(graphs[j : j + 32]).cuda()
        n = g.num_graphs
        m, e = g.fragment_mask == 0, g.linker_bond_mask
        ids = g.batch[m]
        pairs = g.batch[g.edge_index[0, e][::2]]
        rng = torch.Generator(device="cuda").manual_seed(SEED + j)
        results = []
        checks = torch.ones((), device="cuda", dtype=torch.bool)
        for step in TIMES:
            t = torch.full((n,), step, device="cuda", dtype=torch.long)
            for rep in range(REPEATS):
                (x, a, b), target = perturb(g, float(model.keep[step]), rng)
                base = model.scores(g, x, a, b, t)
                changes = corrections(psi, g, x, a, b, t)
                after = combine(base, changes)
                checks &= (
                    (x[~m] == g.pos[~m]).all()
                    & (a[~m] == g.atom_type[~m]).all()
                    & (b[~e] == g.edge_type[~e]).all()
                )
                checks &= (b[e][::2] == b[e][1::2]).all()
                for c, z in zip(after[1:], (a[m], b[e][::2])):
                    checks &= (c >= -1).all() & (c.gather(1, z[:, None]) == 0).all()
                for i, ix in enumerate((ids, ids, pairs)):
                    checks &= (
                        torch.isfinite(changes[i]).all()
                        & torch.isfinite(after[i]).all()
                    )
                    results.append(metrics(base[i], after[i], target[i], ix, n))
        if not checks.item():
            raise ValueError(f"Invariant failed at batch {j}")
        vals = torch.cat(results).cpu().numpy()
        assert np.isfinite(vals).all()
        frame = pd.DataFrame(
            vals,
            columns=[
                "base_mse",
                "corrected_mse",
                "base_norm",
                "correction_norm",
                "relative_norm",
                "cosine",
            ],
        )
        frame["t"] = np.repeat(TIMES, REPEATS * 3 * n)
        frame["repeat"] = np.tile(np.repeat(range(REPEATS), 3 * n), len(TIMES))
        frame["head"] = np.tile(np.repeat(NAMES, n), len(TIMES) * REPEATS)
        frame["mol_id"] = np.tile(g.key, len(results))
        frames.append(frame)
        print(j + n, "/955", flush=True)
    return pd.concat(frames, ignore_index=True)


def numerical(model, psi, graphs):
    tests = []
    g = Batch.from_data_list(graphs[:3]).cuda()
    m, e = g.fragment_mask == 0, g.linker_bond_mask
    nodes = g.batch[m]
    pairs = g.batch[g.edge_index[0, e][::2]]
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    for step in (1, 250, 499):
        t = torch.full((3,), step, device="cuda", dtype=torch.long)
        (x, a, b), _ = perturb(g, float(model.keep[step]), rng)
        xyz = x[m].double()
        inputs = [xyz, a[m], b[e][::2], nodes, pairs, t]
        f = psi.log_ratio(*inputs)
        d = corrections(psi, g, x, a, b, t)

        def check(name, value, tol):
            tests.append(
                dict(
                    t=step,
                    check=name,
                    max_abs_error=value,
                    tolerance=tol,
                    passed=value <= tol,
                )
            )

        errors = []
        h = 1e-5
        for j in range(3):
            i = int((nodes == j).nonzero()[0])
            for axis in range(3):
                shift = torch.zeros_like(xyz)
                shift[i, axis] = h
                fd = (
                    psi.log_ratio(xyz + shift, *inputs[1:])[j, 0]
                    - psi.log_ratio(xyz - shift, *inputs[1:])[j, 0]
                ) / (2 * h)
                errors.append((fd - d[0][i, axis]).abs())
        check("xyz_central_difference", torch.stack(errors).max().item(), 1e-5)
        for col, ids, k in [(1, nodes, 14), (2, pairs, 5)]:
            errors = []
            for j in range(3):
                z = inputs[col]
                for old in z[ids == j].unique():
                    i = int(((ids == j) & (z == old)).nonzero()[0])
                    for new in range(k):
                        candidate = inputs.copy()
                        candidate[col] = z.clone()
                        candidate[col][i] = new
                        direct = psi.log_ratio(*candidate)[j, col] - f[j, col]
                        errors.append((direct - d[col][i, new]).abs())
            check(NAMES[col] + "_substitution", torch.stack(errors).max().item(), 1e-9)
        base = model.scores(g, x, a, b, t)
        identity = combine(base, tuple(torch.zeros_like(v) for v in d))
        check(
            "identity",
            max((v - u).abs().max().item() for v, u in zip(base, identity)),
            0,
        )
        with torch.inference_mode():
            scores = corrected_scores(
                model, psi, g, x.clone(), a.clone(), b.clone(), t.clone()
            )
            assert all(torch.isfinite(v).all() for v in scores)
            edge_scores = scores[2].repeat_interleave(2, dim=0)
            check(
                "paired_bond",
                float((edge_scores[::2] - edge_scores[1::2]).abs().max()),
                0,
            )
    df = pd.DataFrame(tests)
    df.to_csv(OUT / "numerical_checks.csv", index=False)
    print(df.groupby("check").max_abs_error.max())
    assert df.passed.all()


def summarize(df):
    assert len(df) == 955 * len(TIMES) * REPEATS * 3
    assert not df.duplicated(["mol_id", "t", "repeat", "head"]).any()

    def aggregate(keys):
        z = df.groupby(keys)
        s = z[
            ["base_mse", "corrected_mse", "base_norm", "correction_norm", "cosine"]
        ].mean()
        s["improvement_pct"] = 100 * (1 - s.corrected_mse / s.base_mse)
        s["relative_norm_median"] = z.relative_norm.median()
        s["relative_norm_p99"] = z.relative_norm.quantile(0.99)
        s["positive_pct"] = (
            100 * (df.corrected_mse < df.base_mse).groupby([df[k] for k in keys]).mean()
        )
        return s

    total = aggregate(["head"])
    ts = aggregate(["head", "t"])
    total.to_csv(OUT / "summary.csv")
    ts.to_csv(OUT / "timestep_metrics.csv")
    print(total.to_string())
    print(ts.improvement_pct.unstack(0).to_string())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for j, name in enumerate(NAMES):
        s = ts.loc[name]
        a, b = axes[:, j]
        for col, label, color in [
            ("base_mse", "Base", "#3966a7"),
            ("corrected_mse", "Corrected", "#c14f22"),
        ]:
            a.plot(s.index, s[col], ".-", label=label, color=color)
        a.set(yscale="log", title=name.upper(), ylabel="Conditional score MSE")
        a.legend()
        b.axhline(0, color="0.4", lw=0.8)
        b.plot(s.index, s.improvement_pct, "o-", color="#007865", ms=4)
        b.set(yscale="symlog", ylabel="MSE reduction (%)", xlabel="Forward timestep")
        for ax in (a, b):
            ax.grid(alpha=0.2)
    fig.suptitle("PROTAC validation | 955 molecules × 3 noise draws | unit guidance")
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    args = load()
    numerical(*args)
    df = run(*args)
    df.to_csv(OUT / "samples.csv", index=False)
    summarize(df)
