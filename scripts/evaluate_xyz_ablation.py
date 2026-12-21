"""Evaluate the paired XYZ experiment after all case files are written."""
from collections import defaultdict

from xyz_ablation import OUT, CASES, CKPT, ROOT, TIMES, MODES, N, zinc_cache
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from dad.reconstruction import template, reconstruct
from dad.evaluation import canonical, linker_key


def connectivity(mask, pairs, b):
    # Contract each connected, fixed fragment to a single vertex.
    nodes = [-v if v else i for i, v in enumerate(mask)]
    adj = defaultdict(list)
    for u, v in pairs[b.numpy() > 0]:
        a, c = nodes[u], nodes[v]
        adj[a].append(c)
        adj[c].append(a)
    todo = [-1]
    seen = set(todo)
    for u in todo:
        for v in adj[u]:
            if v not in seen:
                todo.append(v)
                seen.add(v)
    return -2 in seen, len(seen) == mask.count(0) + 2


def measure(g, x):
    radius = x.norm(dim=-1).amax(1)
    distances = [
        torch.cdist(
            x,
            g.pos[g.fragment_mask == j][None],
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        .flatten(1)
        .amin(1)
        for j in (1, 2)
    ]
    far = torch.stack(distances).amax(0)
    return np.stack([radius.numpy(), far.numpy()], axis=1)


def assess(i, mode, d, g, mask, pairs, metrics, base, truth, state):
    samples = []
    for j in range(N):
        x, a, b = (d[key][j] for key in ("x", "a", "b"))
        bridge, full = connectivity(mask, pairs, b)
        row = dict(
            case=i,
            mode=mode,
            sample=j,
            bridge=bridge,
            full=full,
            valid=False,
            recovered=False,
            radius=metrics[j, 0],
            far=metrics[j, 1],
        )
        samples.append(row)
        if full:
            try:
                with rdBase.BlockLogs():
                    mol = reconstruct(base, g, x, a, b, state["vocab"])
                    smi = canonical(mol)
                    linker_key(mol, mask)
            except (RuntimeError, ValueError) as exc:
                row["error"] = str(exc)
            else:
                row.update(valid=True, recovered=smi == truth, smiles=smi)
    return samples


def evaluate():
    ds = zinc_cache("val")
    state = torch.load(CKPT, map_location="cpu")
    keep = state["model"]["keep"]
    refs = Chem.SDMolSupplier(
        str(ROOT / "data/zinc_difflinker/zinc_final_val_mol.sdf"), removeHs=False
    )
    samples = []
    stats = defaultdict(list)
    for i in CASES:
        data = torch.load(OUT / f"case_{i}.pt", map_location="cpu")
        g = ds[i]
        mask = g.fragment_mask.tolist()
        base = template(g, refs[i])
        assert len(Chem.GetMolFrags(base)) == mask.count(0) + 2
        truth = canonical(refs[i])
        pairs = g.edge_index[:, g.linker_bond_mask][:, ::2].T.numpy()
        clean = g.pos[g.fragment_mask == 0]
        rng = torch.Generator().manual_seed(10000 + i)
        for t in (*TIMES, 0):
            q = keep[t].sqrt() * clean + (1 - keep[t]).sqrt() * torch.randn(
                N, len(clean), 3, generator=rng
            )
            stats["Forward", t].append(measure(g, q))
        for mode in MODES:
            d = data[mode]
            assert torch.equal(d["trace"][499], data["Original"]["trace"][499])
            for t, x in {**d["trace"], 0: d["x"]}.items():
                assert torch.isfinite(x).all()
                metrics = measure(g, x)
                stats[mode, t].append(metrics)
            samples.extend(
                assess(i, mode, d, g, mask, pairs, metrics, base, truth, state)
            )
    df = pd.DataFrame(samples)
    df.to_csv(OUT / "samples.csv", index=False)
    trajectory = []
    for (mode, t), values in stats.items():
        r, f = np.concatenate(values).T
        trajectory.append(
            dict(
                mode=mode,
                t=t,
                r50=np.median(r),
                r95=np.percentile(r, 95),
                over10=100 * np.mean(r > 10),
                far2=100 * np.mean(f > 2),
            )
        )
    traj = pd.DataFrame(trajectory)
    traj.to_csv(OUT / "trajectory.csv", index=False)
    cases = df.groupby(["case", "mode"]).agg(
        valid=("valid", "mean"),
        bridge=("bridge", "mean"),
        full=("full", "mean"),
        recovered=("recovered", "max"),
    )
    cases.to_csv(OUT / "cases.csv")
    valid = cases.valid.unstack()
    idx = np.random.default_rng(2023).integers(len(valid), size=(10000, len(valid)))
    summary = []
    for mode in MODES:
        sub = df[df["mode"] == mode]
        diff = 100 * (valid[mode] - valid.Original).to_numpy()
        low, high = np.percentile(diff[idx].mean(1), [2.5, 97.5])
        summary.append(
            dict(
                mode=mode,
                n=len(sub),
                valid_count=sub.valid.sum(),
                Valid=100 * sub.valid.mean(),
                bridge=100 * sub.bridge.mean(),
                full=100 * sub.full.mean(),
                Rec=100 * sub.groupby("case").recovered.max().mean(),
                over10=100 * (sub.radius > 10).mean(),
                r95=sub.radius.quantile(0.95),
                delta_pp=diff.mean(),
                ci_low=low,
                ci_high=high,
            )
        )
    result = pd.DataFrame(summary)
    result.to_csv(OUT / "summary.csv", index=False)
    print(result.round(3).to_string(index=False))
    print(traj.pivot(index="t", columns="mode", values="r95").round(2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    colors = ["#ae4037", "#007c70", "#3865ac", "#a36b0b", "#51555e"]
    for mode, color in zip((*MODES, "Forward"), colors):
        s = traj[traj["mode"] == mode]
        for ax in axes[:2]:
            ax.plot(
                s.t,
                s.r95,
                label=mode,
                color=color,
                linestyle="--" if mode == "Forward" else "-",
            )
    axes[0].set(
        xlim=(499, 450),
        title="Early reverse steps",
        ylabel="95th percentile of max linker radius (Å)",
    )
    axes[1].set(xlim=(499, 0), title="Full reverse trajectory")
    for ax in axes[:2]:
        ax.set_xlabel("Timestep")
        ax.grid(alpha=0.18)
    axes[0].legend(frameon=False)
    ax = axes[2]
    bars = ax.bar(result["mode"], result.Valid, color=colors[:4])
    for bar, v in zip(bars, result.Valid):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.2, f"{v:.2f}%", ha="center")
    ax.set(
        title="Valid molecules", ylabel="Valid (%)", ylim=(0, result.Valid.max() * 1.2)
    )
    fig.suptitle("ZINC validation  •  40 cases × 50 samples per condition", fontsize=15)
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    evaluate()
