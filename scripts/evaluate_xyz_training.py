"""Fixed-t validation of paired XYZ models, using identical noisy inputs."""
from xyz_training_pilot import OUT, ROOT, Pilot, zinc_cache, DataLoader, torch, SEED
from dad.concrete_score import perturb
from torch_scatter import scatter_mean
import pandas as pd


@torch.inference_mode()
def evaluate():
    ds = zinc_cache("val")
    assert len(ds) == 400
    batches = [g.cuda() for g in DataLoader(ds, batch_size=100)]
    rows = []
    logs = []
    for mode in "ABC":
        logs.append(pd.read_csv(OUT / f"{mode}.csv").assign(mode=mode))
        model = Pilot(mode).cuda().eval()
        for step in (100, 500, 1000):
            model.load_state_dict(
                torch.load(OUT / f"{mode}_{step}.pt", map_location="cpu")["model"]
            )
            torch.cuda.manual_seed(SEED + 1)
            for t in (1, 10, 50, 100, 200, 250, 300, 400, 450, 480, 490, 499):
                k = model.keep[t]
                for j, g in enumerate(batches):
                    m, e = g.fragment_mask == 0, g.linker_bond_mask
                    nodes = g.batch[m]
                    pairs = g.batch[g.edge_index[0, e][::2]]
                    x, a, b = g.pos.clone(), g.atom_type.clone(), g.edge_type.clone()
                    noise = torch.randn_like(x[m])
                    x[m] = k.sqrt() * x[m] + (1 - k).sqrt() * noise
                    a[m], ca = perturb(a[m], k, 14)
                    bonds, cb = perturb(b[e][::2], k, 5)
                    b[e] = bonds.repeat_interleave(2)
                    eps, pa, pb = model(
                        g,
                        x,
                        a,
                        b,
                        torch.full((g.num_graphs,), t, device="cuda", dtype=torch.long),
                    )
                    scores = torch.stack(
                        [
                            scatter_mean((p - q).square().mean(-1), groups, dim=0)
                            for p, q, groups in [
                                (eps, noise, nodes),
                                (x[m], noise, nodes),
                                (pa, ca, nodes),
                                (pb, cb, pairs),
                            ]
                        ],
                        1,
                    )
                    assert torch.isfinite(scores).all()
                    for i, (xyz, base, atom, bond) in enumerate(scores.tolist()):
                        rows.append(
                            dict(
                                mode=mode,
                                step=step,
                                t=t,
                                case=j * 100 + i,
                                xyz=xyz,
                                xt=base,
                                atom=atom,
                                bond=bond,
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "validation.csv", index=False)
    avg = df.groupby(["step", "t", "mode"])[["xyz", "xt", "atom", "bond"]].mean()
    avg.to_csv(OUT / "summary.csv")
    print(avg.xyz.unstack().round(5).to_string())
    print(avg.loc[1000].xt.unstack()["A"])
    train = pd.concat(logs)
    assert (
        train.pivot(index="step", columns="mode", values="t_sum").nunique(axis=1).max()
        == 1
    )
    assert train.groupby("mode").size().min() == 1000
    print(
        train.assign(clipped=train.grad > 50)
        .groupby("mode")
        .agg({"grad": ["median", "max"], "clipped": "mean"})
    )
    print(avg.loc[1000].groupby("mode").mean())


if __name__ == "__main__":
    evaluate()
