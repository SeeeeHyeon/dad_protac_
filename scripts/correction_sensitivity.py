"""Paired guidance strength sweep on the Step 6 validation draws."""
from validate_correction import (
    ROOT,
    SEED,
    TIMES,
    REPEATS,
    NAMES,
    Batch,
    torch,
    np,
    pd,
    load,
    perturb,
    corrections,
    combine,
    OUT as REFERENCE,
)
from torch_scatter import scatter_mean

OUT = ROOT / "runs/correction_sensitivity_001"
GRID = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0)


@torch.no_grad()
def worker(rank, world):
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    model, psi, graphs = load()
    frames = []
    for j in range(rank * 32, len(graphs), 32 * world):
        g = Batch.from_data_list(graphs[j : j + 32]).cuda()
        n = g.num_graphs
        nodes = g.batch[g.fragment_mask == 0]
        pairs = g.batch[g.edge_index[0, g.linker_bond_mask][::2]]
        rng = torch.Generator(device="cuda").manual_seed(SEED + j)
        results = []
        for step in TIMES:
            t = torch.full((n,), step, device="cuda", dtype=torch.long)
            for rep in range(REPEATS):
                (x, a, b), target = perturb(g, float(model.keep[step]), rng)
                base = model.scores(g, x, a, b, t)
                changes = corrections(psi, g, x, a, b, t)
                # Scale log differences before expm1 for categorical variables.
                for strength in GRID:
                    after = combine(base, tuple(strength * d for d in changes))
                    for y, z, ix in zip(target, after, (nodes, nodes, pairs)):
                        results.append(
                            scatter_mean(
                                (y - z).square().mean(-1), ix, dim=0, dim_size=n
                            )
                        )
        values = (
            torch.stack(results)
            .cpu()
            .numpy()
            .reshape(len(TIMES) * REPEATS, len(GRID), 3 * n)
        )
        assert np.isfinite(values).all()
        frame = pd.DataFrame(
            values.transpose(0, 2, 1).reshape(-1, len(GRID)),
            columns=[f"l_{v:g}" for v in GRID],
        )
        frame["t"] = np.repeat(TIMES, REPEATS * 3 * n)
        frame["repeat"] = np.tile(np.repeat(range(REPEATS), 3 * n), len(TIMES))
        frame["head"] = np.tile(np.repeat(NAMES, n), len(TIMES) * REPEATS)
        frame["mol_id"] = np.tile(g.key, len(TIMES) * REPEATS * 3)
        frames.append(frame)
        print(rank, j, n, flush=True)
    pd.concat(frames, ignore_index=True).to_csv(OUT / f"part_{rank}.csv", index=False)


def sweep():
    OUT.mkdir(parents=True, exist_ok=True)
    world = min(2, torch.cuda.device_count())
    assert world
    torch.multiprocessing.spawn(worker, args=(world,), nprocs=world)
    parts = [OUT / f"part_{i}.csv" for i in range(world)]
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(OUT / "samples.csv", index=False)
    for p in parts:
        p.unlink()


def report():
    keys = ["mol_id", "t", "repeat", "head"]
    df = pd.read_csv(OUT / "samples.csv")
    ref = pd.read_csv(REFERENCE / "samples.csv")
    df = df.merge(
        ref[keys + ["base_mse", "corrected_mse"]], on=keys, validate="one_to_one"
    )
    assert len(df) == 955 * len(TIMES) * REPEATS * 3
    checks = []
    for name, old in [("l_0", "base_mse"), ("l_1", "corrected_mse")]:
        for head, d in df.groupby("head"):
            checks.append(
                dict(
                    head=head,
                    endpoint=name,
                    old=d[old].mean(),
                    new=d[name].mean(),
                    relative_change=(d[name].mean() / d[old].mean() - 1),
                )
            )
    pd.DataFrame(checks).to_csv(OUT / "endpoints.csv", index=False)
    print(pd.DataFrame(checks))
    total = []
    steps = []
    boot = np.random.default_rng(SEED).integers(955, size=(3000, 955))
    for head, d in df.groupby("head"):
        means = d.groupby("mol_id").mean(numeric_only=True)
        for lam in GRID:
            col = f"l_{lam:g}"

            def metrics(part):
                y = part[col]
                base = part.l_0
                return dict(
                    head=head,
                    strength=lam,
                    mse=y.mean(),
                    change_pct=100 * (y.mean() / base.mean() - 1),
                    improved_pct=100 * (y < base).mean(),
                    median_change_pct=100 * ((y / base).median() - 1),
                )

            row = metrics(d)
            differences = (means[col] - means.l_0).to_numpy()
            delta = differences[boot].mean(1)
            row["delta_low"], row["delta_high"] = np.percentile(delta, [2.5, 97.5])
            total.append(row)
            for t, part in d.groupby("t"):
                steps.append(dict(t=t, **metrics(part)))
    total = pd.DataFrame(total)
    steps = pd.DataFrame(steps)
    total.to_csv(OUT / "summary.csv", index=False)
    steps.to_csv(OUT / "timestep_metrics.csv", index=False)
    print(total.to_string(index=False))
    print(steps[steps.change_pct < 0].to_string(index=False))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for j, head in enumerate(NAMES):
        a, b = axes[:, j]
        z = total[total["head"] == head]
        a.plot(range(len(GRID)), z.change_pct, "o-", color="#235e88")
        a.set_xticks(range(len(GRID)))
        a.set_xticklabels([f"{v:g}" for v in GRID])
        a.axhline(0, c="gray", lw=0.8)
        a.set_yscale("symlog", linthresh=0.01)
        a.set(title=head.upper(), ylabel="Mean MSE change (%)", xlabel="Strength λ")
        a.grid(alpha=0.2)
        for v in (0.01, 0.05, 0.1, 1):
            z = steps[(steps["head"] == head) & (steps.strength == v)]
            b.plot(z.t, z.change_pct, ".-", label=f"λ={v:g}")
        b.axhline(0, c="gray", lw=0.8)
        b.set_yscale("symlog", linthresh=0.1)
        b.set(xlabel="Timestep", ylabel="MSE change (%)")
        b.grid(alpha=0.2)
        b.legend(fontsize=8)
    fig.suptitle(
        "PROTAC validation | change vs. no guidance | lower is better", fontsize=15
    )
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    sweep()
    report()
