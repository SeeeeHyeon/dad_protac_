"""ZINC pilot. Only the epsilon readout changes. Use train, evaluate or sample."""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch_geometric.loader import DataLoader
from dad import ROOT
from dad.dataset import zinc_cache
from dad.denoiser import Denoiser
from dad.diffusion import diffusion_loss
from dad.sampling import coefficients, sample_batch
from xyz_ablation import CASES, N, TIMES

OUT = ROOT / "runs/timestep_skip_001"
SEED, SIZE, BATCH, STEPS = 2023, 10000, 256, 3000
SAVE = (100, 500, 1000, 2000, 3000)
MODE = "sigma_xt_plus_delta"


class TimestepSkip(Denoiser):
    def forward(self, g, x, a, b, t):
        delta, ca, cb = super().forward(g, x, a, b, t)
        m = g.fragment_mask == 0
        sigma = (1 - self.keep[t[g.batch[m]]]).sqrt()[:, None]
        return delta + sigma * x[m], ca, cb


def train_loader():
    ds = zinc_cache("train")
    rng = torch.Generator().manual_seed(SEED)
    subset = torch.randperm(len(ds), generator=rng)[:SIZE]
    assert len(subset) == SIZE
    order = torch.cat(
        [
            subset[torch.randperm(SIZE, generator=rng)]
            for _ in range((BATCH * STEPS + SIZE - 1) // SIZE)
        ]
    )[: BATCH * STEPS]
    return DataLoader(
        ds,
        sampler=order.tolist(),
        batch_size=BATCH,
        num_workers=4,
        generator=torch.Generator().manual_seed(SEED),
    )


def train():
    random.seed(SEED)
    torch.manual_seed(SEED)
    loader = train_loader()
    model = TimestepSkip().cuda().train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=5e-5, betas=(0.99, 0.999), weight_decay=1e-8
    )
    torch.cuda.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=False)
    with (OUT / "train.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "noise_mse", "atom_mse", "bond_mse", "grad_norm"])
        for step, g in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            losses = diffusion_loss(model, g.cuda())
            losses.sum().backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 50, error_if_nonfinite=True
            )
            opt.step()
            xyz, atom, bond = losses.detach().tolist()
            writer.writerow([step, xyz, atom, bond, norm.item()])
            if step == 1 or step % 50 == 0:
                f.flush()
                print(
                    f"{step}/{STEPS} xyz={xyz:.6g} atom={atom:.6g} "
                    f"bond={bond:.6g} grad={norm.item():.5g}",
                    flush=True,
                )
            if step in SAVE:
                tmp = OUT / "checkpoint.tmp"
                torch.save(
                    dict(
                        model=model.state_dict(),
                        mode=MODE,
                        step=step,
                        seed=SEED,
                        subset_size=SIZE,
                        batch=BATCH,
                    ),
                    tmp,
                )
                tmp.replace(OUT / f"step_{step}.pt")


def load(step):
    state = torch.load(OUT / f"step_{step}.pt", map_location="cpu")
    assert state["mode"] == MODE and state["step"] == step
    model = TimestepSkip()
    model.load_state_dict(state["model"])
    return model.cuda().eval()


@torch.inference_mode()
def evaluate():
    import pandas as pd
    from dad.concrete_score import perturb
    from torch_scatter import scatter_mean

    ds = zinc_cache("val")
    assert len(ds) == 400
    batches = [g.cuda() for g in DataLoader(ds, batch_size=100)]
    rows = []
    fields = [
        "noise_mse",
        "xt_as_noise_mse",
        "atom_mse",
        "bond_mse",
        "x0_rmsd",
        "noisy_rmsd",
    ]
    for step in SAVE:
        model = load(step)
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
                x0 = (x[m] - (1 - k).sqrt() * eps) / k.sqrt()
                errors = [
                    scatter_mean(d.square().mean(-1), ids, dim=0)
                    for d, ids in [
                        (eps - noise, nodes),
                        (x[m] - noise, nodes),
                        (pa - ca, nodes),
                        (pb - cb, pairs),
                    ]
                ]
                errors.extend(
                    scatter_mean((p - g.pos[m]).square().sum(-1), nodes, dim=0).sqrt()
                    for p in (x0, x[m])
                )
                values = torch.stack(errors, 1)
                assert torch.isfinite(values).all()
                for i, v in enumerate(values.tolist()):
                    rows.append(
                        dict(step=step, t=t, case=100 * j + i, **dict(zip(fields, v)))
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "validation.csv", index=False)
    avg = df.groupby(["step", "t"])[fields].mean()
    avg.to_csv(OUT / "summary.csv")
    print(avg.loc[STEPS].to_string())


@torch.inference_mode()
def sample():
    import pandas as pd
    from evaluate_xyz_ablation import measure

    model = load(STEPS)
    ds = zinc_cache("val")
    steps = coefficients(model.keep, 499)
    rows = []
    for i in CASES:
        graph = ds[i]
        clean = graph.pos[graph.fragment_mask == 0]
        trace = {}

        def hook(t, x, s):
            if t in TIMES:
                trace[t] = x.reshape(N, -1, 3)
            return s

        rng = torch.Generator(device="cuda").manual_seed(SEED + i)
        result = sample_batch(model, graph, N, steps, rng, "cuda", xyz_hook=hook)
        trace[0] = result["x"]
        rng = torch.Generator().manual_seed(10000 + i)
        for t in (*TIMES, 0):
            k = model.keep[t].cpu()
            q = k.sqrt() * clean + (1 - k).sqrt() * torch.randn(
                N, len(clean), 3, generator=rng
            )
            for mode, coords in [("Forward", q), ("Skip", trace[t].cpu())]:
                for radius, far in measure(graph, coords):
                    rows.append((mode, t, radius, far))
        print("sampled case", i, flush=True)
    df = pd.DataFrame(rows, columns=["mode", "t", "r", "far"])
    summary = df.groupby(["mode", "t"]).agg(
        r50=("r", "median"),
        r95=("r", lambda r: r.quantile(0.95)),
        over10=("r", lambda r: 100 * (r > 10).mean()),
        far2=("far", lambda f: 100 * (f > 2).mean()),
    )
    summary.to_csv(OUT / "trajectory.csv")
    print(summary.to_string())


if __name__ == "__main__":
    actions = {"train": train, "evaluate": evaluate, "sample": sample}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
