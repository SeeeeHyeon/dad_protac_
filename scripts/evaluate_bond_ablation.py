"""Compare graph validity, indexed reconstruction and geometric errors."""
from bond_ablation import OUT, CASES, CKPT, ROOT, zinc_cache, N
from xyz_ablation import OUT as BASE
from evaluate_xyz_ablation import assess, measure
from dad.evaluation import canonical
from dad.reconstruction import template
from dad.sampling import coefficients, posterior
from rdkit import Chem
import numpy as np
import pandas as pd
import torch


def verify(keep):
    # All five clean labels crossed with all five observed labels.
    eye = torch.eye(5, dtype=torch.double)
    clean = eye.repeat_interleave(5, 0)
    current = torch.arange(5).repeat(5)
    worst = 0
    for t, alpha, beta, _ in coefficients(keep, 499):
        prev = keep[t - 1] * clean + (1 - keep[t - 1].double()) / 5
        pt = keep[t] * clean + (1 - keep[t].double()) / 5
        score = pt / pt.gather(1, current[:, None]) - 1
        direct = prev * (alpha * eye[current] + beta / 5)
        direct /= direct.sum(1, keepdim=True)
        worst = max(
            worst, (posterior(current, score, alpha, beta) - direct).abs().max().item()
        )
    assert worst < 1e-9
    print("Posterior max absolute error", worst)
    return worst


def evaluate():
    ds = zinc_cache("val")
    state = torch.load(CKPT, map_location="cpu")
    err = verify(state["model"]["keep"])
    refs = Chem.SDMolSupplier(
        str(ROOT / "data/zinc_difflinker/zinc_final_val_mol.sdf"), removeHs=False
    )
    rows = []
    for i in CASES:
        g = ds[i]
        mask = g.fragment_mask.tolist()
        m = g.fragment_mask == 0
        pairs = g.edge_index[:, g.linker_bond_mask][:, ::2].T
        b = g.edge_type[g.linker_bond_mask][::2]
        u, v = pairs[b > 0].T
        target = (g.pos[u] - g.pos[v]).norm(dim=-1)
        base = template(g, refs[i])
        truth = canonical(refs[i])
        data = torch.load(BASE / f"case_{i}.pt")
        data.update(torch.load(OUT / f"case_{i}.pt"))
        for mode in ("Original", "Hard450", "OracleXYZ", "OracleBond"):
            d = data[mode]
            records = assess(
                i,
                mode,
                d,
                g,
                mask,
                pairs.numpy(),
                measure(g, d["x"]),
                base,
                truth,
                state,
            )
            xyz = g.pos.repeat(N, 1, 1)
            xyz[:, m] = d["x"]
            lengths = (xyz[:, u] - xyz[:, v]).norm(dim=-1)
            pred = d["b"]
            stats = dict(
                rmsd=(d["x"] - g.pos[m]).square().sum(-1).mean(-1).sqrt(),
                length_mae=(lengths - target).abs().mean(1),
                bond_recall=(pred[:, b > 0] > 0).float().mean(1),
                bond_type=(pred[:, b > 0] == b[b > 0]).float().mean(1),
                false_bonds=(pred[:, b == 0] > 0).sum(1),
                atom_acc=(d["a"] == g.atom_type[m]).float().mean(1),
            )
            for j, row in enumerate(records):
                row.update({k: z[j].item() for k, z in stats.items()})
            rows.extend(records)
    df = pd.DataFrame(rows)
    assert len(df) == 4 * N * len(CASES)
    assert df.query("mode=='OracleXYZ'").rmsd.max() == 0
    assert df.query("mode=='OracleBond'").bond_type.min() == 1
    df.to_csv(OUT / "samples.csv", index=False)
    percent = ["bridge", "full", "valid", "bond_recall", "bond_type", "atom_acc"]
    df[percent] = df[percent].astype(float) * 100
    keys = percent + ["false_bonds", "rmsd", "length_mae"]
    cases = df.groupby(["mode", "case"])[keys].mean()
    cases["Rec"] = 100 * df.groupby(["mode", "case"]).recovered.max().astype(float)
    cases.to_csv(OUT / "cases.csv")
    result = cases.groupby(level=0).mean()
    result["r95"] = df.groupby("mode").radius.quantile(0.95)
    result["over10"] = 100 * (df.radius > 10).groupby(df["mode"]).mean()
    result.to_csv(OUT / "summary.csv")
    print(result.round(3).to_string())
    idx = np.random.default_rng(2023).integers(len(CASES), size=(10000, len(CASES)))
    ci = []
    for mode in ["Hard450", "OracleXYZ", "OracleBond"]:
        delta = cases.loc[mode] - cases.loc["Original"]
        for key in delta:
            vals = delta[key].to_numpy()
            lo, hi = np.percentile(vals[idx].mean(1), [2.5, 97.5])
            ci.append(dict(mode=mode, metric=key, diff=vals.mean(), lo=lo, hi=hi))
    pd.DataFrame(ci).to_csv(OUT / "paired.csv", index=False)
    (OUT / "posterior_check.txt").write_text(f"499 x 5 x 5 max absolute error {err}\n")


if __name__ == "__main__":
    evaluate()
