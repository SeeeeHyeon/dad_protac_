"""Paired PROTAC evaluation. Rates use all attempts except Unique and Novel (valid only).

Unique counts distinct canonical molecules per pair. Novel compares full molecules
to the PROTAC training split. Rec counts pairs with at least one exact match.
Emin is the mean of per-pair minima of pre-relaxation MMFF94 energy (kcal/mol).
RMSD uses aligned, index-matched heavy atoms after converged relaxation (angstrom).
"""
import argparse, sys, csv, re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT, LINKERNET
from dad.protac_sampling import prepare, read_result, source, graph, sample_path
from dad.reconstruction import template, reconstruct
from dad.evaluation import properties, canonical, sascorer
from dad.dataset import atoms
from openbabel import openbabel as ob
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolAlign
import torch, yaml
import numpy as np
import pandas as pd

VOCAB = atoms.dataset_info["atom_types"]
MODES = ("predicted", "openbabel")


def infer(g, x, a, pairs):
    """Infer the linker subgraph including its attachments. Keep fixed bonds from the template."""
    xyz = g.pos.clone()
    types = g.atom_type.clone()
    mask = g.fragment_mask == 0
    xyz[mask], types[mask] = x, a
    mol = ob.OBMol()
    mol.BeginModify()
    for k, point in zip(types.tolist(), xyz.tolist()):
        symbol, charge = re.fullmatch(r"([A-Z][a-z]?)\d+\((-?\d+)\)", VOCAB[k]).groups()
        atom = mol.NewAtom()
        atom.SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(symbol))
        atom.SetFormalCharge(int(charge))
        atom.SetVector(*point)
    mol.EndModify()
    mol.ConnectTheDots()
    mol.PerceiveBondOrders()
    bonds = {}
    for bond in ob.OBMolBondIter(mol):
        i, j = bond.GetBeginAtomIdx() - 1, bond.GetEndAtomIdx() - 1
        if not (mask[i] or mask[j]):
            continue
        order = 4 if bond.IsAromatic() else bond.GetBondOrder()
        if order not in (1, 2, 3, 4):
            raise ValueError("unsupported bond order")
        bonds[min(i, j), max(i, j)] = order
    return torch.tensor(
        [bonds.get((min(i, j), max(i, j)), 0) for i, j in pairs.tolist()]
    )


def connected(mask, pairs, b):
    # Each fixed fragment is connected. Contract them before RDKit sanitization.
    parent = {-1: -1, -2: -2, **{i: i for i, v in enumerate(mask) if not v}}

    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i

    for i, j in pairs[b.numpy() != 0]:
        parent[root(-mask[i] or i)] = root(-mask[j] or j)
    return root(-1) == root(-2), len({root(i) for i in parent}) == 1


def geometry(mol, row):
    work = Chem.AddHs(mol, addCoords=True)
    props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94")
    if props is None:
        raise ValueError("MMFF parameters unavailable")
    ff = AllChem.MMFFGetMoleculeForceField(work, props)
    if ff is None:
        raise ValueError("MMFF unavailable")
    energy = ff.CalcEnergy()
    if not np.isfinite(energy):
        raise ValueError("nonfinite energy")
    row["energy"] = energy
    if ff.Minimize(maxIts=1000) != 0:
        raise ValueError("MMFF did not converge")
    indices = [(a.GetIdx(), a.GetIdx()) for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    rms = rdMolAlign.AlignMol(work, mol, atomMap=indices)
    if not np.isfinite(rms):
        raise ValueError("nonfinite RMSD")
    row["rmsd"] = rms


def evaluate_case(row, ref, g, d, mode, training, sdf):
    base = template(g, ref)
    truth = canonical(ref)
    mask = g.fragment_mask.tolist()
    if len(Chem.GetMolFrags(base)) != mask.count(0) + 2:
        raise ValueError("Disconnected reference fragments")
    pairs = g.edge_index[:, g.linker_bond_mask][:, ::2].T.numpy()
    rows = []
    for j, (x, a, b) in enumerate(zip(d["x"], d["a"], d["b"])):
        result = dict(
            mol_id=row["mol_id"],
            sample=j,
            bridge=False,
            full=False,
            valid=False,
            recovered=False,
            novel=False,
            smiles="",
            error="",
            property_error="",
            mmff_error="",
            qed=np.nan,
            sa=np.nan,
            energy=np.nan,
            rmsd=np.nan,
        )
        rows.append(result)
        try:
            if mode == "openbabel":
                b = infer(g, x, a, pairs)
            result["bridge"], result["full"] = connected(mask, pairs, b)
            if not result["full"]:
                raise ValueError("disconnected")
            mol = reconstruct(base, g, x, a, b, VOCAB)
            smiles = canonical(mol)
        except (ValueError, RuntimeError, OverflowError) as exc:
            result["error"] = str(exc)
            continue
        result.update(
            valid=True,
            smiles=smiles,
            novel=smiles not in training,
            recovered=smiles == truth,
        )
        mol.SetProp("_Name", f"{row['mol_id']}_{j}")
        sdf.write(mol)
        try:
            result["qed"], result["sa"] = properties(smiles)
        except (ValueError, RuntimeError, OverflowError, ZeroDivisionError) as exc:
            result["property_error"] = str(exc)
        try:
            geometry(mol, result)
        except (ValueError, RuntimeError, OverflowError) as exc:
            result["mmff_error"] = str(exc)
    return rows


def summary(df):
    valid = df[df.valid]
    return dict(
        attempts=len(df),
        valid_count=len(valid),
        Valid=100 * df.valid.mean(),
        Bridge=100 * df.bridge.mean(),
        Full=100 * df.full.mean(),
        Unique=100 * valid.groupby("mol_id").smiles.nunique().sum() / len(valid)
        if len(valid)
        else np.nan,
        Novel=100 * valid.novel.mean(),
        Rec=100 * df.groupby("mol_id").recovered.max().mean(),
        QED=valid.qed.mean(),
        SA=valid.sa.mean(),
        Emin=valid.groupby("mol_id").energy.min().mean(),
        RMSD=valid.rmsd.mean(),
        energy_pairs=valid.groupby("mol_id").energy.min().count(),
        rmsd_count=valid.rmsd.count(),
    )


def plot(df, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for ax, key in zip(
        axes.flat, ["Valid", "Bridge", "Full", "Unique", "Novel", "Rec"]
    ):
        tab = df.pivot(index="experiment", columns="mode", values=key)
        tab.plot.bar(
            ax=ax, color=["#d48736", "#246492"], rot=18, legend=ax is axes[0, 0]
        )
        ax.set(xlabel="", title=key + " (%)", ylim=(0, 105))
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate(cfg):
    rows = prepare(cfg, True)
    out = ROOT / cfg["out"]
    missing = sum(
        not sample_path(cfg, row, name).exists()
        for name in cfg["experiments"]
        for row in rows
    )
    if missing:
        raise RuntimeError(f"{missing} files missing. Resume sampling first.")
    refs = Chem.SDMolSupplier(str(source(cfg)), removeHs=False)
    with (ROOT / "data/protacdb/train.csv").open(encoding="utf-8-sig") as f:
        training = {
            canonical(Chem.MolFromSmiles(r["canonical"])) for r in csv.DictReader(f)
        }
    sascorer.readFragmentScores(str(LINKERNET / "utils/fpscores"))
    ob.obErrorLog.SetOutputLevel(ob.obError)
    results = []
    for name in cfg["experiments"]:
        for mode in MODES:
            dest = out / "evaluation" / name / mode
            dest.mkdir(parents=True, exist_ok=True)
            records = []
            with Chem.SDWriter(str(dest / "valid.sdf")) as sdf, rdBase.BlockLogs():
                for i, row in enumerate(rows):
                    ref = refs[row["case"]]
                    d = read_result(cfg, row, name)
                    records.extend(
                        evaluate_case(row, ref, graph(ref), d, mode, training, sdf)
                    )
                    print(name, mode, i + 1, "/", len(rows), flush=True)
            df = pd.DataFrame(records)
            df.to_csv(dest / "samples.csv", index=False)
            pd.DataFrame(
                [dict(mol_id=k, **summary(sub)) for k, sub in df.groupby("mol_id")]
            ).to_csv(dest / "cases.csv", index=False)
            results.append(dict(experiment=name, mode=mode, **summary(df)))
    table = pd.DataFrame(results)
    table.to_csv(out / "summary.csv", index=False)
    plot(table, out / "comparison.png")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/sample_protac.yaml")
    evaluate(yaml.safe_load(p.parse_args().config.read_text()))
