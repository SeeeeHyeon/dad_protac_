import argparse, csv, json, pickle, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT, LINKERNET
import torch, yaml
from rdkit import Chem, rdBase
from dad.dataset import atoms, load_data, fingerprint
from dad.reconstruction import template, reconstruct
from dad.evaluation import canonical, linker_key, properties, summarize, sascorer


def evaluate(out):
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    paths = [out / "samples" / f"case_{i:04d}.pt" for i in range(cfg["cases"])]
    missing = sum(not p.exists() for p in paths)
    if missing:
        raise RuntimeError(f"{missing} cases missing. Resume sampling first.")
    index = Path(cfg["index"])
    if fingerprint(index) != cfg["index_key"]:
        raise ValueError("Test index changed")
    ds = load_data(index, splits=("test",))["test"]
    refs = Chem.SDMolSupplier(
        str(ROOT / "data/zinc_difflinker/zinc_final_test_mol.sdf"), removeHs=False
    )
    if len(ds) != len(paths) or len(refs) != len(ds):
        raise ValueError("Test split size mismatch")
    utils = LINKERNET / "utils"
    with (utils / "train_linker_smiles.pkl").open("rb") as f:
        training = set(pickle.load(f))
    sascorer.readFragmentScores(str(utils / "fpscores"))
    vocab = atoms.dataset_info["atom_types"]
    groups = []
    count = cfg["samples"]
    fields = [
        "case",
        "sample",
        "valid",
        "reason",
        "smiles",
        "linker",
        "novel",
        "recovered",
        "qed",
        "sa",
    ]
    with (out / "metrics.tmp").open("w", newline="") as f, Chem.SDWriter(
        str(out / "molecules.tmp.sdf")
    ) as sdf:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, path in enumerate(paths):
            g = ds[i]
            ref = refs[i]
            truth = canonical(ref)
            base = template(g, ref)
            mask = g.fragment_mask.tolist()
            batch = torch.load(path, map_location="cpu")
            n = mask.count(0)
            pairs = int(g.linker_bond_mask.sum()) // 2
            if (
                batch["case"] != i
                or batch["x"].shape != (count, n, 3)
                or batch["a"].shape != (count, n)
                or batch["b"].shape != (count, pairs)
                or not torch.isfinite(batch["x"]).all()
            ):
                raise ValueError(f"Invalid sample file: {path}")
            rows = []
            for j in range(count):
                row = dict(case=i, sample=j, valid=False)
                try:
                    with rdBase.BlockLogs():
                        mol = reconstruct(
                            base, g, batch["x"][j], batch["a"][j], batch["b"][j], vocab
                        )
                        smi = canonical(mol)
                        key = linker_key(mol, mask)
                except (ValueError, RuntimeError) as exc:
                    row["reason"] = str(exc)
                else:
                    with rdBase.BlockLogs():
                        qed, sa = properties(smi)
                    row.update(
                        valid=True,
                        smiles=smi,
                        linker=key,
                        novel=key not in training,
                        recovered=smi == truth,
                        qed=qed,
                        sa=sa,
                    )
                    rows.append(row)
                    mol.SetProp("_Name", f"case_{i:04d}_sample_{j:04d}")
                    sdf.write(mol)
                writer.writerow(row)
            groups.append(rows)
            print(f"{i+1}/{len(paths)} | valid {len(rows)}/{count}", flush=True)
    (out / "metrics.tmp").replace(out / "metrics.csv")
    (out / "molecules.tmp.sdf").replace(out / "molecules.sdf")
    summary = summarize(groups, count)
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(result + "\n")
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary)
        writer.writeheader()
        writer.writerow(summary)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "runs/zinc_sampling_001")
    evaluate(ROOT / parser.parse_args().out)
