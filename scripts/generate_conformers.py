"""Build one reference conformer per PROTAC using the LinkerNet preprocessing routine."""
import argparse
import multiprocessing as mp
import signal
from functools import partial
import csv
import fcntl
import hashlib
import io
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
from dad.linkernet import set_rdmol_positions
from rdkit.Chem import AllChem
import numpy as np
import yaml
from rdkit import Chem, rdBase
from tqdm import tqdm

SPLITS = ("train", "val", "test")
PROPS = (
    "mol_id",
    "compound_ids",
    "smiles",
    "fragment_mask",
    "warhead_smiles",
    "linker_smiles_R",
    "e3_ligand_smiles",
    "ligase",
    "split",
)


def inputs(cfg):
    path = ROOT / cfg["input_dir"]
    hashes = {}
    rows = []
    ids = set()
    for split in SPLITS:
        data = (path / f"{split}.csv").read_bytes()
        hashes[split] = hashlib.sha256(data).hexdigest()
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        if not set(PROPS).issubset(reader.fieldnames or []):
            raise ValueError(f"Invalid columns in {split}.csv")
        for row in reader:
            key = row["mol_id"]
            if not key or key in ids or row["split"] != split:
                raise ValueError(f"Invalid split or duplicate ID: {key}")
            ids.add(key)
            rows.append(row)
    # Worker topology is independent of the molecular protocol.
    protocol = {
        k: v for k, v in cfg.items() if k not in ("num_workers", "threads_per_worker")
    }
    return rows, dict(config=protocol, sha256=hashes, rdkit=rdBase.rdkitVersion)


def molecule(row):
    mol = Chem.MolFromSmiles(row["smiles"])
    mask = row["fragment_mask"]
    if mol is None or len(mask) != mol.GetNumAtoms() or set(mask) != set("012"):
        raise ValueError("Invalid molecule or fragment mask")
    # LinkerNet adds and removes H before returning coordinates by index.
    tagged = Chem.Mol(mol)
    for atom in tagged.GetAtoms():
        atom.SetIntProp("_originalIndex", atom.GetIdx())
    restored = Chem.RemoveHs(Chem.AddHs(tagged))
    if [a.GetIntProp("_originalIndex") for a in restored.GetAtoms()] != list(
        range(len(mask))
    ):
        raise ValueError("Hydrogen handling changes atom ordering")
    return mol


def record(row, cfg):
    mol = molecule(row)
    # LinkerNet utils/data.py hardcodes numThreads=0 in both calls.
    # Keep its protocol and ordering, but bound each process's RDKit pool.
    threads = cfg["threads_per_worker"]
    work = Chem.AddHs(mol)
    ids = AllChem.EmbedMultipleConfs(
        work,
        numConfs=cfg["num_confs"],
        numThreads=threads,
        randomSeed=cfg["random_seed"],
    )
    if not len(ids):
        raise ValueError("No conformer embedded")
    results = AllChem.MMFFOptimizeMoleculeConfs(
        work, maxIters=cfg["max_iters"], numThreads=threads, mmffVariant="MMFF94"
    )
    candidates = [
        (energy, i)
        for i, (status, energy) in enumerate(results)
        if status == 0 and np.isfinite(energy)
    ]
    if not candidates:
        raise ValueError("No converged MMFF94 conformer")
    _, best = min(candidates)
    selected = Chem.RemoveHs(work)
    pos = selected.GetConformers()[best].GetPositions()
    if pos.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(pos).all():
        raise ValueError("Invalid coordinates")
    mol = set_rdmol_positions(mol, pos)
    mol.SetProp("_Name", row["mol_id"])
    for key in PROPS:
        mol.SetProp(key, row[key])
    stream = io.StringIO()
    with Chem.SDWriter(stream) as writer:
        writer.SetProps(list(PROPS))
        writer.write(mol)
    text = stream.getvalue()
    saved = next(Chem.ForwardSDMolSupplier(io.BytesIO(text.encode()), removeHs=False))
    if saved is None or not saved.GetConformer().Is3D():
        raise ValueError("Invalid SDF output")
    if any(saved.GetProp(k) != row[k] for k in PROPS):
        raise ValueError("SDF metadata changed")
    if not np.allclose(saved.GetConformer().GetPositions(), pos, rtol=0, atol=0.0001):
        raise ValueError("SDF coordinate mismatch")
    return text


def init_worker():
    # The parent terminates the pool and exports committed rows on Ctrl+C.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def process_row(row, cfg):
    try:
        return row["mol_id"], row["split"], record(row, cfg), ""
    except (ValueError, RuntimeError, OverflowError) as exc:
        return row["mol_id"], row["split"], None, f"{type(exc).__name__}: {exc}"


def export(db, out, manifest, total):
    summary = dict(**manifest, total=total, processed=0, splits={})
    with (out / "status.csv.tmp").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mol_id", "split", "success", "error"])
        for split in SPLITS:
            counts = {"success": 0, "failed": 0}
            with (out / f"{split}.sdf.tmp").open("w") as sdf:
                for key, text, error in db.execute(
                    "SELECT id,sdf,error FROM results WHERE split=? ORDER BY id",
                    (split,),
                ):
                    writer.writerow([key, split, int(bool(text)), error])
                    if text:
                        sdf.write(text)
                    counts["success" if text else "failed"] += 1
                    summary["processed"] += 1
            summary["splits"][split] = counts
    summary["complete"] = summary["processed"] == total
    (out / "summary.json.tmp").write_text(json.dumps(summary, indent=2) + "\n")
    for name in [*(f"{s}.sdf" for s in SPLITS), "status.csv", "summary.json"]:
        (out / (name + ".tmp")).replace(out / name)
    print(json.dumps(summary["splits"]), flush=True)


def generate(cfg, resume=False):
    rows, manifest = inputs(cfg)
    out = ROOT / cfg["output_dir"]
    state = out / "progress.sqlite"
    if resume and not state.is_file():
        raise FileNotFoundError("No progress.sqlite to resume")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and any(p.name != ".lock" for p in out.iterdir()):
            raise FileExistsError(
                "Output already exists. Use --resume or a separate output directory."
            )
        with closing(sqlite3.connect(state)) as db:
            if not resume:
                with db:
                    db.execute("CREATE TABLE metadata (manifest TEXT)")
                    db.execute(
                        "INSERT INTO metadata VALUES (?)", (json.dumps(manifest),)
                    )
                    db.execute(
                        "CREATE TABLE results (id TEXT PRIMARY KEY, split TEXT, sdf TEXT, error TEXT)"
                    )
            if (
                json.loads(db.execute("SELECT manifest FROM metadata").fetchone()[0])
                != manifest
            ):
                raise ValueError("Input CSV, settings or RDKit version changed")
            done = {r[0] for r in db.execute("SELECT id FROM results")}
            pending = [r for r in rows if r["mol_id"] not in done]
            workers = cfg["num_workers"]
            threads = cfg["threads_per_worker"]
            print(
                f"Committed {len(done)} | pending {len(pending)} | {workers} workers x {threads} threads",
                flush=True,
            )
            try:
                if not pending:
                    return
                with mp.get_context("spawn").Pool(
                    workers, initializer=init_worker
                ) as pool:
                    completed = pool.imap_unordered(
                        partial(process_row, cfg=cfg), pending, chunksize=1
                    )
                    for result in tqdm(
                        completed, initial=len(done), total=len(rows), unit="mol"
                    ):
                        with db:
                            db.execute("INSERT INTO results VALUES (?,?,?,?)", result)
                        if result[3]:
                            tqdm.write(f"{result[0]} | {result[3]}")
            finally:
                export(db, out, manifest, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/conformer_protac.yaml"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    if (
        min(
            settings[k]
            for k in ("num_confs", "max_iters", "num_workers", "threads_per_worker")
        )
        < 1
    ):
        parser.error("Counts and thread limits must be positive")
    generate(settings, args.resume)
