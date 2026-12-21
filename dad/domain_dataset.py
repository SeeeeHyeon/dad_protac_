"""Linker-only inputs for W. Read committed conformers without touching the exporter."""
import csv, hashlib, io, json, sqlite3
from contextlib import closing
import torch
from rdkit import Chem
from torch_geometric.data import Data
from . import ROOT
from .dataset import cached, encode, load_data


def linker(g):
    m = g.fragment_mask == 0
    b = g.edge_type[g.linker_bond_mask]
    if not torch.equal(b[::2], b[1::2]) or not b.numel() or not m.any():
        raise ValueError("Invalid linker graph")
    return Data(pos=g.pos[m], atom=g.atom_type[m], bond=b[::2].clone())


def from_sdf(row):
    key, text, mask = row
    mol = next(Chem.ForwardSDMolSupplier(io.BytesIO(text.encode()), removeHs=False))
    if (
        mol is None
        or mol.GetProp("_Name") != key
        or mol.GetProp("fragment_mask") != mask
        or len(mask) != mol.GetNumAtoms()
        or set(mask) != set("012")
    ):
        raise ValueError(key)
    g = linker(encode(dict(mol=mol, fragment_mask=list(map(int, mask)))))
    if not torch.isfinite(g.pos).all():
        raise ValueError(key)
    return g


def protac(base, split):
    raw = (base / f"{split}.csv").read_bytes()
    masks = {
        r["mol_id"]: r["fragment_mask"]
        for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    }
    path = base / "conformers/progress.sqlite"
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        manifest = json.loads(db.execute("select manifest from metadata").fetchone()[0])
        if manifest["sha256"][split] != hashlib.sha256(raw).hexdigest():
            raise ValueError("Conformer inputs changed")
        records = db.execute(
            "select id,sdf from results where split=? order by id", (split,)
        ).fetchall()
    if {k for k, _ in records} != set(masks):
        raise ValueError(f"Incomplete {split} conformers")
    rows = [(k, s, masks[k]) for k, s in records if s]
    digest = hashlib.sha256(b"linker-v1" + raw)
    for k, s, _ in rows:
        digest.update(s.encode())
    dest = ROOT / "data/cache" / f"protac_{split}_{digest.hexdigest()[:12]}.sqlite"
    print(
        split,
        len(rows),
        "usable PROTACs, excluded",
        len(records) - len(rows),
        flush=True,
    )
    return cached(dest, rows, from_sdf, len(rows))


class Domains:
    def __init__(self, zinc, target):
        self.zinc, self.target = zinc, target

    def __len__(self):
        return len(self.zinc) + len(self.target)

    def __getitem__(self, i):
        if i < len(self.zinc):
            return linker(self.zinc[i])
        return self.target[i - len(self.zinc)]


def datasets(cfg):
    zinc = load_data(ROOT / cfg["index"])
    return {s: Domains(z, protac(ROOT / cfg["protac"], s)) for s, z in zinc.items()}
