import tempfile
import sqlite3
import pickle
from pathlib import Path
import torch
from rdkit import Chem
from torch_geometric.data import Data


import hashlib
from torch.nn import functional as F
from .linkernet import FeaturizeAtom, BuildCompleteGraph
from . import ROOT

atoms = FeaturizeAtom("zinc")
graph = BuildCompleteGraph()


def encode(row):
    mol = row["mol"]
    mask = torch.as_tensor(row["fragment_mask"]).long().reshape(-1)
    xyz = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float)
    xyz -= (xyz[mask == 1].mean(0) + xyz[mask == 2].mean(0)) / 2
    types = [
        atoms.get_index(a.GetAtomicNum(), a.GetTotalValence(), a.GetFormalCharge())
        for a in mol.GetAtoms()
    ]
    edges, bonds = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges.extend([(i, j), (j, i)])
        bonds.extend([4 if b.GetIsAromatic() else int(b.GetBondType())] * 2)
    return graph(
        Data(
            pos=xyz,
            fragment_mask=mask,
            atom_type=torch.tensor(types),
            atom_feat=F.one_hot((mask == 0).long(), 2).float(),
            bond_index=torch.tensor(edges).T.contiguous(),
            bond_type=torch.tensor(bonds),
        )
    )


class Cached:
    def __init__(self, path):
        self.path = path
        self.db = None
        with sqlite3.connect(path) as db:
            self.size = db.execute("select count(*) from samples").fetchone()[0]

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        if self.db is None:
            self.db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        blob = self.db.execute(
            "select payload from samples where id=?", (i,)
        ).fetchone()[0]
        fields = pickle.loads(blob)
        return Data(**{k: torch.from_numpy(v) for k, v in fields.items()})


def cached(path, rows, encode, expected):
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            tmp = Path(temp.name)
        db = sqlite3.connect(tmp)
        try:
            db.execute("create table samples(id integer primary key, payload blob)")
            for i, row in enumerate(rows):
                g = encode(row)
                fields = {
                    k: v.numpy()
                    for k, v in g
                    if k not in ("bond_index", "bond_type", "inner_edge_mask")
                }
                db.execute(
                    "insert into samples values (?,?)",
                    (i, pickle.dumps(fields, protocol=5)),
                )
                if i % 10000 == 0:
                    print(path.name, i, flush=True)
            if i + 1 != expected:
                raise ValueError((path, i + 1, expected))
            db.commit()
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        finally:
            db.close()
        tmp.replace(path)
    dataset = Cached(path)
    if len(dataset) != expected:
        raise ValueError("Unexpected cache length")
    return dataset


def fingerprint(path):
    info = path.stat()
    return hashlib.sha256(
        str((path.resolve(), info.st_size, info.st_mtime_ns)).encode()
    ).hexdigest()[:12]


def load_data(path, limit=0, cache=None, splits=("train", "val")):
    cache = cache or ROOT / "data/cache"
    cache.mkdir(parents=True, exist_ok=True)
    key = fingerprint(path)
    data = {}
    index = None
    for split in splits:
        dest = cache / f"{split}_{limit}_{key}.sqlite"
        if dest.exists():
            data[split] = Cached(dest)
            continue
        if index is None:
            with path.open("rb") as f:
                index = pickle.load(f)
        rows = index[split][: limit or None]
        if not rows:
            raise ValueError(split)
        data[split] = cached(dest, rows, encode, len(rows))
    return data


def zinc_cache(split):
    """Resolve the full ZINC cache built by pretrain.py --cache-only."""
    index = ROOT / "data/processed/index_full.pkl"
    path = ROOT / "data/cache" / f"{split}_0_{fingerprint(index)}.sqlite"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python scripts/pretrain.py --cache-only")
    return Cached(path)
