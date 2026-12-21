import re
import numpy as np
from rdkit import Chem

BONDS = [
    None,
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
]


def template(g, reference):
    """Retain original fragment chemistry, including aromatic [nH]."""
    mask = g.fragment_mask.numpy()
    xyz = g.pos.numpy()
    ref = reference.GetConformer().GetPositions()
    delta = ref.mean(0) - xyz.mean(0)
    distances = np.linalg.norm(xyz[:, None, :] + delta - ref[None, :, :], axis=-1)
    order = distances.argmin(1)
    if len(set(order)) != len(ref) or distances.min(1).max() > 1e-3:
        raise ValueError("Reference SDF and index order mismatch")
    mol = Chem.RWMol(Chem.RenumberAtoms(reference, order.tolist()))
    mol.RemoveAllConformers()
    Chem.RemoveStereochemistry(mol)
    edges = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds()]
    for i, j in edges:
        if not mask[i] or not mask[j]:
            mol.RemoveBond(i, j)
    return mol


def reconstruct(base, g, x, a, b, vocab):
    rw = Chem.RWMol(base)
    mask = g.fragment_mask.numpy()
    ids = np.flatnonzero(mask == 0)
    xyz = g.pos.numpy().copy()
    xyz[ids] = x.numpy()
    for i, k in zip(ids, a.tolist()):
        symbol, charge = re.fullmatch(r"([A-Z][a-z]?)\d+\((-?\d+)\)", vocab[k]).groups()
        atom = Chem.Atom(symbol)
        atom.SetFormalCharge(int(charge))
        rw.ReplaceAtom(int(i), atom)
    pairs = g.edge_index[:, g.linker_bond_mask][:, ::2].T.tolist()
    for (i, j), k in zip(pairs, b.tolist()):
        if k:
            rw.AddBond(i, j, BONDS[k])
    mol = rw.GetMol()
    conf = Chem.Conformer(len(mask))
    for i, pt in enumerate(xyz):
        conf.SetAtomPosition(i, pt.astype(float).tolist())
    mol.AddConformer(conf)
    Chem.SanitizeMol(mol)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("disconnected")
    return mol
