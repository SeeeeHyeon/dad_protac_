import re
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import QED
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Contrib.SA_Score import sascorer

TAUTOMERS = rdMolStandardize.TautomerEnumerator()


def canonical(mol):
    clean = Chem.RemoveHs(mol)
    Chem.RemoveStereochemistry(clean)
    return Chem.MolToSmiles(clean)


@lru_cache(maxsize=50000)
def standardize(smiles):
    mol = Chem.MolFromSmiles(re.sub(r"[0-9]+\*", "*", smiles))
    if mol is None:
        raise ValueError("invalid linker")
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(TAUTOMERS.Canonicalize(mol))


def linker_key(mol, mask):
    cuts = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (mask[i] == 0) != (mask[j] == 0):
            cuts.append(bond.GetIdx())
    if len(cuts) != 2:
        raise ValueError("attachment count")
    parts = Chem.FragmentOnBonds(mol, cuts)
    mapping = []
    fragments = Chem.GetMolFrags(parts, asMols=True, fragsMolAtomMapping=mapping)
    targets = {i for i, k in enumerate(mask) if k == 0}
    for part, ids in zip(fragments, mapping):
        if targets.issubset(ids) and len(ids) == len(targets) + 2:
            return standardize(Chem.MolToSmiles(part))
    raise ValueError("fragmented linker")


@lru_cache(maxsize=50000)
def properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid canonical molecule")
    return QED.qed(mol), sascorer.calculateScore(mol)


def summarize(groups, samples):
    valid = sum(len(rows) for rows in groups)

    def avg(key):
        return (
            sum(row[key] for rows in groups for row in rows) / valid if valid else None
        )

    unique = sum(len({(r["smiles"], r["linker"]) for r in rows}) for rows in groups)
    recovered = sum(any(r["recovered"] for r in rows) for rows in groups)
    return dict(
        cases=len(groups),
        attempts=len(groups) * samples,
        valid_count=valid,
        Valid=100 * valid / (len(groups) * samples),
        Unique=100 * unique / valid if valid else None,
        Novel=100 * avg("novel") if valid else None,
        Rec=100 * recovered / len(groups),
        QED=avg("qed"),
        SA=avg("sa"),
    )
