"""Build the CRBN/VHL molecular cohort and group-disjoint splits."""
import csv, collections as co, re, multiprocessing as mp, json, sys, random, hashlib
from pathlib import Path
from rdkit import Chem as C, RDLogger, rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dad.dataset import atoms

RDLogger.DisableLog("rdApp.*")
SRC = ROOT.parent / "protacdb/results/protacdb_raw_components_CRBN_VHL.csv"
OUT = ROOT / "data/protacdb"
SEED = 2023


def flat(m):
    m = C.Mol(m)
    C.RemoveStereochemistry(m)
    return C.MolToSmiles(m)


def parse(s):
    return C.MolFromSmiles(s.replace("[R1]", "[*:1]").replace("[R2]", "[*:2]"))


def check(m, full, plain, row, swap=False):
    w, l, e = row
    if not l:
        return "missing", None
    if [re.findall(r"\[R(\d)\]", q) for q in row] != [["1"], ["1", "2"], ["2"]]:
        return "labels", None
    if swap:
        l = l.replace("[R1]", "[Rx]").replace("[R2]", "[R1]").replace("[Rx]", "[R2]")
    parts = list(map(parse, (w, l, e)))
    if None in parts:
        return "parse", None
    if not parts[1].GetNumHeavyAtoms():
        return "empty", None
    for part, label in zip(parts, (1, 0, 2)):
        if len(C.GetMolFrags(part)) != 1:
            return "disconnected_part", None
        for a in part.GetAtoms():
            a.SetIntProp("_part", label)
    try:
        z = C.molzip(C.CombineMols(C.CombineMols(*parts[:2]), parts[2]))
        C.SanitizeMol(z)
    except Exception:
        return "zip", None
    if flat(z) != plain:
        return "different", None
    match = m.GetSubstructMatch(z, useChirality=False)
    if len(match) != m.GetNumAtoms() or len(set(match)) != len(match):
        return "unmapped", None
    mask = [None] * len(match)
    for a, i in zip(z.GetAtoms(), match):
        mask[i] = a.GetIntProp("_part")
    edges = sorted(
        tuple(sorted((mask[b.GetBeginAtomIdx()], mask[b.GetEndAtomIdx()])))
        for b in m.GetBonds()
        if mask[b.GetBeginAtomIdx()] != mask[b.GetEndAtomIdx()]
    )
    if edges != [(0, 1), (0, 2)]:
        return "edges", None
    return ("exact" if C.MolToSmiles(z) == full else "stereo"), "".join(map(str, mask))


def repair(r):
    w, l, e = [r[k] for k in ("warhead_smiles", "linker_smiles_R", "e3_ligand_smiles")]
    fix = ""
    if "[R1]" in e and "[R2]" not in e:
        e = e.replace("[R1]", "[R2]")
        fix = "e3_label"
    if l and "[R" not in l:
        # Zero-based atom indices of the original linker, from exhaustive attachment matching.
        i, j = {"3848": (15, 12), "4077": (15, 10), "5290": (13, 0)}[r["Compound ID"]]
        rw = C.RWMol(parse(l))
        for idx, k in [(i, 1), (j, 2)]:
            atom = C.Atom(0)
            atom.SetAtomMapNum(k)
            rw.AddBond(idx, rw.AddAtom(atom), C.BondType.SINGLE)
        l = (
            C.MolToSmiles(rw, rootedAtAtom=rw.GetNumAtoms() - 2)
            .replace("[*:1]", "[R1]")
            .replace("[*:2]", "[R2]")
        )
        fix = "linker_labels"
    return (w, l, e), fix


def prepare(pair):
    s, rows = pair
    m = C.MolFromSmiles(s)
    full = C.MolToSmiles(m)
    plain = flat(m)
    meta = dict(
        smiles=s,
        canonical=full,
        compound_ids="|".join(sorted({r["Compound ID"] for r in rows})),
        ligase=rows[0]["E3 ligase"],
        targets="|".join(sorted({r["Target"] for r in rows})),
        source_rows=len(rows),
    )
    bad = set()
    for a in m.GetAtoms():
        try:
            atoms.get_index(a.GetAtomicNum(), a.GetTotalValence(), a.GetFormalCharge())
        except ValueError:
            bad.add(f"{a.GetSymbol()}{a.GetTotalValence()}({a.GetFormalCharge()})")
    if bad:
        return dict(**meta, reason="unsupported", detail="|".join(sorted(bad))), []
    assert len(C.GetMolFrags(m)) == 1
    opts = {}
    cache = {}
    for r in rows:
        parts, fix = repair(r)
        if parts not in cache:
            cache[parts] = check(m, full, plain, parts)
        status, mask = cache[parts]
        if not mask:
            continue
        if fix:
            assert status == "exact"
        w, l, e = parts
        ids = {k: r[k] for k in ("warhead_id", "linker_id", "e3_ligand_id")}
        score = (sum(bool(x) for x in ids.values()), status == "exact")
        if mask not in opts or score > opts[mask][0]:
            opts[mask] = (
                score,
                dict(
                    source_row=r["line"],
                    **ids,
                    warhead_smiles=w,
                    linker_smiles_R=l,
                    e3_ligand_smiles=e,
                    fragment_mask=mask,
                    match=status,
                    repair=fix,
                    warhead_key=flat(parse(w)),
                ),
            )
    if not opts:
        reason = next(iter(cache.values()))[0]
        return (
            dict(
                **meta, reason="double_R2" if reason == "labels" else reason, detail=""
            ),
            [],
        )
    choices = [v for _, v in sorted(opts.values(), key=lambda x: x[0], reverse=True)]
    return (
        dict(
            **meta,
            **choices[0],
            heavy_atoms=m.GetNumHeavyAtoms(),
            mask_count=len(opts),
            structure_key=plain,
        ),
        choices,
    )


def split(rows, alts):
    # Keep every registered decomposition, warhead ID and stereoisomer family together.
    parent = list(range(len(rows)))
    seen = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (r, choices) in enumerate(zip(rows, alts)):
        keys = [("structure", r["structure_key"])]
        for v in choices:
            keys.append(("warhead", v["warhead_key"]))
            if v["warhead_id"]:
                keys.append(("id", v["warhead_id"]))
        for k in keys:
            parent[root(i)] = root(seen.setdefault(k, i))
    groups = co.defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    rng = random.Random(SEED)
    units = list(groups.values())
    goal = len(rows) // 10
    balance = sum(r["ligase"] == "VHL" for r in rows) / 10
    best = float("inf")
    for _ in range(500):
        rng.shuffle(units)
        bins = {"val": [], "test": [], "train": []}
        for unit in units:
            name = next(
                (k for k in ("val", "test") if len(bins[k]) + len(unit) <= goal),
                "train",
            )
            bins[name].extend(unit)
        score = sum(
            1000 * abs(len(bins[k]) - goal)
            + abs(sum(rows[i]["ligase"] == "VHL" for i in bins[k]) - balance)
            for k in ("val", "test")
        )
        if score < best:
            best = score
            chosen = bins
    for name, indices in chosen.items():
        for i in indices:
            rows[i]["split"] = name
            rows[i]["group"] = root(i)
    return len(groups)


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    groups = co.defaultdict(list)
    with SRC.open(encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f), 2):
            r["line"] = i
            groups[r["Smiles"]].append(r)
    with mp.Pool(6) as pool:
        result = pool.map(prepare, groups.items(), 32)
    rows = []
    excluded = []
    alts = []
    for r, choices in result:
        if not choices:
            excluded.append(r)
            continue
        r["mol_id"] = f"P{len(rows):05d}"
        rows.append(r)
        alts.append(choices)
    assert len(set(r["canonical"] for r, _ in result)) == len(result) == 10225
    print(
        len(rows),
        co.Counter(r["reason"] for r in excluded),
        co.Counter(r["repair"] for r in rows),
        flush=True,
    )
    assert len(rows) == 9810 and sum(bool(r["repair"]) for r in rows) == 13
    ng = split(rows, alts)
    extra = [
        dict(mol_id=r["mol_id"], split=r["split"], selected=int(j == 0), **v)
        for r, choices in zip(rows, alts)
        if len(choices) > 1
        for j, v in enumerate(choices)
    ]
    summary = dict(
        seed=SEED,
        rdkit=rdBase.rdkitVersion,
        source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),
        groups=ng,
        selected=len(rows),
        excluded=co.Counter(r["reason"] for r in excluded),
        repairs=co.Counter(r["repair"] for r in rows if r["repair"]),
        masks=co.Counter(r["mask_count"] for r in rows),
        splits={},
    )
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "molecules.csv", rows)
    save(OUT / "excluded.csv", excluded)
    save(OUT / "multiple_masks.csv", extra)
    save(OUT / "repairs.csv", [r for r in rows if r["repair"]])
    for name in ("train", "val", "test"):
        subset = [r for r in rows if r["split"] == name]
        summary["splits"][name] = dict(
            count=len(subset),
            ligase=co.Counter(r["ligase"] for r in subset),
            warheads=len(set(r["warhead_key"] for r in subset)),
        )
        save(OUT / (name + ".csv"), subset)
    text = json.dumps(summary, indent=2)
    print(text)
    (OUT / "summary.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
