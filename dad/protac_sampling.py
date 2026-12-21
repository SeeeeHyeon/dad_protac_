"""Matched PROTAC draws with one private denoiser per GPU."""
import csv, hashlib, random, time, math
import torch, yaml
from rdkit import Chem
from . import ROOT
from .dataset import atoms, encode
from .denoiser import Denoiser
from .psi import CorrectionPsi
from .correction import corrected_scores
from .optimized_egnn import optimize
from .sampling import coefficients, sample_case


class Guided:
    def __init__(self, model, psi, strengths):
        self.model, self.psi, self.strengths = model, psi, strengths

    def scores(self, g, x, a, b, t):
        sx, sa, sb = corrected_scores(
            self.model, self.psi, g, x, a, b, t, self.strengths
        )
        # The coordinate trajectory is FP32. Categorical posterior uses FP64.
        return sx.to(x.dtype), sa, sb


def networks(cfg, device):
    state = torch.load(ROOT / cfg["pretrained"], map_location="cpu")
    if list(state["vocab"]) != list(atoms.dataset_info["atom_types"]) or state[
        "bonds"
    ] != ["none", "single", "double", "triple", "aromatic"]:
        raise ValueError("Incompatible vocabulary")
    model = Denoiser()
    model.load_state_dict(state["model"])
    model.requires_grad_(False).eval().to(device)
    if cfg["optimized"]:
        optimize(model)
    state = torch.load(ROOT / cfg["correction"], map_location="cpu")
    c = state["config"]
    psi = CorrectionPsi(c["hidden"], c["objective"]).double()
    psi.load_state_dict(state["model"])
    if psi.objective != "log_ratio" or not torch.equal(psi.keep, model.keep.cpu().double()):
        raise ValueError("Correction objective or noise schedule mismatch")
    return model, psi.requires_grad_(False).eval().to(device)


def source(cfg):
    return ROOT / "data/protacdb/conformers" / (cfg["split"] + ".sdf")


def inputs(cfg):
    if (
        cfg["split"] not in ("val", "test")
        or min(cfg[k] for k in ("cases", "samples_per_case", "batch_size", "start_t"))
        < 1
    ):
        raise ValueError("Invalid split or sample size")
    if not cfg["experiments"] or any(
        not k.isidentifier() or len(v) != 3 or not all(math.isfinite(x) for x in v)
        for k, v in cfg["experiments"].items()
    ):
        raise ValueError("Expected named strength triples")
    refs = Chem.SDMolSupplier(str(source(cfg)), removeHs=False)
    indices = random.Random(cfg["seed"]).sample(range(len(refs)), cfg["cases"])
    rows = []
    for i in indices:
        mol = refs[i]
        if mol is None or mol.GetProp("split") != cfg["split"]:
            raise ValueError(i)
        mask = mol.GetProp("fragment_mask")
        if len(mask) != mol.GetNumAtoms() or set(mask) != set("012"):
            raise ValueError(i)
        rows.append(
            dict(
                case=i,
                mol_id=mol.GetProp("_Name"),
                atoms=len(mask),
                linker=mask.count("0"),
                seed=cfg["seed"] + i,
            )
        )
    return rows


def graph(mol):
    return encode(
        dict(mol=mol, fragment_mask=list(map(int, mol.GetProp("fragment_mask"))))
    )


def manifest(cfg):
    paths = [source(cfg), ROOT / cfg["pretrained"], ROOT / cfg["correction"]]
    return dict(
        cfg,
        version=1,
        sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
    )


def prepare(cfg, resume):
    out = ROOT / cfg["out"]
    rows = inputs(cfg)
    meta = manifest(cfg)
    if resume:
        if yaml.safe_load((out / "config.yaml").read_text()) != meta:
            raise ValueError("Sampling configuration, SDF or weights changed")
        with (out / "cases.csv").open() as f:
            if list(csv.DictReader(f)) != [
                {k: str(v) for k, v in r.items()} for r in rows
            ]:
                raise ValueError("Case selection changed")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
        with (out / "cases.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for name in cfg["experiments"]:
        (out / "samples" / name).mkdir(exist_ok=True, parents=True)
    return rows


def sample_path(cfg, row, name):
    return ROOT / cfg["out"] / "samples" / name / f"case_{row['case']:04d}.pt"


def read_result(cfg, row, name):
    d = torch.load(sample_path(cfg, row, name), map_location="cpu")
    n, l = cfg["samples_per_case"], row["linker"]
    pairs = l * (row["atoms"] - l) + l * (l - 1) // 2
    if (
        d["case"] != row
        or d["experiment"] != name
        or d["x"].shape != (n, l, 3)
        or d["a"].shape != (n, l)
        or d["b"].shape != (n, pairs)
        or not torch.isfinite(d["x"]).all()
        or not (0 <= d["a"].min() and d["a"].max() < 14)
        or not (0 <= d["b"].min() and d["b"].max() < 5)
    ):
        raise ValueError(f"Unexpected output for {name} {row}")
    return d


def distribute(cfg, rows, world):
    jobs = [[] for _ in range(world)]
    cost = [0] * world
    for row in sorted(rows, key=lambda r: -r["atoms"]):
        pending = []
        for name in cfg["experiments"]:
            if sample_path(cfg, row, name).exists():
                read_result(cfg, row, name)
            else:
                pending.append(name)
        if pending:
            j = cost.index(min(cost))
            jobs[j].append((row, pending))
            cost[j] += len(pending) * row["atoms"] ** 2
    return [group for group in jobs if group]


def worker(rank, cfg, jobs):
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    device = torch.device("cuda", rank)
    model, psi = networks(cfg, device)
    refs = Chem.SDMolSupplier(str(source(cfg)), removeHs=False)
    steps = coefficients(model.keep, cfg["start_t"])
    options = dict(
        samples=cfg["samples_per_case"], batch=cfg["batch_size"], seed=cfg["seed"]
    )
    total = sum(len(names) for _, names in jobs[rank])
    start = time.monotonic()
    count = 0
    for row, names in jobs[rank]:
        g = graph(refs[row["case"]])
        for name in names:
            guided = Guided(model, psi, cfg["experiments"][name])
            # sample_case resets the generator to seed+case for each condition.
            d = sample_case(guided, g, row["case"], options, steps, device)
            path = sample_path(cfg, row, name)
            tmp = path.with_suffix(".tmp")
            torch.save(dict(case=row, experiment=name, **d), tmp)
            tmp.replace(path)
            count += 1
            print(
                f"GPU {rank} {count}/{total} | {row['mol_id']} {name} | elapsed {(time.monotonic()-start)/60:.1f} min",
                flush=True,
            )
