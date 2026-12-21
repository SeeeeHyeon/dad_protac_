"""Launch one independent worker per visible CUDA device."""
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
import torch, yaml
from dad.dataset import Cached, load_data, atoms
from dad.denoiser import Denoiser
from dad.sampling import identity, coefficients, sample_case


def worker(rank, world, cache, cfg):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.set_num_threads(2)
    ds = Cached(cache)
    state = torch.load(cfg["checkpoint"], map_location="cpu")
    if (
        state["fingerprint"] != cfg["index_key"]
        or list(state["vocab"]) != list(atoms.dataset_info["atom_types"])
        or state["bonds"] != ["none", "single", "double", "triple", "aromatic"]
    ):
        raise ValueError("Checkpoint dataset or vocabulary mismatch")
    model = Denoiser()
    model.load_state_dict(state["model"])
    model.to(device).eval()
    steps = coefficients(model.keep, cfg["start_t"])
    for i in range(rank, cfg["cases"], world):
        path = Path(cfg["out"]) / "samples" / f"case_{i:04d}.pt"
        if path.exists():
            continue
        start = time.monotonic()
        result = sample_case(model, ds[i], i, cfg, steps, device)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(case=i, **result), tmp)
        tmp.replace(path)
        print(
            f'GPU {rank} | case {i:04d} | {cfg["samples"]} samples | {time.monotonic()-start:.1f}s',
            flush=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/sample_zinc.yaml")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    for key in ("index", "checkpoint", "out"):
        cfg[key] = str((ROOT / cfg[key]).resolve())
    cfg = identity(cfg)
    if min(cfg["batch"], cfg["cases"], cfg["samples"]) < 1:
        p.error("Counts must be positive")
    out = Path(cfg["out"])
    manifest = out / "config.yaml"
    if args.resume:
        if not manifest.exists() or yaml.safe_load(manifest.read_text()) != cfg:
            p.error("Resume requires matching run config, dataset and checkpoint")
    elif out.exists():
        p.error("Use --resume or a new output directory")
    world = torch.cuda.device_count()
    if not world:
        p.error("CUDA required")
    ds = load_data(Path(cfg["index"]), splits=("test",))["test"]
    if cfg["cases"] != len(ds):
        p.error("Expected full test split")
    (out / "samples").mkdir(parents=True, exist_ok=True)
    if not args.resume:
        manifest.write_text(yaml.safe_dump(cfg))
    print(
        f'{world} GPUs | {len(ds)} cases | {cfg["samples"]} samples per case',
        flush=True,
    )
    torch.multiprocessing.spawn(worker, args=(world, ds.path, cfg), nprocs=world)


if __name__ == "__main__":
    main()
