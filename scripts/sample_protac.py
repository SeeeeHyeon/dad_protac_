import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
import torch, yaml
from dad.protac_sampling import prepare, distribute, worker

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/sample_protac.yaml")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    world = min(2, torch.cuda.device_count())
    if not world:
        raise RuntimeError("CUDA required")
    jobs = distribute(cfg, prepare(cfg, args.resume), world)
    if jobs:
        torch.multiprocessing.spawn(worker, args=(cfg, jobs), nprocs=len(jobs))
    print("Sampling complete", cfg["out"])
