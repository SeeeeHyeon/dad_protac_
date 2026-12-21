"""Run the first 1,000 updates with --until 1000. Resume with --resume."""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
import yaml
from dad.psi_trainer import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/psi.yaml")
    p.add_argument("--until", type=int, help="Stop after this absolute optimizer step")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    train(cfg, args.until, args.resume)
