"""Train independent linker domain classifiers."""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
import yaml
from dad.classifier_trainer import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/classifier_w.yaml"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument(
        "--check",
        action="store_true",
        help="Read real inputs and validate without optimizer updates",
    )
    group.add_argument(
        "--xyz-only",
        action="store_true",
        help="Restart XYZ from scratch, freeze Atom/Bond from best.pt and replace run metrics and checkpoints in place",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if (
        min(
            cfg[k]
            for k in ("hidden", "per_domain", "steps", "log", "val", "save", "lr")
        )
        <= 0
        or cfg["workers"] < 0
    ):
        parser.error("Invalid classifier settings")
    train(cfg, args.resume, args.check, args.xyz_only)
