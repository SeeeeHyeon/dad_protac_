import os
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
import yaml


def options():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/pretrain_zinc.yaml"
    )
    parser.add_argument(
        "--local_rank", "--local-rank", type=int, help=argparse.SUPPRESS
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    cfg = parser.parse_known_args()[0].config
    parser.add_argument("-h", "--help", action="help")
    defaults = yaml.safe_load(cfg.read_text())
    for key, value in defaults.items():
        if key != "betas":
            parser.add_argument("--" + key, type=type(value), default=value)
    parser.set_defaults(betas=defaults["betas"])
    a = parser.parse_args()
    for key in ["index", "out"]:
        setattr(a, key, ROOT / getattr(a, key))
    if (
        min(a.batch, a.epochs, a.val, a.log, a.diagnostic, a.save, a.patience) <= 0
        or min(a.limit, a.steps, a.workers) < 0
    ):
        parser.error("Invalid batch size, interval or count")
    return a


if __name__ == "__main__":
    args = options()
    if args.cache_only:
        if int(os.environ.get("RANK", 0)) != 0:
            sys.exit(0)
        from dad.dataset import load_data

        print({s: len(ds) for s, ds in load_data(args.index, args.limit).items()})
    else:
        from dad.trainer import train

        train(args)
