"""Compare raw and log pilots on identical noisy PROTAC validation inputs."""
import sys, hashlib, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
from dad.psi_trainer import ClassifierW, CorrectionPsi, protac, loader, T, NAMES
import torch


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    models = []
    paths = [ROOT / "runs" / k for k in ("psi_001", "psi_log_001")]
    for path in paths:
        ck = torch.load(path / "checkpoints/last.pt", map_location="cpu")
        cfg = ck["config"]
        key = (cfg["seed"], cfg["batch"], ck["step"], ck["w_sha256"])
        if models:
            assert previous == key
        previous = key
        model = CorrectionPsi(cfg["hidden"], cfg.get("objective", "ratio")).double()
        model.load_state_dict(ck["model"])
        models.append(model.to(device).eval().requires_grad_(False))
    wpath = ROOT / cfg["classifier"]
    assert hashlib.sha256(wpath.read_bytes()).hexdigest() == ck["w_sha256"]
    state = torch.load(wpath, map_location="cpu")
    w = ClassifierW(state["config"]["hidden"])
    w.load_state_dict(state["model"])
    w.to(device).eval().requires_grad_(False)
    ds = protac(ROOT / state["config"]["protac"], "val")
    assert ds.path.name == state["data"][-1]
    rng = torch.Generator(device=device).manual_seed(cfg["seed"] + 10000000)
    batches = []
    for g in loader(ds, batch_size=cfg["batch"]):
        t = torch.randint(1, T + 1, (g.num_graphs,), generator=rng, device=device)
        inputs = w.perturb_inputs(g.to(device), t, rng)
        batches.append(
            torch.stack([-w(*inputs).double(), *[m(*inputs) for m in models]]).cpu()
        )
        x = inputs[0].requires_grad_()
        grad = torch.autograd.grad(models[1].log_ratio(x, *inputs[1:])[:, 0].sum(), x)[
            0
        ]
        assert torch.isfinite(grad).all()
    truth, *preds = torch.cat(batches, dim=1)
    rows = []
    for m, p in zip(models, preds):
        for i, name in enumerate(NAMES):
            y = truth[:, i].exp()
            v = p[:, i]
            err = (v - y).abs()
            row = dict(
                objective=m.objective,
                head=name,
                n=len(v),
                target_median=y.quantile(0.5).item(),
                pred_median=v.quantile(0.5).item(),
                zeros=(v == 0).sum().item(),
                mae_median=err.quantile(0.5).item(),
                within_factor_two=((v >= y / 2) & (v <= y * 2)).double().mean().item(),
                raw_mse=err.square().mean().item(),
                max_pred=v.max().item(),
                max_target=y.max().item(),
            )
            rows.append(row)
            print(row)
    with (paths[1] / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
