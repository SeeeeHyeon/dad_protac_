import csv, hashlib, math
import torch, yaml
from tensorboardX import SummaryWriter
from . import ROOT
from .classifier_w import ClassifierW, NAMES, T
from .classifier_trainer import loader, save
from .domain_dataset import protac
from .psi import CorrectionPsi


def batches(size, cfg, start, end):
    for step in range(start + 1, end + 1):
        rng = torch.Generator().manual_seed(cfg["seed"] + step)
        yield torch.randint(size, (cfg["batch"],), generator=rng).tolist()


def measure(target, pred, objective):
    loss = (target - pred).square()
    stats = {"mse": loss.mean().item()}
    for i, name in enumerate(NAMES):
        l = loss[:, i]
        ratio = pred[:, i].exp() if objective == "log_ratio" else pred[:, i]
        stats[name + "_zero_fraction"] = (ratio == 0).double().mean().item()
        stats[name + "_inf_fraction"] = (~ratio.isfinite()).double().mean().item()
        stats[name + "_mse"] = l.mean().item()
        stats[name + "_top1_share"] = (
            l.topk(math.ceil(len(l) * 0.01)).values.sum() / l.sum().clamp_min(1e-300)
        ).item()
        for k, v in [("target", target[:, i]), ("pred", pred[:, i])]:
            for q, label in [(0.5, "median"), (0.99, "p99"), (1.0, "max")]:
                stats[f"{name}_{k}_{label}"] = v.quantile(q).item()
    return stats


def compute(g, w, psi, rng, device):
    g = g.to(device)
    t = torch.randint(1, T + 1, (g.num_graphs,), generator=rng, device=device)
    with torch.no_grad():
        inputs = w.perturb_inputs(g, t, rng)
        # W=sigmoid(logit), so (1-W)/W=exp(-logit) without sigmoid cancellation.
        target = -w(*inputs).double()
        if psi.objective == "ratio":
            target = target.exp()
    pred = psi.regression(*inputs).double()
    if not (torch.isfinite((target - pred).square()).all()):
        print(
            "target max",
            target.amax(0),
            "pred min/max",
            pred.amin(0),
            pred.amax(0),
            "seed",
            rng.initial_seed(),
        )
        raise FloatingPointError("Invalid ratio, prediction or loss")
    return t, target, pred


def train(cfg, until=None, resume=False):
    end = cfg["steps"] if until is None else until
    if not 0 < end <= cfg["steps"]:
        raise ValueError("Invalid stopping step")
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    path = ROOT / cfg["classifier"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    state = torch.load(path, map_location="cpu")
    w = ClassifierW(state["config"]["hidden"])
    w.load_state_dict(state["model"])
    w.requires_grad_(False).eval().to(device)
    psi = (
        CorrectionPsi(cfg["hidden"], cfg.get("objective", "ratio")).double().to(device)
    )
    opt = torch.optim.Adam(psi.parameters(), lr=cfg["lr"])
    data = [protac(ROOT / state["config"]["protac"], s) for s in ("train", "val")]
    if [d.path.name for d in data] != state["data"][1::2]:
        raise ValueError("Classifier data mismatch")
    print("Frozen W step", state["step"], "device", device, "stop", end, flush=True)
    out = ROOT / cfg["out"]
    ck = out / "checkpoints"
    start, best = 0, math.inf
    if resume:
        last = torch.load(ck / "last.pt", map_location="cpu")
        if last["config"] != cfg or last["w_sha256"] != digest:
            raise ValueError("Classifier or config changed")
        psi.load_state_dict(last["model"])
        opt.load_state_dict(last["optimizer"])
        start, best = last["step"], last["best"]
        if end <= start:
            raise ValueError("Stop step already reached")
        for f in out.glob("*_metrics.csv"):
            lines = f.read_text().splitlines(True)
            f.write_text(
                "".join(
                    lines[:1]
                    + [line for line in lines[1:] if int(line.split(",")[0]) <= start]
                )
            )
    else:
        ck.mkdir(parents=True, exist_ok=False)
        (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    writer = SummaryWriter(
        str(out / "tensorboard"), purge_step=start + 1 if resume else None
    )

    def log(kind, row, interval=""):
        fields = dict(step=step, **row)
        if interval:
            fields["interval"] = interval
        with (out / f"{kind}_metrics.csv").open("a", newline="") as f:
            csvout = csv.DictWriter(f, fieldnames=fields)
            if not f.tell():
                csvout.writeheader()
            csvout.writerow(fields)
        for k, v in row.items():
            if k.endswith("mse") or k.endswith("_grad_max"):
                writer.add_scalar(
                    "/".join(filter(None, [kind, interval, k + "_log10"])),
                    math.log10(max(v, 1e-300)),
                    step,
                )
            if abs(v) > torch.finfo(torch.float32).max:
                continue
            writer.add_scalar("/".join(filter(None, [kind, interval, k])), v, step)
        if not interval:
            print(
                step, kind, "MSE", *[f"{row[k+'_mse']:.5g}" for k in NAMES], flush=True
            )

    @torch.no_grad()
    def validate():
        psi.eval()
        rng = torch.Generator(device=device).manual_seed(cfg["seed"] + 10000000)
        rows = [
            compute(g, w, psi, rng, device)
            for g in loader(data[1], batch_size=cfg["batch"])
        ]
        t, y, p = [torch.cat(z).cpu() for z in zip(*rows)]
        stats = measure(y, p, psi.objective)
        log("val", stats)
        for lo in range(0, T, 100):
            m = (t > lo) & (t <= lo + 100)
            log("timestep", measure(y[m], p[m], psi.objective), f"t{lo+1}_{lo+100}")
        psi.train()
        return stats["mse"]

    step = start
    history = []
    try:
        if not resume:
            validate()
        stream = loader(
            data[0],
            batch_sampler=batches(len(data[0]), cfg, start, end),
            num_workers=cfg["workers"],
        )
        for step, g in enumerate(stream, start + 1):
            rng = torch.Generator(device=device).manual_seed(
                cfg["seed"] + 1000000 + step
            )
            opt.zero_grad(set_to_none=True)
            t, y, p = compute(g, w, psi, rng, device)
            (p - y).square().mean(0).sum().backward()
            norms = torch.stack(
                [
                    torch.stack(
                        [v.grad.double().norm() for v in getattr(psi, k).parameters()]
                    ).norm()
                    for k in NAMES
                ]
            )
            if not torch.isfinite(norms).all():
                raise FloatingPointError(f"Nonfinite gradients at {step}")
            opt.step()
            history.append((y, p.detach(), norms))
            if step % cfg["log"] == 0 or step == end:
                ys, ps, gs = zip(*history)
                stats = measure(torch.cat(ys).cpu(), torch.cat(ps).cpu(), psi.objective)
                grad = torch.stack(gs).cpu()
                for i, name in enumerate(NAMES):
                    stats[name + "_grad_median"] = grad[:, i].median().item()
                    stats[name + "_grad_max"] = grad[:, i].max().item()
                log("train", stats)
                history.clear()
            if step % cfg["val"] == 0 or step == end:
                error = validate()
                improved = error < best
                best = min(error, best)
                result = dict(
                    step=step,
                    best=best,
                    config=cfg,
                    w_sha256=digest,
                    w_step=state["step"],
                    model=psi.state_dict(),
                    optimizer=opt.state_dict(),
                )
                if improved:
                    save(ck / "best.pt", result)
                save(ck / "last.pt", result)
                writer.flush()
    finally:
        writer.close()
