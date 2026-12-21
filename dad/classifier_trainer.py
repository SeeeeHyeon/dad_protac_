import csv, math
import torch
import yaml
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score
from tensorboardX import SummaryWriter
from . import ROOT
from .classifier_w import ClassifierW, NAMES, T
from .domain_dataset import datasets


def batches(ds, cfg, start):
    # Step-local seeds make prefetch independent of checkpoint boundaries.
    n = cfg["per_domain"]
    z = len(ds.zinc)
    for step in range(start + 1, cfg["steps"] + 1):
        rng = torch.Generator().manual_seed(cfg["seed"] + step)
        yield torch.cat(
            [
                torch.randint(z, (n,), generator=rng),
                z + torch.randint(len(ds.target), (n,), generator=rng),
            ]
        ).tolist()


def loader(ds, **kwargs):
    return DataLoader(ds, follow_batch=["bond"], **kwargs)


def metrics(y, logits):
    out = {}
    for name, v in zip(NAMES, logits.T):
        pos, neg = v[y], v[~y]
        out[name + "_bce"] = float(
            (
                torch.nn.functional.softplus(-pos).mean()
                + torch.nn.functional.softplus(neg).mean()
            )
            / 2
        )
        out[name + "_acc"] = float(
            ((pos >= 0).float().mean() + (neg < 0).float().mean()) / 2
        )
        out[name + "_auc"] = roc_auc_score(y.numpy(), v.numpy())
        for label, part in [("zinc", pos), ("protac", neg)]:
            out[name + "_" + label + "_prob"] = part.sigmoid().mean().item()
            for q in (1, 50, 99):
                out[f"{name}_{label}_logratio_p{q}"] = torch.quantile(
                    -part, q / 100
                ).item()
    out["bce"] = sum(out[k + "_bce"] for k in NAMES) / 3
    return out


@torch.no_grad()
def validate(model, ds, cfg, device):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(cfg["seed"] + 10000000)
    values = []
    times = []
    # Stratify both domains over the same five equal-width time intervals.
    for offset, count in [(0, len(ds.zinc)), (len(ds.zinc), len(ds.target))]:
        order = (
            torch.randperm(count, generator=torch.Generator().manual_seed(cfg["seed"]))
            + offset
        )
        t = torch.arange(count, device=device) % 5 * (T // 5) + torch.randint(
            1, T // 5 + 1, (count,), device=device, generator=rng
        )
        times.append(t.cpu())
        n = cfg["per_domain"]
        for j, g in enumerate(loader(ds, batch_size=n, sampler=order.tolist())):
            values.append(
                model.noisy_logits(g.to(device), t[j * n : (j + 1) * n], rng).cpu()
            )
    v = torch.cat(values)
    if not torch.isfinite(v).all():
        raise FloatingPointError("Nonfinite validation logits")
    y = torch.arange(len(ds)) < len(ds.zinc)
    bins = (torch.cat(times) - 1) // (T // 5)
    model.train()
    return metrics(y, v), [metrics(y[bins == i], v[bins == i]) for i in range(5)]


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(cfg, resume=False, check=False, xyz_only=False):
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = datasets(cfg)
    keys = [x.path.name for d in data.values() for x in (d.zinc, d.target)]
    model = ClassifierW(cfg["hidden"]).to(device)
    out = ROOT / cfg["out"]
    ck = out / "checkpoints"
    start, best = 0, math.inf
    if resume:
        state = torch.load(ck / "last.pt", map_location="cpu")
        if cfg != state["config"] or keys != state["data"]:
            raise ValueError("Config or data changed")
        if state["model"]["xyz.features.0.weight"].shape[1] != 2:
            raise ValueError("Legacy XYZ checkpoint. Start with --xyz-only instead.")
        xyz_only = state.get("xyz_only", False)
        model.load_state_dict(state["model"])
    elif xyz_only:
        state = torch.load(ck / "best.pt", map_location="cpu")
        if keys != state["data"]:
            raise ValueError("Dataset mismatch")
        for name in ("atom", "bond"):
            head = getattr(model, name)
            head.load_state_dict(
                {
                    k[len(name) + 1 :]: v
                    for k, v in state["model"].items()
                    if k.startswith(name + ".")
                }
            )
        print("Loaded Atom/Bond from best step", state["step"])
    if xyz_only:
        model.atom.requires_grad_(False)
        model.bond.requires_grad_(False)
    opt = torch.optim.Adam(
        (model.xyz if xyz_only else model).parameters(), lr=cfg["lr"]
    )
    if resume:
        opt.load_state_dict(state["optimizer"])
        start, best = state["step"], state["best"]
    n = cfg["per_domain"]
    stream = loader(
        data["train"],
        batch_sampler=batches(data["train"], cfg, start),
        num_workers=cfg["workers"],
    )
    if check:
        model.eval()
        with torch.no_grad():
            g = next(iter(stream)).to(device)
            print(
                "Train batch",
                g.num_graphs,
                "linker atoms",
                len(g.pos),
                "candidate bonds",
                len(g.bond),
            )
            print("Validation BCE", validate(model, data["val"], cfg, device)[0]["bce"])
        return
    if start >= cfg["steps"]:
        print("Training already complete")
        return
    if not resume:
        ck.mkdir(parents=True, exist_ok=xyz_only)
        if xyz_only:
            for kind in ("train", "val", "timestep"):
                (out / f"{kind}_metrics.csv").write_text("")
        (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    else:
        for path in out.glob("*_metrics.csv"):
            lines = path.read_text().splitlines(True)
            path.write_text(
                "".join(
                    lines[:1]
                    + [line for line in lines[1:] if int(line.split(",")[0]) <= start]
                )
            )
    writer = SummaryWriter(
        str(out / "tensorboard"),
        purge_step=start + 1 if resume or xyz_only else None,
        filename_suffix=f".xyz{start}" if xyz_only else f".step{start}",
    )

    def log(kind, row, interval=""):
        path = out / f"{kind}_metrics.csv"
        fields = dict(step=step, **row)
        if interval:
            fields["interval"] = interval
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if f.tell() == 0:
                w.writeheader()
            w.writerow(fields)
        for k, v in row.items():
            writer.add_scalar("/".join(filter(None, [kind, interval, k])), v, step)

    history = []
    try:
        for step, g in enumerate(stream, start + 1):
            rng = torch.Generator(device=device).manual_seed(
                cfg["seed"] + step + 1000000
            )
            t = torch.randint(1, T + 1, (n,), device=device, generator=rng).repeat(2)
            logits = model.noisy_logits(g.to(device), t, rng)
            y = (torch.arange(2 * n, device=device) < n).float()
            # Each head minimizes the sum of the two domain means (Eq.16,23,24).
            loss = bce(logits, y[:, None].expand_as(logits), reduction="none").mean(0)
            if not torch.isfinite(loss).all():
                raise FloatingPointError(step)
            opt.zero_grad(set_to_none=True)
            (2 * loss.sum()).backward()
            opt.step()
            history.append(loss.detach())
            final = step == cfg["steps"]
            if step % cfg["log"] == 0 or final:
                means = torch.stack(history).mean(0).tolist()
                history.clear()
                log("train", {k + "_bce": v for k, v in zip(NAMES, means)})
                print(
                    f"{step} train BCE XYZ/Atom/Bond",
                    *[round(v, 5) for v in means],
                    flush=True,
                )
            improved = False
            if step % cfg["val"] == 0 or final:
                val, intervals = validate(model, data["val"], cfg, device)
                log("val", val)
                for i, row in enumerate(intervals):
                    log("timestep", row, f"t{i*100+1}_{(i+1)*100}")
                improved = val["bce"] < best
                best = min(best, val["bce"])
                print(f"{step} val BCE {val['bce']:.5f} best {best:.5f}", flush=True)
            if step % cfg["save"] == 0 or final or improved:
                state = dict(
                    step=step,
                    xyz_only=xyz_only,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    config=cfg,
                    data=keys,
                    best=best,
                )
                if improved:
                    save(ck / "best.pt", state)
                save(ck / "last.pt", state)
                writer.flush()
    finally:
        writer.close()
