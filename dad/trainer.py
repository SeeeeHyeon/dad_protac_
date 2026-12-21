import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import csv
import math
import yaml
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from torch.utils.data import DataLoader
from .dataset import load_data, fingerprint, atoms
from .denoiser import Denoiser
from .diagnostics import diagnostics, summarize, NAMES
from .checkpoint import save_checkpoint, restore


def duration(seconds):
    hours, rem = divmod(int(seconds), 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class LossModule(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, g):
        return self.model.loss(g, details=True)


def train(a):
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return _train(a, 0, 1)
    if a.batch % world:
        raise ValueError("Global batch must be divisible by GPU count")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        _train(a, dist.get_rank(), world)
    finally:
        dist.destroy_process_group()


def _train(a, rank, world):
    from tensorboardX import SummaryWriter

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoints"
    ckpt.mkdir(exist_ok=True)
    last = ckpt / "last.pt"
    if rank == 0 and not a.resume and (last.exists() or (out / "config.yaml").exists()):
        raise FileExistsError("Use --resume or a fresh --out directory")

    config = (
        str(a.index.resolve()),
        a.limit,
        a.seed,
        a.batch,
        a.val,
        device,
        a.lr,
        a.clip,
        a.factor,
        a.min_lr,
        a.scheduler_patience,
        a.weight_decay,
        tuple(a.betas),
    )
    state = torch.load(last, map_location="cpu") if a.resume else None
    key = fingerprint(a.index)
    if state and (state["config"] != config or state["fingerprint"] != key):
        raise ValueError("Resume configuration or dataset changed")
    if state and state["args"].get("world_size", 1) != world:
        raise ValueError("Resume with the original GPU count")
    if rank:
        dist.barrier()
    data = load_data(a.index, a.limit)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    if world > 1 and not rank:
        dist.barrier()
    settings["world_size"] = world
    if not rank and not a.resume:
        (out / "config.yaml").write_text(yaml.safe_dump(settings))
    model = Denoiser().to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=a.lr, betas=tuple(a.betas), weight_decay=a.weight_decay
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=a.factor, patience=a.scheduler_patience, min_lr=a.min_lr
    )
    step, best, bad = 0, float("inf"), 0
    forward = LossModule(model)
    if world > 1:
        forward = DistributedDataParallel(
            forward, device_ids=[torch.cuda.current_device()]
        )
        torch.cuda.manual_seed(a.seed + rank)
    if state:
        if world > 1:
            state["cuda"] = state["cuda_states"][rank]
        step, best, bad = restore(state, model, opt, sched, device)
        del state
    writer = SummaryWriter(str(out / "tensorboard")) if not rank else None

    def log(kind, values):
        if rank:
            return
        with (out / f"{kind}_metrics.csv").open("a", newline="") as f:
            csvout = csv.writer(f)
            if f.tell() == 0:
                csvout.writerow(["step", "split", "metric", "value"])
            for k, v in values.items():
                csvout.writerow([step, kind, k, v])
                writer.add_scalar(kind + "/" + k, v, step)
        if kind == "train":
            elapsed = time.monotonic() - run_start
            eta = elapsed * (stop - step) / (step - first_step)
            v = values
            memory = (
                f" | GPU 0 peak {v['peak_mib']/1024:.2f} GiB" if "peak_mib" in v else ""
            )
            print(
                f"[Epoch {epoch+1:02d}/{a.epochs}] [Step {step}/{stop}] [{step/stop:.2%}]\n"
                f"Loss   | XYZ {v['xyz']:.4f} | Atom {v['atom']:.4f} | Bond {v['bond']:.4f} | Total {v['total']:.4f}\n"
                f"Grad   | Mean {v['grad_norm']:.2f} | Max {v['grad_max']:.2f} | Clipped {v['clipped']:.1%}\n"
                f"System | LR {v['lr']:.2e} | {v['iter_per_sec']:.2f} it/s{memory}\n"
                f"Time   | Elapsed {duration(elapsed)} | ETA {duration(eta)}",
                flush=True,
            )
            return
        print(
            step,
            kind,
            {k: round(v, 5) for k, v in values.items() if "_t" not in k},
            flush=True,
        )

    def save(name):
        cuda_states = None
        if world > 1:
            cuda_states = [None] * world
            dist.all_gather_object(cuda_states, torch.cuda.get_rng_state())
            if rank:
                return
        save_checkpoint(
            ckpt / name,
            model,
            opt,
            sched,
            cuda_states=cuda_states,
            config=config,
            fingerprint=key,
            args=settings,
            step=step,
            best=best,
            bad=bad,
            vocab=atoms.dataset_info["atom_types"],
            bonds=["none", "single", "double", "triple", "aromatic"],
            convention="fragment midpoint, epsilon, single atom or undirected bond substitution",
        )

    def loader(split, ids):
        return DataLoader(
            data[split],
            batch_size=a.batch // world if split == "train" else a.batch,
            sampler=ids,
            collate_fn=Batch.from_data_list,
            num_workers=(a.workers // world + int(rank < a.workers % world))
            if split == "train"
            else 0,
            pin_memory=device == "cuda",
            generator=torch.Generator().manual_seed(a.seed),
        )

    @torch.no_grad()
    def validate():
        model.eval()
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device == "cuda" else []
        ):
            torch.random.default_generator.manual_seed(a.seed + 1)
            if device == "cuda":
                torch.cuda.manual_seed(a.seed + 1)
            records = []
            for g in loader("val", range(len(data["val"]))):
                err, t, peak = model.loss(g.to(device), details=True)
                records.append((err, t, peak[None]))
            result = summarize(records)
        model.train()
        metric = sum(result[k] for k in NAMES)
        if not math.isfinite(metric):
            raise FloatingPointError("validation")
        log("val", dict(result, total=metric))
        return metric

    n = len(data["train"])
    per_epoch = math.ceil(n / a.batch)
    end = per_epoch * a.epochs
    stop = min(end, a.steps or end)
    if not rank:
        print(device, world, n, per_epoch, end, flush=True)
    records, norms = [], []
    first_step = step
    run_start = start = time.monotonic()
    while step < stop and bad < a.patience:
        epoch, offset = divmod(step, per_epoch)
        order = torch.randperm(
            n, generator=torch.Generator().manual_seed(a.seed + epoch)
        ).tolist()
        # Pad the final batch only for synchronization. Exclude padding from loss.
        order.extend([order[-1]] * (-n % world))
        for g in loader("train", order[offset * a.batch + rank :: world]):
            g = g.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            err, t, peak = forward(g)
            count = min(a.batch, n - (step % per_epoch) * a.batch)
            valid = len(range(rank, count, world))
            err, t = err[:valid], t[:valid]
            losses = err.sum(0) * (world / count)
            if not torch.isfinite(losses).all():
                raise FloatingPointError((step, losses))
            step += 1
            if step % a.diagnostic == 0:
                log("gradient", diagnostics(model, losses))
            losses.sum().backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), a.clip, error_if_nonfinite=True
            )
            opt.step()
            records.append((err.detach(), t, peak[None]))
            norms.append(norm.item())
            check = step % a.val == 0 or step == end
            if step % a.log == 0 or check or step == stop:
                if world > 1:
                    gathered = [None] * world
                    local = tuple(torch.cat(v).cpu() for v in zip(*records))
                    dist.all_gather_object(gathered, local)
                    records = gathered
                stats = summarize(records)
                stats.update(
                    total=sum(stats[k] for k in NAMES),
                    grad_norm=sum(norms) / len(norms),
                    grad_max=max(norms),
                    clipped=sum(x > a.clip for x in norms) / len(norms),
                    lr=opt.param_groups[0]["lr"],
                    iter_per_sec=len(norms) / (time.monotonic() - start),
                )
                if device == "cuda":
                    stats["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
                log("train", stats)
                records, norms = [], []
            if check:
                score = validate() if not rank else None
                if world > 1:
                    scores = [score]
                    dist.broadcast_object_list(scores)
                    score = scores[0]
                sched.step(score)
                if score < best:
                    best, bad = score, 0
                    save("best.pt")
                else:
                    bad += 1
            if step % a.save == 0:
                save(f"step_{step}.pt")
            if check or step % a.save == 0 or step == stop:
                save("last.pt")
                if writer:
                    writer.flush()
            if not records:
                start = time.monotonic()
            if step == stop or bad >= a.patience:
                break
    if writer:
        writer.close()
