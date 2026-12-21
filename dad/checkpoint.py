import random
import numpy as np
import torch


def save_checkpoint(path, model, opt, sched, **metadata):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            python=random.getstate(),
            numpy=np.random.get_state(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state()
            if next(model.parameters()).is_cuda
            else None,
            **metadata
        ),
        tmp,
    )
    tmp.replace(path)


def restore(state, model, opt, sched, device):
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    step, best, bad = state["step"], state["best"], state["bad"]
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["cuda"])
    return step, best, bad
