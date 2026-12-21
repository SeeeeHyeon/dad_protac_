"""Oracle interventions for validation only. Never use these for generation."""
from xyz_ablation import (
    CASES,
    N,
    CKPT,
    ROOT,
    zinc_cache,
    Denoiser,
    coefficients,
    sample_batch,
    torch,
)

OUT = ROOT / "runs/bond_ablation_001"


@torch.inference_mode()
def worker(rank, world):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    ds = zinc_cache("val")
    model = Denoiser()
    model.load_state_dict(torch.load(CKPT, map_location="cpu")["model"])
    model.to(device).eval()
    steps = coefficients(model.keep, 499)
    for i in CASES[rank::world]:
        path = OUT / f"case_{i}.pt"
        if path.exists():
            continue
        g = ds[i]
        # Sample coherent Markov paths, preserving undirected bond symmetry.
        xs = [g.pos[g.fragment_mask == 0].repeat(N, 1).to(device)]
        bs = [g.edge_type[g.linker_bond_mask][::2].repeat(N).to(device)]
        gen = torch.Generator(device=device).manual_seed(20230 + i)
        for t, alpha, beta, _ in reversed(steps):
            xs.append(
                alpha**0.5 * xs[-1]
                + beta**0.5 * torch.randn(xs[-1].shape, device=device, generator=gen)
            )
            reset = torch.rand(bs[-1].shape, device=device, generator=gen) < beta
            bs.append(
                torch.where(
                    reset,
                    torch.randint(5, bs[-1].shape, device=device, generator=gen),
                    bs[-1],
                )
            )
        result = {}
        for mode in ("OracleXYZ", "OracleBond"):

            def clamp(t, x, b, m, e):
                if mode == "OracleXYZ":
                    x[m] = xs[t]
                else:
                    b[e] = bs[t].repeat_interleave(2)

            rng = torch.Generator(device=device).manual_seed(2023 + i)
            result[mode] = sample_batch(
                model, g, N, steps, rng, device, state_hook=clamp
            )
        assert torch.equal(result["OracleXYZ"]["x"].flatten(0, 1), xs[0].cpu())
        assert torch.equal(result["OracleBond"]["b"].flatten(), bs[0].cpu())
        tmp = path.with_suffix(".tmp")
        torch.save(result, tmp)
        tmp.replace(path)
        print(rank, i, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    torch.multiprocessing.spawn(worker, args=(2,), nprocs=2)
