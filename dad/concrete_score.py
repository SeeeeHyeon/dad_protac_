import torch
from torch.nn import functional as F


def perturb(clean, keep, k):
    probs = keep * F.one_hot(clean, k) + (1 - keep) / k
    noisy = torch.multinomial(probs, 1)
    return noisy.flatten(), probs / probs.gather(1, noisy) - 1


def concrete(logits, current):
    # Positive neighbor ratios. The unchanged category has ratio one.
    return (F.softplus(logits) - 1).scatter(1, current[:, None], 0.0)
