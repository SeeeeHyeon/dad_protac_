"""Density-ratio regressors with raw or log-space regression."""
from torch.nn.functional import softplus
from .classifier_w import ClassifierW


class CorrectionPsi(ClassifierW):
    def __init__(self, hidden=512, objective="ratio"):
        super().__init__(hidden)
        if objective not in ("ratio", "log_ratio"):
            raise ValueError(objective)
        self.objective = objective

    def regression(self, x, a, b, node_ids, bond_ids, t):
        z = super().forward(x.to(self.keep.dtype), a, b, node_ids, bond_ids, t)
        return z if self.objective == "log_ratio" else softplus(z)

    def forward(self, *inputs):
        pred = self.regression(*inputs)
        return pred.exp() if self.objective == "log_ratio" else pred

    def log_ratio(self, *inputs):
        pred = self.regression(*inputs)
        return pred if self.objective == "log_ratio" else pred.log()
