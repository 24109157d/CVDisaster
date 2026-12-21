import math
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geo_experiment_1"))


def position_evidence(ground, satellite, assignment):
    if assignment.shape[1:] != (96, 144):
        raise ValueError("街景与卫星位置数量不符合实验一配置")
    mass = assignment.sum(-1)
    p = assignment / mass.clamp_min(1e-8).unsqueeze(-1)
    concentration = 1 + (p * p.clamp_min(1e-30).log()).sum(-1) / math.log(144)
    cosine = (ground * (p @ satellite)).sum(-1)
    missing = mass <= 1e-8
    return torch.stack((mass, assignment.amax(-1), concentration.masked_fill(missing, 0),
                        cosine.masked_fill(missing, 0)), -1)


class LocalReview(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.limit = config["review_limit"]
        self.network = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x):
        if x.shape[1:] != (5, 96, 4) or x.requires_grad:
            raise ValueError("复核输入应为五个候选的独立位置证据")
        difference = x - (x.sum(1, keepdim=True) - x) / 4
        h = self.network(torch.cat((x, difference), -1)).squeeze(-1)
        weight = x[..., 0].amax(1, keepdim=True)
        u = ((h - h.mean(1, keepdim=True)) * weight).sum(-1) / (weight.sum(-1) + 1e-8)
        return self.limit * u.tanh()
