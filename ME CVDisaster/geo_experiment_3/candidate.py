import json
from pathlib import Path
import sys

import torch
from torch import nn

BASE = Path(__file__).resolve().parents[1] / "geo_experiment_1"
sys.path.insert(0, str(BASE))
from geolocalization.local_matching import LocalMatcher


def configuration():
    config = json.loads((BASE / "configs/geo_partial_match_fixed40.json").read_text(encoding="utf-8"))
    config.update(experiment="geo_experiment_3", checkpoint_selection="best_fusion_r1")
    return config


class Contrast(nn.Module):
    def __init__(self):
        super().__init__()
        self.relation = nn.Sequential(nn.Linear(8, 48), nn.GELU(), nn.Linear(48, 2))
        nn.init.normal_(self.relation[-1].weight, std=0.005)
        nn.init.zeros_(self.relation[-1].bias)

    def forward(self, global_scores, local_scores):
        # 每个候选与其余候选逐一比较，全局与局部匹配意见不同时也保留两个分数。
        with torch.autocast(device_type=global_scores.device.type, enabled=False):
            x = torch.stack((global_scores.float(), local_scores.float()), -1)
            base = x @ x.new_tensor([0.6, 0.4])
            left, right = torch.broadcast_tensors(x[:, :, None], x[:, None, :])
            delta = left - right
            features = torch.cat((left, right, delta, delta.abs()), -1)
            attention, change = self.relation(features).unbind(-1)
            mask = torch.eye(x.size(1), dtype=torch.bool, device=x.device)
            weights = (attention + base[:, None, :] / 0.07).masked_fill(mask, -torch.inf).softmax(-1)
            return base + 0.10 * (weights * change.tanh()).sum(-1)


class CandidateMatcher(LocalMatcher):
    def __init__(self, config):
        super().__init__(config)
        if self.local_weight != 0.4:
            raise ValueError("实验一融合比例必须为 0.4")
        self.contrast = Contrast()

    def fuse(self, global_scores, local_scores):
        return self.contrast(global_scores.detach(), local_scores), local_scores.new_full((len(local_scores),), 0.4)
