import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geo_experiment_1"))
from geolocalization.local_matching import LocalMatcher, matching_evidence


class RegionMatcher(LocalMatcher):
    def __init__(self, config):
        super().__init__(config)
        self.region_enabled = config["region_enabled"]
        self.capacity_control = config["capacity_control"]
        # 独立初始化新增参数，保留公共层及原训练随机状态。
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["module_init_seed"] + 1000)
            if self.region_enabled:
                self.region_projection = nn.Sequential(nn.Linear(263, 64), nn.GELU())
                self.region_score = nn.Linear(64, 1)
                self.region_weight = nn.Linear(64, 1)
                self.region_fusion = nn.Sequential(nn.Linear(330, 128), nn.GELU(), nn.Linear(128, 1), nn.Tanh())
                # 旧评分头保留状态键，但区域模型不使用它更新分数。
                self.scoring.requires_grad_(False)
            elif self.capacity_control:
                self.scoring = nn.Sequential(nn.Linear(262, 223), nn.GELU(), nn.Linear(223, 1), nn.Tanh())

    def match_full(self, ground, satellite):
        if not self.region_enabled:
            score, stats, diagnostics = super().match(ground, satellite)
            return score, stats, diagnostics, score[:, None].expand(-1, 4)
        for index, layer in enumerate(self.layers):
            ground, satellite = layer(ground, satellite, cross=index % 2 == 1)
        with torch.autocast(device_type=ground.device.type, enabled=False):
            ground = F.normalize(self.final_projection(ground.float()), dim=-1, eps=1e-8)
            satellite = F.normalize(self.final_projection(satellite.float()), dim=-1, eps=1e-8)
            assignment, diagnostics = self.transport(ground, satellite)
            evidence, stats = matching_evidence(ground, satellite, assignment)
            if ground.shape[1] != 96:
                raise ValueError("区域模块要求街景特征为 4×24")
            regions = []
            grid = torch.arange(96, device=ground.device).reshape(4, 24)
            for region in range(4):
                indices = grid[:, region * 6:(region + 1) * 6].reshape(-1)
                part = assignment[:, indices]
                value, _ = matching_evidence(ground[:, indices], satellite, part)
                missing = 1 - part.sum(2).mean(1, keepdim=True)
                regions.append(torch.cat((value, missing), 1))
            hidden = self.region_projection(torch.stack(regions, 1))
            logits = self.region_score(hidden).squeeze(2).tanh()
            weights = self.region_weight(hidden).squeeze(2).softmax(1)
            pooled = (hidden * weights[:, :, None]).sum(1)
            score = self.region_fusion(torch.cat((evidence, pooled, logits), 1)).squeeze(1)
            if not torch.isfinite(score).all() or not torch.isfinite(logits).all():
                raise FloatingPointError("区域分数包含非有限值")
        return score, stats, diagnostics, logits

    def score_full(self, ground, satellite):
        if len(ground) != len(satellite) or len(ground) == 0:
            raise ValueError("区域候选数量不一致或为空")
        groups = []
        for start in range(0, len(ground), self.pair_group_size):
            g, s = ground[start:start + self.pair_group_size], satellite[start:start + self.pair_group_size]
            if self.training and self.checkpointing and torch.is_grad_enabled():
                result = checkpoint(self.match_full, g, s, preserve_rng_state=True, use_reentrant=True)
            else:
                result = self.match_full(g, s)
            groups.append(result)
        return tuple(torch.cat([group[index] for group in groups]) for index in range(4))

    def score_pairs(self, ground, satellite):
        return self.score_full(ground, satellite)[:3]
