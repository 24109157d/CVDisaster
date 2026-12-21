import math

import torch

from geolocalization.partial_experiment import cpu_state
from geolocalization.runtime import write_json


class BestFusionCheckpoint:
    def __init__(self, output, config, manifest):
        self.output = output
        self.config = config
        self.manifest = manifest
        self.score = -math.inf
        self.epoch = None

    def consider(self, epoch, global_model, local_model, review, result, global_metrics, query_ids):
        score = result["metrics"]["R@1"]
        if not math.isfinite(score) or not 0 <= score <= 100:
            raise ValueError("融合 R@1 必须为有限百分数")
        # 与实验一一致：只在严格提高时更新，成绩相同保留较早轮次。
        if score <= self.score:
            return False
        torch.save({"architecture": "geo2_local_review", "config": self.config, "review": cpu_state(review),
            "split_manifest": self.manifest, "epoch": epoch, "global": cpu_state(global_model),
            "local": cpu_state(local_model), "metrics": result["metrics"],
            "global_metrics": global_metrics}, self.output / "best_fusion.pth")
        write_json(self.output / "best_queries.json", {"ids": list(query_ids), **result})
        self.score, self.epoch = score, epoch
        return True
