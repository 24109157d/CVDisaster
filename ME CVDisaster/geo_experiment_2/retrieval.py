import json

import numpy as np
from pyproj import CRS, Geod
import torch
from torch.nn import functional as F

from geolocalization.local_retrieval import mine_local_candidates


class GeographicCandidates:
    def __init__(self, path, ids, scale, sequence_weight):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not CRS.from_user_input(data["crs"]["properties"]["name"]).equals(CRS.from_user_input("OGC:CRS84")):
            raise ValueError("位置元数据坐标系错误")
        lookup = {int(v["properties"]["id"]): v for v in data["features"]}
        if len(lookup) != len(data["features"]):
            raise ValueError("位置元数据 ID 重复")
        self.ids = tuple(int(v) for v in ids)
        self.lookup = {v: i for i, v in enumerate(self.ids)}
        coordinates = np.asarray([lookup[v]["geometry"]["coordinates"] for v in self.ids], dtype=float)
        sequences = np.asarray([lookup[v]["properties"]["sequence_i"] for v in self.ids])
        count = len(self.ids)
        lon1, lon2 = np.broadcast_arrays(coordinates[:, None, 0], coordinates[None, :, 0])
        lat1, lat2 = np.broadcast_arrays(coordinates[:, None, 1], coordinates[None, :, 1])
        _, _, distance = Geod(ellps="WGS84").inv(lon1.copy(), lat1.copy(), lon2.copy(), lat2.copy())
        self.distance = distance
        self.same = sequences[:, None] == sequences[None, :]
        self.log_weights = -distance / scale + np.log(sequence_weight) * self.same
        if self.log_weights.shape != (count, count) or not np.isfinite(self.log_weights).all():
            raise ValueError("地理采样概率不合法")

    def select(self, query_id, reference_ids, selected, rng, count=2):
        q = self.lookup[int(query_id)]
        candidates = [i for i in range(len(reference_ids)) if i not in selected]
        chosen = []
        for _ in range(count):
            if not candidates:
                raise ValueError("地理候选数量不足")
            locations = [self.lookup[int(reference_ids[i])] for i in candidates]
            weights = self.log_weights[q, locations]
            probabilities = np.exp(weights - weights.max())
            position = rng.choices(range(len(candidates)), weights=probabilities.tolist(), k=1)[0]
            chosen.append(candidates.pop(position))
        return chosen


def score_full(model, query, reference, indices, candidates, device):
    if query.context != reference.context or query.view == reference.view:
        raise ValueError("候选缓存来源不一致")
    indices = torch.as_tensor(indices, dtype=torch.long)
    candidates = torch.as_tensor(candidates, dtype=torch.long)
    unique, inverse = torch.unique(candidates.flatten(), sorted=True, return_inverse=True)
    q = model.encode(*query.select(indices, device), query.view)
    r = model.encode(*reference.select(unique, device), reference.view)
    count = candidates.shape[1]
    q = q[:, None].expand(-1, count, -1, -1).reshape(-1, q.shape[1], q.shape[2])
    r = r[inverse]
    g, s = (q, r) if query.view == "ground" else (r, q)
    scores, _, diagnostics, regions = model.score_full(g, s)
    return scores.reshape(len(indices), count), regions.reshape(len(indices), count, 4), diagnostics


def direction_loss(model, query, reference, indices, top, globals_, config, device, rng, geography):
    indices = torch.as_tensor(indices, dtype=torch.long)
    candidates = top[indices]
    scores, regions, diagnostics = score_full(model, query, reference, indices, candidates, device)
    mining = dict(config)
    mining["random_negative_count"] = 0 if config["geographic_enabled"] else 3
    selected = mine_local_candidates(query, reference, indices, candidates, scores, mining, rng)
    if config["geographic_enabled"]:
        rows = []
        for row, query_id in enumerate(query.ids[indices].tolist()):
            chosen = selected[row].tolist()
            chosen.extend(geography.select(query_id, reference.ids.tolist(), chosen, rng))
            excluded = set(candidates[row].tolist() + chosen)
            pool = [i for i in range(len(reference.ids)) if i not in excluded]
            chosen.extend(rng.sample(pool, 1))
            if len(chosen) != 12 or len(set(chosen)) != 12:
                raise ValueError("训练候选必须为十二个唯一 ID")
            rows.append(chosen)
        selected = torch.tensor(rows, dtype=torch.long)
    positions = selected[:, :, None] == candidates[:, None, :]
    contained = positions.any(2)
    positions_device = positions.long().argmax(2).to(device)
    local = scores.gather(1, positions_device)
    regional = regions.gather(1, positions_device[:, :, None].expand(-1, -1, 4))
    extra_rows, extra_columns = (~contained).nonzero(as_tuple=True)
    if len(extra_rows):
        extra, extra_regions, extra_diagnostics = score_full(model, query, reference, indices[extra_rows],
            selected[extra_rows, extra_columns, None], device)
        local[extra_rows.to(device), extra_columns.to(device)] = extra.flatten()
        regional[extra_rows.to(device), extra_columns.to(device)] = extra_regions[:, 0]
        diagnostics = torch.cat((diagnostics, extra_diagnostics))
    targets = torch.zeros(len(indices), dtype=torch.long, device=device)
    local_loss = F.cross_entropy(local / config["local_loss_temperature"], targets, label_smoothing=0.1)
    matches = reference.ids[candidates] == query.ids[indices, None]
    valid = matches.any(1)
    if valid.any():
        global_scores = globals_[indices[valid, None], candidates[valid]].to(device)
        fused, _ = model.fuse(global_scores, scores[valid.to(device)])
        fusion_loss = F.cross_entropy(fused / config["fusion_loss_temperature"],
            matches[valid].long().argmax(1).to(device), label_smoothing=0.1)
    else:
        fusion_loss = local.sum() * 0
    region_loss = F.cross_entropy(regional.permute(0, 2, 1).reshape(-1, selected.shape[1]) / 0.07,
        targets[:, None].expand(-1, 4).reshape(-1), label_smoothing=0.1)
    total = 0.5 * local_loss + 0.5 * fusion_loss + config["region_loss_weight"] * region_loss
    info = {"candidate_ids": reference.ids[selected].tolist(), "local_loss": float(local_loss.detach()),
            "fusion_loss": float(fusion_loss.detach()), "region_loss": float(region_loss.detach()),
            "region_correct": int((regional.argmax(1) == 0).sum()), "region_total": len(indices) * 4,
            "valid_fusion_queries": int(valid.sum()), "unconverged": int((diagnostics[:, 3] == 0).sum())}
    return total, info
