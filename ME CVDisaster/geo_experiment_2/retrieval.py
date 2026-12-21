from dataclasses import dataclass

import torch
from torch.nn import functional as F

from model import position_evidence
from geolocalization.local_retrieval import rerank, recall_from_ranks


@dataclass
class ReviewBatch:
    evidence: torch.Tensor
    base: torch.Tensor
    candidates: torch.Tensor
    ids: torch.Tensor
    original: dict


@torch.no_grad()
def collect(local, ground, satellite, scores, config, device):
    chunks = []

    def capture(module, inputs, output):
        chunks.append(position_evidence(*inputs, output[0]))

    # 仅在实验一评价时读取匹配矩阵，训练反向传播时不注册该操作。
    with local.transport.register_forward_hook(capture):
        original = rerank(local, ground, satellite, scores, config, device)
    n = len(ground.ids)
    evidence = torch.cat(chunks).reshape(n, config["rerank_candidates"], 96, 4).cpu()
    if not torch.isfinite(evidence).all():
        raise FloatingPointError("位置证据包含非有限值")
    candidates = torch.tensor(original["candidate_ids"])
    base, _ = local.fuse(torch.tensor(original["global_scores"], device=device),
                         torch.tensor(original["local_scores"], device=device))
    base = base.cpu()
    # 实验一并列时按图片 ID 选择第一名。
    order = candidates.argsort(dim=1)
    order = order.gather(1, base.gather(1, order).argsort(dim=1, descending=True, stable=True))[:, :5]
    top = candidates.gather(1, order)
    if top[:, 0].tolist() != original["top1_ids"]:
        raise AssertionError("复核前第一名与实验一不一致")
    return ReviewBatch(evidence[torch.arange(n)[:, None], order], base.gather(1, order),
                       top, ground.ids, original)


def train_review(review, optimizer, batch, config, epoch):
    matches = batch.candidates == batch.ids[:, None]
    valid = matches.any(1)
    indices = valid.nonzero(as_tuple=True)[0]
    if not len(indices):
        raise ValueError("训练集没有真值进入前五名的查询")
    global_ok = torch.tensor(batch.original["global_ranks"]) == 0
    base_ok = torch.tensor(batch.original["ranks"]) == 0
    groups = 2 * global_ok.long() + base_ok.long()
    counts = torch.bincount(groups[valid], minlength=4)
    weights = counts.clamp_min(1).float().rsqrt()[groups]
    weights = weights / weights[valid].mean()
    generator = torch.Generator().manual_seed(config["seed"] + epoch)
    indices = indices[torch.randperm(len(indices), generator=generator)]
    review.train()
    device = next(review.parameters()).device
    total = 0.0
    for rows in indices.split(config["batch_size"]):
        optimizer.zero_grad(set_to_none=True)
        delta = review(batch.evidence[rows].to(device))
        scores = batch.base[rows].to(device) + delta
        positive = matches[rows].to(device)
        gap = scores.masked_fill(positive, -torch.inf).amax(1) - scores[positive]
        penalty = (delta / review.limit).square().mean(1)
        loss = ((F.softplus(gap / config["fusion_loss_temperature"]) +
                 config["review_penalty"] * penalty) * weights[rows].to(device)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("复核损失包含非有限值")
        loss.backward()
        for p in review.parameters():
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise FloatingPointError("复核梯度缺失或包含非有限值")
        optimizer.step()
        total += float(loss.detach()) * len(rows)
    return {"loss": total / len(indices), "group_counts": counts.tolist(),
            "excluded": int((~valid).sum()), "queries": len(indices)}


@torch.no_grad()
def evaluate(review, batch, gallery_size):
    review.eval()
    device = next(review.parameters()).device
    delta = torch.cat([review(x.to(device)).cpu() for x in batch.evidence.split(64)])
    if not torch.isfinite(delta).all() or delta.abs().max() > review.limit:
        raise FloatingPointError("复核分数超出范围")
    scores = batch.base + delta
    order = scores.argsort(dim=1, descending=True, stable=True)
    winner = batch.candidates.gather(1, order)[:, 0]
    original = batch.original
    ranks = torch.tensor(original["ranks"])
    matches = batch.candidates == batch.ids[:, None]
    valid = matches.any(1)
    updated = ranks.clone()
    # 与实验一一致，仅统计严格高于真值的候选。第一名 ID 在同分时沿用原顺序。
    updated[valid] = (scores[valid] > scores[matches][:, None]).sum(1)
    metrics = recall_from_ranks(updated, gallery_size)
    for key in ("R@5", "R@10", "R@1%"):
        if key != "R@1%" or gallery_size // 100 >= 5:
            if metrics[key] != original["metrics"][key]:
                raise AssertionError(f"复核改变了前五名以外的指标 {key}")
    g = torch.tensor(original["global_ranks"]) == 0
    b, ok = ranks == 0, updated == 0
    changes = {"new_repairs": int((~g & ~b & ok).sum()), "lost_repairs": int((~g & b & ~ok).sum()),
               "restored": int((g & ~b & ok).sum()), "new_harms": int((g & b & ~ok).sum())}
    ties = (scores == scores.amax(1, keepdim=True)).sum(1)
    return {**original, "base_metrics": original["metrics"], "base_ranks": original["ranks"],
            "base_top1_ids": original["top1_ids"], "review_ids": batch.candidates.tolist(),
            "review_delta": delta.tolist(), "changes": changes, "metrics": metrics,
            "ranks": updated.tolist(), "top1_ids": winner.tolist(), "top1_ties": ties.tolist(),
            "top1_accuracy": float((winner == batch.ids).double().mean() * 100),
            "repaired": int((~g & ok).sum()), "harmed": int((g & ~ok).sum()),
            "protected": int(((batch.base[:, 0] - batch.base[:, 1] >= 2 * review.limit) & b).sum()),
            "blocked": int(((batch.base[valid, 0] - batch.base[matches]) >= 2 * review.limit).sum())}
