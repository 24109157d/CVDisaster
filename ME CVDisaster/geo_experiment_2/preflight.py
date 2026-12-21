import argparse
import json
import os
from pathlib import Path

import torch

from train import configuration, internal_root
from model import LocalReview
from retrieval import collect, train_review, evaluate
from geolocalization.local_cache import FeatureCache
from geolocalization.local_matching import LocalMatcher
from geolocalization.local_retrieval import rerank
from geolocalization.partial_experiment import model_fingerprint
from geolocalization.runtime import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURMD_NODENAME"):
        raise RuntimeError("检查须在计算节点运行")
    torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    args.output.mkdir(parents=True, exist_ok=False)
    config = configuration()
    internal_root(config, args.output)
    torch.manual_seed(config["seed"])
    cache = torch.load(args.features, map_location="cpu")
    ids = json.loads(args.plan.read_text(encoding="utf-8"))["train_ids"][:24]

    def view(name):
        values = [cache[(name, int(value), 0)] for value in ids]
        return FeatureCache(torch.tensor(ids), torch.stack([v[0] for v in values]),
            torch.stack([v[1] for v in values]), torch.stack([v[2] for v in values]), name, "real_heading_cache")

    ground, satellite = view("ground"), view("satellite")
    del cache
    scores = ground.global_features @ satellite.global_features.T
    local = LocalMatcher(config)
    review = LocalReview(config)
    optimizer = torch.optim.AdamW(review.parameters(), lr=config["review_lr"], weight_decay=0.01)
    before = model_fingerprint(local)
    initial = model_fingerprint(review)
    base = rerank(local, ground, satellite, scores, config, "cpu")
    batch = collect(local, ground, satellite, scores, config, "cpu")
    result = evaluate(review, batch, len(ids))
    for key in ("ranks", "metrics", "top1_ids", "local_scores"):
        if base[key] != result[key]:
            raise AssertionError(f"零修正与实验一不一致 {key}")
    for epoch in (1, 2):
        training = train_review(review, optimizer, batch, config, epoch)
    if before != model_fingerprint(local) or initial == model_fingerprint(review):
        raise AssertionError("复核参数更新范围异常")
    with torch.no_grad():
        order = torch.tensor([4, 1, 3, 0, 2])
        torch.testing.assert_close(review(batch.evidence[:, order]), review(batch.evidence)[:, order],
                                   atol=1e-7, rtol=1e-5)
    result = evaluate(review, batch, len(ids))
    # 使用真实局部权重和复核权重验证序列化，正式训练另行核验全局网络。
    torch.save({"local": local.state_dict(), "review": review.state_dict()}, args.output / "models.pth")
    saved = torch.load(args.output / "models.pth", map_location="cpu")
    restored, restored_review = LocalMatcher(config), LocalReview(config)
    restored.load_state_dict(saved["local"])
    restored_review.load_state_dict(saved["review"])
    restored_batch = collect(restored, ground, satellite, scores, config, "cpu")
    if evaluate(restored_review, restored_batch, len(ids)) != result:
        raise AssertionError("模型重载结果不一致")
    write_json(args.output / "result.json", {"verified": True, "queries": len(ids), "training": training})
    print("真实样本复核检查通过", training, flush=True)


if __name__ == "__main__":
    main()
