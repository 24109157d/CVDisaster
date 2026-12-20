import argparse
import copy
import json
import os
from pathlib import Path
import random

from train import configuration, VARIANTS
from model import RegionMatcher
from retrieval import GeographicCandidates, direction_loss
from checkpointing import BestFusionCheckpoint
import numpy as np
import torch

from geolocalization.local_cache import FeatureCache, ranked_candidates
from geolocalization.local_matching import LocalMatcher
from geolocalization.local_retrieval import direction_losses
from geolocalization.local_retrieval import rerank
from geolocalization.runtime import sha256, write_json
from sample4geo.model import TimmModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURMD_NODENAME"):
        raise RuntimeError("真实样本检查必须在计算节点运行")
    torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    if sha256(args.metadata) != "e3f44025d24d66630f164622c688603e1bbb53f320ae3fc39d48f198333de3cb":
        raise ValueError("元数据指纹不一致")
    cache = torch.load(args.features, map_location="cpu")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    ids = plan["train_ids"][:24]
    def view(name):
        values = [cache[(name, int(value), 0)] for value in ids]
        return FeatureCache(torch.tensor(ids), torch.stack([v[0] for v in values]),
            torch.stack([v[1] for v in values]), torch.stack([v[2] for v in values]), name, "real_heading_cache")
    ground, satellite = view("ground"), view("satellite")
    del cache
    scores = ground.global_features @ satellite.global_features.T
    geography = GeographicCandidates(args.metadata, ids, 50.0, 2.0)
    records = []
    common = None
    for variant in VARIANTS:
        config = configuration(variant, args.metadata)
        config["pair_group_size"] = 4
        torch.manual_seed(42)
        model = RegionMatcher(config)
        if common is None:
            common = copy.deepcopy(model.state_dict())
        for name, parameter in model.state_dict().items():
            if name in common and not name.startswith("scoring."):
                torch.testing.assert_close(parameter, common[name], rtol=0, atol=0)
        g = model.encode(*ground.select([0, 1], "cpu"), "ground")
        s = model.encode(*satellite.select([0, 1], "cpu"), "satellite")
        model.eval()
        if variant == "E":
            initial_result = rerank(model, ground, satellite, scores, config, "cpu")
            initial_state = copy.deepcopy(model.state_dict())
        with torch.no_grad():
            expected = model.score_pairs(g, s)[0]
        if variant == "A":
            original = LocalMatcher(config).eval()
            original.load_state_dict(model.state_dict(), strict=True)
            with torch.no_grad():
                torch.testing.assert_close(expected, original.score_pairs(g, s)[0], rtol=0, atol=0)
            old_local, old_fusion, old_info = direction_losses(model, ground, satellite, [0, 1],
                ranked_candidates(scores, satellite.ids, 20), scores, config, "cpu", random.Random(44))
            new_loss, new_info = direction_loss(model, ground, satellite, [0, 1],
                ranked_candidates(scores, satellite.ids, 20), scores, config, "cpu", random.Random(44), geography)
            torch.testing.assert_close(new_loss, 0.5 * old_local + 0.5 * old_fusion, rtol=0, atol=1e-7)
            assert old_info["candidate_ids"] == new_info["candidate_ids"]
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0005)
        model.train()
        losses = []
        for query, reference, matrix in ((ground, satellite, scores), (satellite, ground, scores.T)):
            optimizer.zero_grad(set_to_none=True)
            loss, info = direction_loss(model, query, reference, [0, 1],
                ranked_candidates(matrix, reference.ids, 20), matrix, config, "cpu", random.Random(44), geography)
            if not torch.isfinite(loss):
                raise FloatingPointError("检查损失非有限")
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
                    raise AssertionError(f"检查梯度缺失或非有限: {name}")
            assert all(len(row) == 12 and len(set(row)) == 12 for row in info["candidate_ids"])
            assert [row[0] for row in info["candidate_ids"]] == ids[:2]
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            g = model.encode(*ground.select([0, 1], "cpu"), "ground")
            s = model.encode(*satellite.select([0, 1], "cpu"), "satellite")
            before = model.score_pairs(g, s)[0]
        torch.save(model.state_dict(), args.output / f"{variant}.pth")
        restored = RegionMatcher(config)
        restored.load_state_dict(torch.load(args.output / f"{variant}.pth", map_location="cpu"), strict=True)
        restored.eval()
        with torch.no_grad():
            rg = restored.encode(*ground.select([0, 1], "cpu"), "ground")
            rs = restored.encode(*satellite.select([0, 1], "cpu"), "satellite")
            torch.testing.assert_close(before, restored.score_pairs(rg, rs)[0], rtol=0, atol=0)
        record = {"variant": variant, "bidirectional_losses": losses, "reload_verified": True,
                  "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
        if variant == "E":
            # 用真实 backbone 权重和真实查询排名验证最佳轮次选择及成绩相同的处理。
            saved_global = torch.load("/scratch/liuzeyu/heyinxi/runs/geo_partial_match_fixed40-train-4316915/output/best_fusion.pth",
                                      map_location="cpu")["global"]
            backbone = TimmModel("convnext_base.fb_in22k_ft_in1k_384", pretrained=False, img_size=384).eval()
            backbone.load_state_dict(saved_global, strict=True)
            selection_output = args.output / "selection"
            selection_output.mkdir()
            selector = BestFusionCheckpoint(selection_output, config, {})
            model.load_state_dict(initial_state, strict=True)
            assert selector.consider(0, backbone, model, initial_result, {}, ids)
            model.load_state_dict(restored.state_dict(), strict=True)
            trained_result = rerank(model, ground, satellite, scores, config, "cpu")
            selector.consider(1, backbone, model, trained_result, {}, ids)
            expected_epoch = 1 if trained_result["metrics"]["R@1"] > initial_result["metrics"]["R@1"] else 0
            winner = trained_result if expected_epoch else initial_result
            assert not selector.consider(2, backbone, model, winner, {}, ids)
            selected = torch.load(selection_output / "best_fusion.pth", map_location="cpu")
            assert selected["epoch"] == expected_epoch
            assert selected["metrics"] == winner["metrics"]
            for name, value in saved_global.items():
                torch.testing.assert_close(selected["global"][name], value, rtol=0, atol=0)
            restored.load_state_dict(selected["local"], strict=True)
            restored_result = rerank(restored, ground, satellite, scores, config, "cpu")
            assert restored_result["ranks"] == winner["ranks"]
            assert restored_result["metrics"] == winner["metrics"]
            record["best_selection_verified"] = True
            record["selection_actual_r1"] = [initial_result["metrics"]["R@1"], trained_result["metrics"]["R@1"]]
            del backbone, selected, saved_global
        records.append(record)
        print(json.dumps(record), flush=True)
    write_json(args.output / "result.json", {"checks": records, "real_ids": ids,
        "metadata_sha256": sha256(args.metadata), "source_plan": str(args.plan)})


if __name__ == "__main__":
    main()
