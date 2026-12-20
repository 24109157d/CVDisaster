import argparse
import json
import math
import os
from pathlib import Path
import random
import time

from model import RegionMatcher
from retrieval import GeographicCandidates, direction_loss
from checkpointing import BestFusionCheckpoint
import torch
from torch.cuda.amp import GradScaler, autocast
from transformers import get_cosine_schedule_with_warmup

from geolocalization import REPOSITORY
from geolocalization.data import make_datasets, make_loaders, shuffle_training
from geolocalization.local_cache import IsolatedRandomState, ranked_candidates
from geolocalization.local_matching import create_local_optimizer
from geolocalization.local_retrieval import rerank
from geolocalization.partial_experiment import (
    reproduction_configuration, build_global, cached_global_evaluation, model_fingerprint, cpu_state)
from geolocalization.runtime import initialize, environment, new_output, require_compute_node, sha256, write_json
from sample4geo.loss import InfoNCE
from sample4geo.trainer import train as author_train


VARIANTS = {
    "A": (False, 0.0, False, False),
    "B": (True, 0.0, False, False),
    "C": (True, 0.1, False, False),
    "D": (False, 0.0, True, False),
    "E": (True, 0.1, True, False),
    "F": (False, 0.0, False, True),
}


def configuration(variant, metadata):
    path = REPOSITORY / "ME CVDisaster/geo_experiment_1/configs/geo_partial_match_fixed40.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    region, weight, geographic, capacity = VARIANTS[variant]
    config.update(variant=variant, region_enabled=region, region_loss_weight=weight,
                  geographic_enabled=geographic, capacity_control=capacity,
                  metadata=str(metadata), geographic_scale_m=50.0, sequence_weight=2.0,
                  checkpoint_selection="best_fusion_r1", experiment="geo_experiment_2")
    return config


def local_epoch(model, ground, satellite, scores, ids, config, optimizer, scheduler, scaler,
                epoch, output, geography):
    device = next(model.parameters()).device
    g_top = ranked_candidates(scores, satellite.ids, config["rerank_candidates"])
    s_top = ranked_candidates(scores.T, ground.ids, config["rerank_candidates"])
    rngs = [random.Random(config["seed"] + 2 * epoch + offset) for offset in (0, 1)]
    g_indices, s_indices = ground.indices(ids), satellite.indices(ids)
    model.train()
    steps = 0
    with (output / f"local_epoch_{epoch}.jsonl").open("w", encoding="utf-8") as stream:
        for start in range(0, len(ids), config["local_query_batch_size"]):
            stop = start + config["local_query_batch_size"]
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=config["mixed_precision"]):
                first, g_info = direction_loss(model, ground, satellite, g_indices[start:stop], g_top,
                    scores, config, device, rngs[0], geography)
                second, s_info = direction_loss(model, satellite, ground, s_indices[start:stop], s_top,
                    scores.T, config, device, rngs[1], geography)
                loss = (first + second) / 2
            if not torch.isfinite(loss):
                raise FloatingPointError("局部损失包含非有限值")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
                    raise FloatingPointError(f"局部梯度缺失或非有限: {name}")
            torch.nn.utils.clip_grad_value_(model.parameters(), config["clip_grad"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            steps += 1
            record = {"epoch": epoch, "batch": steps, "loss": float(loss.detach()),
                      "query_ids": ids[start:stop], "ground": g_info, "satellite": s_info}
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            print(f"局部训练 epoch={epoch} batch={steps} loss={record['loss']:.6f}", flush=True)
    return steps


def run(config, output):
    original = reproduction_configuration(config)
    backend = initialize(config["seed"])
    model = build_global(config, original)
    global_model = torch.nn.DataParallel(model, device_ids=list(original.gpu_ids)).to(original.device)
    datasets, manifest, transforms = make_datasets(config, model.get_config())
    expected = json.loads((REPOSITORY / "ME CVDisaster/geo_experiment_1/results/4316915/run.json").read_text(encoding="utf-8"))
    if manifest != expected["split_manifest"]:
        raise ValueError("数据清单与实验一不一致")
    loaders = make_loaders(datasets, config)
    criterion = InfoNCE(torch.nn.CrossEntropyLoss(label_smoothing=original.label_smoothing), device=original.device)
    optimizer = torch.optim.AdamW(global_model.parameters(), lr=original.lr)
    schedule_steps = len(loaders["train"]) * original.epochs
    warmup_steps = len(loaders["train"]) * original.warmup_epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, schedule_steps)
    scaler = GradScaler(init_scale=1024.0)
    with IsolatedRandomState():
        torch.manual_seed(config["module_init_seed"])
        local = RegionMatcher(config).to(original.device)
        local_optimizer = create_local_optimizer(local, config)
        local_scheduler = get_cosine_schedule_with_warmup(local_optimizer, warmup_steps, schedule_steps)
        local_scaler = GradScaler(init_scale=config["grad_scaler_init"])
    geography = None
    if config["geographic_enabled"]:
        geography = GeographicCandidates(Path(config["metadata"]), datasets["train_ground"].label,
            config["geographic_scale_m"], config["sequence_weight"])
    run_record = {"config": config, "environment": environment(), "backend": backend,
                  "split_manifest": manifest, "transforms": transforms,
                  "initial_global_sha256": model_fingerprint(model),
                  "initial_local_sha256": model_fingerprint(local),
                  "local_trainable_parameters": sum(p.numel() for p in local.parameters() if p.requires_grad),
                  "metadata_sha256": sha256(config["metadata"]) if geography else None,
                  "source_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}}
    write_json(output / "run.json", run_record)
    # 保留实验一全局评价调用顺序，确保 DataLoader 消耗随机状态的顺序一致。
    initial_g, initial_s, initial_test, _ = cached_global_evaluation(
        original, global_model, loaders, "test", "initial", config)
    run_record["initial_global_test"] = initial_test["metrics"]
    write_json(output / "run.json", run_record)
    del initial_g, initial_s, initial_test
    train_g, train_s, train_result, neighbours = cached_global_evaluation(
        original, global_model, loaders, "train", "initial", config)
    shuffle_training(datasets["train"], neighbours, config)
    del train_g, train_s, train_result
    history = []
    best = BestFusionCheckpoint(output, config, manifest)
    global_step = local_step = 0
    for epoch in range(1, original.epochs + 1):
        started = time.perf_counter()
        ids = [int(value) for value in datasets["train"].samples]
        global_rows = []
        def record_global(loss, ground, satellite):
            if not torch.isfinite(loss):
                raise FloatingPointError("全局训练损失非有限")
            global_rows.append(float(loss.detach()))
        loss = author_train(original, global_model, loaders["train"], criterion, optimizer,
            scheduler, scaler, step_callback=record_global)
        if not math.isfinite(loss):
            raise FloatingPointError("全局轮次损失非有限")
        global_step += len(global_rows)
        test_g, test_s, test_result, _ = cached_global_evaluation(
            original, global_model, loaders, "test", f"epoch{epoch}", config)
        train_g, train_s, train_result, neighbours = cached_global_evaluation(
            original, global_model, loaders, "train", f"epoch{epoch}", config)
        shuffle_training(datasets["train"], neighbours, config)
        before = model_fingerprint(model)
        with IsolatedRandomState():
            steps = local_epoch(local, train_g, train_s, train_result["scores"], ids, config,
                local_optimizer, local_scheduler, local_scaler, epoch, output, geography)
            result = rerank(local, test_g, test_s, test_result["scores"], config, original.device)
        if model_fingerprint(model) != before or steps != len(global_rows):
            raise AssertionError("局部训练改变全局参数或更新次数不一致")
        local_step += steps
        improved = best.consider(epoch, model, local, result, test_result["metrics"], test_g.ids.tolist())
        write_json(output / f"queries_epoch_{epoch}.json", {"ids": test_g.ids.tolist(), **result})
        print(json.dumps({"epoch": epoch, "fusion_metrics": result["metrics"],
            "best_fusion_epoch": best.epoch, "best_fusion_r1": best.score}), flush=True)
        history.append({"epoch": epoch, "global_step": global_step, "local_step": local_step,
                        "sample_ids": ids, "global_loss": loss, "global_steps": global_rows,
                        "global_metrics": test_result["metrics"],
                        "fusion_metrics": result["metrics"], "best_updated": improved,
                        "repaired": result["repaired"], "harmed": result["harmed"],
                        "global_sha256": before, "seconds": time.perf_counter() - started})
        write_json(output / "history.json", history)
        # 末轮状态用于记录训练终点，最佳融合模型独立保存。
        torch.save({"architecture": "geo2_region_retrieval", "config": config, "split_manifest": manifest,
            "epoch": epoch, "global": cpu_state(model), "local": cpu_state(local),
            "global_optimizer": optimizer.state_dict(), "local_optimizer": local_optimizer.state_dict(),
            "global_scheduler": scheduler.state_dict(), "local_scheduler": local_scheduler.state_dict(),
            "global_scaler": scaler.state_dict(), "local_scaler": local_scaler.state_dict()}, output / "last.pth")
        del train_g, train_s, train_result, test_g, test_s, test_result, result
    with IsolatedRandomState():
        saved = torch.load(output / "best_fusion.pth", map_location="cpu")
        model.load_state_dict(saved["global"], strict=True)
        local.load_state_dict(saved["local"], strict=True)
        ground, satellite, global_result, _ = cached_global_evaluation(
            original, global_model, loaders, "test", "reload_best_fusion", config)
        result = rerank(local, ground, satellite, global_result["scores"], config, original.device)
        expected = json.loads((output / "best_queries.json").read_text(encoding="utf-8"))
        for name in ("ranks", "top1_ids", "metrics"):
            if result[name] != expected[name]:
                raise AssertionError(f"最佳模型保存读取后不一致: {name}")
        if global_result["metrics"] != saved["global_metrics"]:
            raise AssertionError("最佳模型全局评价不一致")
    write_json(output / "queries.json", {"ids": ground.ids.tolist(), **result})
    write_json(output / "result.json", {"variant": config["variant"], "seed": config["seed"],
        "checkpoint_selection": "best_fusion_r1", "epoch": saved["epoch"],
        "best_fusion_epoch": saved["epoch"], "training_epochs": original.epochs,
        "metrics": result["metrics"], "global_metrics": global_result["metrics"],
        "repaired": result["repaired"], "harmed": result["harmed"],
        "global_top20_recall": result["global_topk_recall"], "checkpoint_reload_verified": True,
        "checkpoint_sha256": sha256(output / "best_fusion.pth")})
    print(json.dumps(result["metrics"]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    require_compute_node()
    # 同一 Slurm 数组更新待运行源码时，以同步生成的提交记录保存实际代码版本。
    revision = (Path(__file__).parent / "SOURCE_COMMIT").read_text(encoding="utf-8").strip()
    if len(revision) != 40 or any(value not in "0123456789abcdef" for value in revision):
        raise ValueError("SOURCE_COMMIT 必须包含完整 Git 提交号")
    os.environ["CVDISASTER_COMMIT"] = revision
    run(configuration(args.variant, args.metadata), new_output(args.output))


if __name__ == "__main__":
    main()
