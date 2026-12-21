import argparse
import json
import math
import os
from pathlib import Path
import time

import pandas as pd
import torch
from torch.cuda.amp import GradScaler
from transformers import get_cosine_schedule_with_warmup

from model import LocalReview
from retrieval import collect, evaluate, train_review
from checkpointing import BestFusionCheckpoint
from geolocalization import REPOSITORY
from geolocalization.data import make_datasets, make_loaders, shuffle_training
from geolocalization.local_cache import IsolatedRandomState
from geolocalization.local_matching import LocalMatcher, create_local_optimizer
from geolocalization.partial_experiment import (
    reproduction_configuration, build_global, cached_global_evaluation, model_fingerprint,
    train_local_epoch, cpu_state)
from geolocalization.runtime import (
    initialize, environment, new_output, require_compute_node, sha256, write_json, read_config, memory_usage)
from sample4geo.loss import InfoNCE
from sample4geo.trainer import train as author_train


BASE = REPOSITORY / "ME CVDisaster/geo_experiment_1"


def configuration():
    config = read_config(BASE / "configs/geo_partial_match_fixed40.json")
    config.update(experiment="geo_experiment_2", variant="local_review", review_limit=0.05,
                  review_penalty=0.1, review_lr=0.0005, checkpoint_selection="best_fusion_r1")
    return config


def internal_root(config, output):
    split = read_config(Path(__file__).parent / "diagnostics/split_probe.json")
    source = Path(config["data_root"])
    if sha256(source / "train_60.csv") != split["train_split_sha256"] or split["seed"] != config["seed"]:
        raise ValueError("内部划分来源不一致")
    pairs = pd.read_csv(source / "train_60.csv", header=None)
    pairs.index = [int(Path(path).stem) for path in pairs[0]]
    train, val = split["training_ids"], split["validation_ids"]
    if (len(set(train)) != 1670 or len(set(val)) != 538 or set(train) & set(val)
            or not pairs.index.is_unique or len(train) != 1670 or len(val) != 538):
        raise ValueError("内部划分数量或唯一性错误")
    root = output / "internal_data"
    root.mkdir()
    for name in ("01_Satellite", "00_SVI_aligned"):
        (root / name).symlink_to(source / name, target_is_directory=True)
    for name, ids in (("train_60", train), ("val_60", val)):
        pairs.loc[ids].to_csv(root / (name + ".csv"), index=False, header=False)
    return str(root)


def run(config, output):
    original = reproduction_configuration(config)
    backend = initialize(config["seed"])
    model = build_global(config, original)
    global_model = torch.nn.DataParallel(model, device_ids=list(original.gpu_ids)).to(original.device)
    data_config = dict(config)
    if config["internal"]:
        data_config["data_root"] = internal_root(config, output)
    datasets, manifest, transforms = make_datasets(data_config, model.get_config())
    expected = read_config(BASE / "results/4316915/run.json")
    if not config["internal"] and manifest != expected["split_manifest"]:
        raise ValueError("正式数据清单与实验一不一致")
    if json.loads(json.dumps(transforms)) != expected["transforms"]:
        raise ValueError("预处理与实验一不一致")
    loaders = make_loaders(datasets, config)
    criterion = InfoNCE(torch.nn.CrossEntropyLoss(label_smoothing=original.label_smoothing), device=original.device)
    optimizer = torch.optim.AdamW(global_model.parameters(), lr=original.lr)
    schedule_steps = len(loaders["train"]) * original.epochs
    warmup_steps = len(loaders["train"]) * original.warmup_epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, schedule_steps)
    scaler = GradScaler(init_scale=1024.0)
    with IsolatedRandomState():
        torch.manual_seed(config["module_init_seed"])
        local = LocalMatcher(config).to(original.device)
        local_optimizer = create_local_optimizer(local, config)
        local_scheduler = get_cosine_schedule_with_warmup(local_optimizer, warmup_steps, schedule_steps)
        local_scaler = GradScaler(init_scale=config["grad_scaler_init"])
        review = LocalReview(config).to(original.device)
        review_optimizer = torch.optim.AdamW(review.parameters(), lr=config["review_lr"], weight_decay=0.01)
    record = {"config": config, "environment": environment(), "backend": backend,
              "split_manifest": manifest, "transforms": transforms,
              "initial_global_sha256": model_fingerprint(model), "initial_local_sha256": model_fingerprint(local),
              "review_parameters": sum(p.numel() for p in review.parameters()),
              "source_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}}
    if record["initial_global_sha256"] != expected["initial_global_sha256"]:
        raise ValueError("全局模型初始参数与实验一不一致")
    initial_g, initial_s, initial_test, _ = cached_global_evaluation(
        original, global_model, loaders, "test", "initial", config)
    record["initial_global_test"] = initial_test["metrics"]
    del initial_g, initial_s, initial_test
    train_g, train_s, train_result, neighbours = cached_global_evaluation(
        original, global_model, loaders, "train", "initial", config)
    record["initial_global_train"] = train_result["metrics"]
    write_json(output / "run.json", record)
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
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError("全局训练损失非有限")
            global_rows.append(value)

        loss = author_train(original, global_model, loaders["train"], criterion, optimizer,
            scheduler, scaler, step_callback=record_global)
        global_step += len(global_rows)
        test_g, test_s, test_result, _ = cached_global_evaluation(
            original, global_model, loaders, "test", f"epoch{epoch}", config)
        train_g, train_s, train_result, neighbours = cached_global_evaluation(
            original, global_model, loaders, "train", f"epoch{epoch}", config)
        shuffle_training(datasets["train"], neighbours, config)
        before = model_fingerprint(model)
        with IsolatedRandomState():
            rows, local_step = train_local_epoch(local, (train_g, train_s), train_result, ids, config,
                local_optimizer, local_scheduler, local_scaler, epoch, local_step, output)
            if len(rows) != len(global_rows) or any(row["loss"] is None for row in rows):
                raise AssertionError("基础训练步数或损失异常")
            local_before = model_fingerprint(local)
            train_batch = collect(local, train_g, train_s, train_result["scores"], config, original.device)
            stats = train_review(review, review_optimizer, train_batch, config, epoch)
            del train_batch
            evaluation_start = time.perf_counter()
            batch = collect(local, test_g, test_s, test_result["scores"], config, original.device)
            result = evaluate(review, batch, len(test_s.ids))
            evaluation_seconds = time.perf_counter() - evaluation_start
            del batch
        if model_fingerprint(model) != before or model_fingerprint(local) != local_before:
            raise AssertionError("复核训练影响了基础模型")
        improved = best.consider(epoch, model, local, review, result, test_result["metrics"], test_g.ids.tolist())
        write_json(output / f"queries_epoch_{epoch}.json", {"ids": test_g.ids.tolist(), **result})
        history.append({"epoch": epoch, "global_step": global_step, "local_step": local_step,
                        "sample_ids": ids, "global_loss": loss, "global_steps": global_rows,
                        "global_metrics": test_result["metrics"], "review_training": stats,
                        "fusion_metrics": result["metrics"], "base_metrics": result["base_metrics"],
                        "changes": result["changes"], "best_updated": improved,
                        "repaired": result["repaired"], "harmed": result["harmed"],
                        "blocked": result["blocked"], "protected": result["protected"],
                        "global_sha256": before, "local_sha256": local_before,
                        "evaluation_seconds": evaluation_seconds, "seconds": time.perf_counter() - started})
        write_json(output / "history.json", history)
        print(epoch, result["base_metrics"], result["metrics"], result["changes"], flush=True)
        torch.save({"architecture": "geo2_local_review", "config": config, "split_manifest": manifest,
            "epoch": epoch, "global": cpu_state(model), "local": cpu_state(local), "review": cpu_state(review),
            "review_optimizer": review_optimizer.state_dict(), "global_optimizer": optimizer.state_dict(),
            "local_optimizer": local_optimizer.state_dict(), "global_scheduler": scheduler.state_dict(),
            "local_scheduler": local_scheduler.state_dict(), "global_scaler": scaler.state_dict(),
            "local_scaler": local_scaler.state_dict()}, output / "last.pth")
        del train_g, train_s, train_result, test_g, test_s, test_result, result
    with IsolatedRandomState():
        saved = torch.load(output / "best_fusion.pth", map_location="cpu")
        model.load_state_dict(saved["global"], strict=True)
        local.load_state_dict(saved["local"], strict=True)
        review.load_state_dict(saved["review"], strict=True)
        ground, satellite, global_result, _ = cached_global_evaluation(
            original, global_model, loaders, "test", "reload_best_fusion", config)
        batch = collect(local, ground, satellite, global_result["scores"], config, original.device)
        result = evaluate(review, batch, len(satellite.ids))
        expected_queries = read_config(output / "best_queries.json")
        for name in ("ranks", "top1_ids", "metrics", "base_ranks", "review_ids", "changes"):
            if result[name] != expected_queries[name]:
                raise AssertionError(f"最佳模型保存读取后不一致: {name}")
        if global_result["metrics"] != saved["global_metrics"]:
            raise AssertionError("最佳模型全局评价不一致")
    write_json(output / "queries.json", {"ids": ground.ids.tolist(), **result})
    base_best = max(row["base_metrics"]["R@1"] for row in history)
    summary = {"variant": config["variant"], "seed": config["seed"], "internal": config["internal"],
        "checkpoint_selection": "best_fusion_r1", "best_fusion_epoch": saved["epoch"],
        "training_epochs": original.epochs, "metrics": result["metrics"], "base_best_r1": base_best,
        "base_metrics": result["base_metrics"], "global_metrics": global_result["metrics"],
        "changes": result["changes"], "repaired": result["repaired"], "harmed": result["harmed"],
        "global_top20_recall": result["global_topk_recall"], "checkpoint_reload_verified": True,
        "memory": memory_usage(), "checkpoint_sha256": sha256(output / "best_fusion.pth")}
    write_json(output / "result.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--internal", action="store_true")
    args = parser.parse_args()
    require_compute_node()
    revision = os.environ["CVDISASTER_COMMIT"]
    if len(revision) != 40 or any(value not in "0123456789abcdef" for value in revision):
        raise ValueError("需要完整 Git 提交号")
    config = configuration()
    config["internal"] = args.internal
    run(config, new_output(args.output))


if __name__ == "__main__":
    main()
