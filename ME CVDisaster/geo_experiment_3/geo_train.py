import json
from pathlib import Path
import sys

import torch
from torch.cuda.amp import GradScaler
from transformers import get_cosine_schedule_with_warmup

from candidate import BASE, CandidateMatcher, configuration
from geolocalization.data import make_datasets, make_loaders, shuffle_training
from geolocalization.local_cache import IsolatedRandomState
from geolocalization.local_matching import create_local_optimizer
from geolocalization.local_retrieval import rerank
from geolocalization.partial_experiment import (
    reproduction_configuration, build_global, cached_global_evaluation, train_local_epoch,
    model_fingerprint, save_checkpoint, author_train, InfoNCE)
from geolocalization.runtime import initialize, environment, new_output, require_compute_node, write_json


def run(output):
    config = configuration()
    original = reproduction_configuration(config)
    initialize(42)
    model = build_global(config, original)
    network = torch.nn.DataParallel(model, device_ids=[0, 1]).to(original.device)
    datasets, manifest, transforms = make_datasets(config, model.get_config())
    reference = json.loads((BASE / "results/4316915/run.json").read_text(encoding="utf-8"))
    if manifest != reference["split_manifest"] or json.loads(json.dumps(transforms)) != reference["transforms"]:
        raise ValueError("划分或预处理与实验一不同")
    loaders = make_loaders(datasets, config)
    steps = len(loaders["train"])
    loss_fn = InfoNCE(torch.nn.CrossEntropyLoss(label_smoothing=original.label_smoothing), device=original.device)
    opt = torch.optim.AdamW(network.parameters(), lr=original.lr)
    scheduler = get_cosine_schedule_with_warmup(opt, steps, steps * 10)
    scaler = GradScaler(init_scale=1024.)
    with IsolatedRandomState():
        torch.manual_seed(42)
        local = CandidateMatcher(config).to(original.device)
        second = create_local_optimizer(local, config)
        schedule = get_cosine_schedule_with_warmup(second, steps, steps * 10)
        scale = GradScaler(init_scale=1024.)
    write_json(output / "run.json", dict(config=config, environment=environment(), split_manifest=manifest,
               transforms=transforms, initial_global_sha256=model_fingerprint(model)))

    def evaluate(split, tag):
        return cached_global_evaluation(original, network, loaders, split, tag, config)

    evaluate("test", "initial")
    shuffle_training(datasets["train"], evaluate("train", "initial")[3], config)
    history, best, count = [], -1, 0
    for epoch in range(1, 11):
        ids = [int(v) for v in datasets["train"].samples]
        loss = author_train(original, network, loaders["train"], loss_fn, opt, scheduler, scaler)
        if not torch.isfinite(torch.as_tensor(loss)):
            raise FloatingPointError("全局损失异常")
        g, s, result, _ = evaluate("test", str(epoch))
        tg, ts, training, neighbours = evaluate("train", str(epoch))
        shuffle_training(datasets["train"], neighbours, config)
        fingerprint = model_fingerprint(model)
        with IsolatedRandomState():
            rows, count = train_local_epoch(local, (tg, ts), training, ids, config, second, schedule,
                                            scale, epoch, count, output)
            scored = rerank(local, g, s, result["scores"], config, original.device)
        if len(rows) != (len(ids) + 63) // 64 or model_fingerprint(model) != fingerprint:
            raise RuntimeError("局部更新次数或全局权重检查失败")
        if scored["metrics"]["R@1"] > best:
            best = scored["metrics"]["R@1"]
            save_checkpoint(output / "best_fusion.pth", network, local, config, manifest,
                            epoch, count, count, scored["metrics"])
            write_json(output / "best_queries.json", {"ids": g.ids.tolist(), **scored})
        history.append(dict(epoch=epoch, sample_ids=ids, global_sha256=fingerprint,
                            global_metrics=result["metrics"], fusion_metrics=scored["metrics"]))
        write_json(output / "history.json", history)
        print(epoch, scored["metrics"], flush=True)
        del tg, ts, g, s, training, result
    saved = torch.load(output / "best_fusion.pth", map_location="cpu")
    model.load_state_dict(saved["global"])
    local.load_state_dict(saved["local"])
    g, s, result, _ = evaluate("test", "reload")
    check = rerank(local, g, s, result["scores"], config, original.device)
    expected = json.loads((output / "best_queries.json").read_text())
    if check["ranks"] != expected["ranks"] or check["top1_ids"] != expected["top1_ids"]:
        raise RuntimeError("最佳模型复评不一致")
    write_json(output / "result.json", dict(epoch=saved["epoch"], metrics=check["metrics"],
               repaired=check["repaired"], harmed=check["harmed"], checkpoint_reload_verified=True))


if __name__ == "__main__":
    require_compute_node()
    run(new_output(Path(sys.argv[1])))
