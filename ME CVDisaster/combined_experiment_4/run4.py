import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"combined_experiment_3"))

from data import Bank, split
from evaluate import index, predict
from model import CONFIG, TINY_SHA, parallel, Joint
from run import fingerprint, resources, save
from train import groups, optimizers
from weighting import step
from margin import diagnostics


def train_epoch(net, bank, opts, epoch, epochs, check):
    start = time.monotonic()
    scores, candidates, _, gallery = index(net, bank)
    records = ([], [])
    duration = time.monotonic()-start
    net.train()
    # 与实验三一样按需生成批次，保持难负样本采样与图像增强的随机调用顺序。
    batches = bank.batches(scores, epoch)
    per_epoch = 1 if check else (len(bank.rows)+63)//64
    if check:
        batches = [next(batches)[:2]]
    seen, reports = [], []
    for j, ids in enumerate(batches):
        seen.extend(ids.tolist())
        with torch.no_grad():
            queries = torch.cat([parallel(net.geo, bank.read(chunk, 0)) for chunk in ids.split(8)])
            fresh = (queries.cpu() @ gallery.T).argsort(dim=1, descending=True, stable=True)[:, :20]
            changed = int((fresh[:, 0] != candidates[ids, 0]).sum())
            candidates[ids] = fresh
        report = step(net, opts, bank, ids, candidates, epoch*per_epoch+j,
                      epochs*per_epoch, per_epoch, check, records)
        report["changed_top1"] = changed
        reports.append(report)
        print(epoch+1, j+1, report, flush=True)
    if not check and sorted(seen) != list(range(len(bank.rows))):
        raise ValueError("查询覆盖异常")
    if bank.device.type == "cuda" and min(torch.cuda.max_memory_allocated(i) for i in range(2)) == 0:
        raise RuntimeError("双卡计算异常")
    return dict(epoch=epoch+1, seconds=time.monotonic()-start, index_seconds=duration,
                margin=diagnostics(*records),
                queries=len(seen), steps=reports)


def run(args):
    cv2.setNumThreads(1)
    cpu = args.mode == "check"
    if not cpu and torch.cuda.device_count() != 2:
        raise RuntimeError("要求两张可见 GPU")
    device = torch.device("cpu" if cpu else "cuda:0")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, valid = split(args.data, args.mode == "final", cpu)
    epochs = 2 if cpu else 30
    source = fingerprint()
    for path in (HERE/"run4.py", HERE/"weighting.py", HERE/"margin.py"):
        source[str(path.relative_to(HERE.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
    config = dict(experiment=4, objective="joint_margin", mode=args.mode, epochs=epochs, seed=args.seed,
                  data=str(args.data.resolve()), train_ids=sorted(train), eval_ids=sorted(valid),
                  source=source, cvusa=CONFIG["cvusa_sha256"], imagenet=TINY_SHA,
                  torch=str(torch.__version__), batch_size=2 if cpu else 64,
                  gpus=0 if cpu else 2, num_workers=1, prefetch_factor=1, rho=.25)
    out = args.output
    out.mkdir(parents=True)
    (out/"run.json").write_text(json.dumps(dict(config, resume=str(args.resume),
                                commit=os.getenv("CVDISASTER_COMMIT")), indent=2))
    net = Joint(args.cvusa, args.weights).to(device)
    opts = optimizers(net)
    params = [p for group in groups(net) for p in group]
    if len(params) != len(set(params)) or set(params) != set(net.parameters()):
        raise ValueError("参数分组错误")
    print("parameters", sum(p.numel() for p in params), flush=True)
    history = []
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        if state["config"] != config or not 1 <= state["epoch"] <= epochs:
            raise ValueError("恢复配置不符")
        history = state["history"]
        if len(history) != state["epoch"]:
            raise ValueError("训练轮次记录不符")
        net.load_state_dict(state["model"])
        for opt, saved in zip(opts, state["opts"], strict=True):
            opt.load_state_dict(saved)
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["rng"])
        if not cpu:
            torch.cuda.set_rng_state_all(state["cuda"])
        del state
    if len(history) < epochs:
        with torch.random.fork_rng(devices=[]):
            bank = Bank(args.data, train, device)
        for epoch in range(len(history), epochs):
            resources(epoch+1, device)
            history.append(train_epoch(net, bank, opts, epoch, epochs, cpu))
            save(out/"latest.pth", dict(config=config, epoch=epoch+1, history=history,
                 model=net.state_dict(), opts=[o.state_dict() for o in opts], rng=torch.get_rng_state(),
                 python=random.getstate(), numpy=np.random.get_state(),
                 cuda=[] if cpu else torch.cuda.get_rng_state_all()))
            resources(f"saved-{epoch+1}", device)
        del bank
    (out/"history.json").write_text(json.dumps(history, allow_nan=False))
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    del opt, opts
    save(out/"final.pth", net.state_dict())
    net.load_state_dict(torch.load(out/"final.pth", map_location="cpu"))
    resources("evaluation", device)
    metrics = predict(net, Bank(args.data, valid, device), out, args.data/"02_Position/CVIAN_position.geojson")
    if args.mode == "dev":
        os.link(out/"final.pth", out/"best.pth")
    result = "check.json" if cpu else "result.json"
    (out/result).write_text(json.dumps(dict(config=config, metrics=metrics), indent=2, allow_nan=False))
    print("JOINT4_OK", args.mode, metrics["retrieved"]["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("data", "weights", "cvusa", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--mode", choices=("check", "dev", "final"), required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
