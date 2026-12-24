import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import cv2
import numpy as np
import torch

from data import Bank, split
from evaluate import index, predict
from model import Joint, GEO, ME, parallel, CONFIG, TINY_SHA
from train import optimizers, step, groups


def save(path, value):
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    if path.name == "latest.pth" and path.exists():
        previous = path.with_name("previous.pth")
        if previous.exists():
            previous.unlink()
        os.link(path, previous)
    temp.replace(path)


def resources(stage, device):
    record = {"stage": stage}
    if os.name == "posix":
        import resource
        record["rss_peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record["handles"] = len(os.listdir("/proc/self/fd"))
        record["disk_free"] = shutil.disk_usage(os.environ["TMPDIR"] if "TMPDIR" in os.environ else ".").free
        record["shm_free"] = shutil.disk_usage("/dev/shm").free
    if device.type == "cuda":
        record["gpu_peak"] = [torch.cuda.max_memory_allocated(i) for i in range(2)]
    print(json.dumps(record), flush=True)


def fingerprint():
    files = list(Path(__file__).resolve().parent.glob("*.py"))
    files.extend([GEO/"geolocalization/local_matching.py", GEO/"configs/geo_partial_match_fixed40.json"])
    files.extend(ME.parent/"Author CVDisaster/geolocalization/sample4geo"/name
                 for name in ("model.py", "transforms.py"))
    return {str(path.relative_to(ME.parent)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def run(args):
    started = time.monotonic()
    cv2.setNumThreads(1)
    check = args.mode in ("check", "gpu-check")
    cpu = args.mode == "check"
    if not cpu and torch.cuda.device_count() != 2:
        raise RuntimeError("要求两张可见 GPU")
    device = torch.device("cpu" if cpu else "cuda:0")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, test = split(args.data, args.mode == "final", check)
    if args.mode == "gpu-check":
        development, _ = split(args.data, False, False)
        train = test = dict(list(development.items())[:64])
    epochs = 2 if check else 30
    config = dict(source=fingerprint(), mode=args.mode, seed=args.seed, epochs=epochs,
                  cvusa_sha256=CONFIG["cvusa_sha256"], imagenet_sha256=TINY_SHA,
                  batch_size=2 if cpu else 64, precision="fp32", prefetch_factor=1,
                  train_ids=sorted(train), eval_ids=sorted(test), torch=str(torch.__version__),
                  data=str(args.data.resolve()), gpus=0 if cpu else 2, num_workers=1, rho=.25)
    root = args.output
    root.mkdir(parents=True)
    (root/"run.json").write_text(json.dumps(dict(config, commit=os.getenv("CVDISASTER_COMMIT"),
                                                 resume=str(args.resume)), indent=2))
    resources("start", device)
    model = Joint(args.cvusa, args.weights).to(device)
    print("parameters", [sum(p.numel() for p in group) for group in groups(model)], flush=True)
    opts = optimizers(model)
    params = [p for opt in opts for group in opt.param_groups for p in group["params"]]
    if len(params) != len(set(params)) or set(params) != set(model.parameters()):
        raise ValueError("优化器参数覆盖异常")
    start = 0
    history = []
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        if config != state["config"] or not 1 <= state["epoch"] <= epochs:
            raise ValueError("恢复配置不一致")
        start = state["epoch"]
        history = state["history"]
        model.load_state_dict(state["model"])
        for opt, saved in zip(opts, state["opts"]):
            opt.load_state_dict(saved)
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["rng"])
        if not cpu:
            torch.cuda.set_rng_state_all(state["cuda"])
        del state
    if start < epochs:
        # 数据加载进程使用独立随机数，恢复时不消耗训练随机状态。
        load_start = time.monotonic()
        with torch.random.fork_rng(devices=[]):
            data = Bank(args.data, train, device)
        print("load_seconds", time.monotonic()-load_start, flush=True)
        per_epoch = 1 if check else (len(train)+63)//64
        for epoch in range(start, epochs):
            before = time.monotonic()
            resources(epoch+1, device)
            scores, candidates, _, gallery = index(model, data)
            index_seconds = time.monotonic()-before
            model.train()
            batches = data.batches(scores, epoch)
            if cpu:
                positions = (candidates == torch.arange(len(train))[:, None]).long()
                picked = (positions.float() @ torch.arange(20, 0, -1.).float()).argsort(descending=True)
                batches = [picked[:2]]
            seen = []
            reports = []
            if check:
                tracked = [next(net.parameters()) for net in (model.geo.model.stem, model.matcher.projection2,
                           model.est.street.body, model.est.overhead.body)]
                original = [p.detach().clone() for p in tracked]
            for j, idx in enumerate(batches):
                seen.extend(idx.tolist())
                with torch.no_grad():
                    queries = torch.cat([parallel(model.geo, data.read(ids, 0)) for ids in idx.split(8)])
                    fresh = (queries.cpu() @ gallery.T).argsort(dim=1, descending=True, stable=True)[:, :20]
                    changed = int((fresh[:, 0] != candidates[idx, 0]).sum())
                    candidates[idx] = fresh
                report = step(model, opts, data, idx, candidates, epoch*per_epoch+j, epochs*per_epoch,
                              per_epoch, check)
                report["changed_top1"] = changed
                reports.append(report)
                print(epoch+1, j+1, report, flush=True)
            if check and any(torch.equal(a, b) for a, b in zip(original, tracked)):
                raise RuntimeError("编码器或局部匹配器未更新")
            if not cpu and sorted(seen) != list(range(len(train))):
                raise ValueError("训练样本覆盖错误")
            if not cpu and min(torch.cuda.max_memory_allocated(i) for i in range(2)) == 0:
                raise RuntimeError("双卡计算异常")
            history.append(dict(epoch=epoch+1, seconds=time.monotonic()-before, index_seconds=index_seconds,
                                queries=len(seen), steps=reports))
            save(root/"latest.pth", dict(config=config, history=history, epoch=epoch+1,
                 model=model.state_dict(), opts=[o.state_dict() for o in opts],
                 python=random.getstate(), numpy=np.random.get_state(), rng=torch.get_rng_state(),
                 cuda=[] if cpu else torch.cuda.get_rng_state_all()))
            (root/"history.json").write_text(json.dumps(history, allow_nan=False))
            resources(f"saved-{epoch+1}", device)
        del data
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    del opt, opts
    save(root/"final.pth", model.state_dict())
    model.load_state_dict(torch.load(root/"final.pth", map_location="cpu"))
    resources("evaluation", device)
    metrics = predict(model, Bank(args.data, test, device), root, args.data/"02_Position/CVIAN_position.geojson")
    if args.mode == "dev":
        os.link(root/"final.pth", root/"best.pth")
    name = "check.json" if check else "result.json"
    (root/name).write_text(json.dumps(dict(config=config, metrics=metrics), allow_nan=False, indent=2))
    resources("complete", device)
    print("JOINT3_OK", args.mode, metrics["retrieved"]["counts"], "seconds", time.monotonic()-started, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("data", "weights", "cvusa", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--mode", choices=("check", "gpu-check", "dev", "final"), required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
