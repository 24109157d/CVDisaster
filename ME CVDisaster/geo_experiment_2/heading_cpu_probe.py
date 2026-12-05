import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class HeadingProbe(nn.Module):
    def __init__(self, matcher, evidence_function):
        super().__init__()
        self.matcher = matcher
        self.evidence_function = evidence_function
        self.heading = nn.Sequential(nn.Linear(262, 64), nn.GELU(), nn.Linear(64, 4))

    def pairs(self, ground, satellite):
        local_scores, headings = [], []
        for start in range(0, len(ground), 8):
            g, s = ground[start:start + 8], satellite[start:start + 8]
            for index, layer in enumerate(self.matcher.layers):
                g, s = layer(g, s, cross=index % 2 == 1)
            g = F.normalize(self.matcher.final_projection(g), dim=-1, eps=1e-8)
            s = F.normalize(self.matcher.final_projection(s), dim=-1, eps=1e-8)
            assignment, diagnostics = self.matcher.transport(g, s)
            if not (diagnostics[:, 3] == 1).all():
                raise RuntimeError("部分匹配未收敛")
            evidence, _ = self.evidence_function(g, s, assignment)
            local_scores.append(self.matcher.scoring(evidence).squeeze(1))
            headings.append(self.heading(evidence))
        return torch.cat(local_scores), torch.cat(headings)


def encode(model, cache, view, ids, rotations):
    values = [cache[(view, int(image_id), int(rotation))] for image_id, rotation in zip(ids, rotations)]
    return model.matcher.encode(torch.stack([value[1] for value in values]),
                                torch.stack([value[2] for value in values]), view)


def retrieval_batch(model, cache, query_ids, candidates, ground_rotations, satellite_rotations):
    count = candidates.shape[1]
    ground = encode(model, cache, "ground", query_ids, ground_rotations)
    reference_ids = candidates.reshape(-1)
    reference_rotations = np.repeat(satellite_rotations, count)
    satellite = encode(model, cache, "satellite", reference_ids, reference_rotations)
    ground = ground[:, None].expand(-1, count, -1, -1).reshape(-1, ground.shape[1], ground.shape[2])
    local, heading = model.pairs(ground, satellite)
    local = local.reshape(len(query_ids), count)
    heading = heading.reshape(len(query_ids), count, 4)
    g = torch.stack([cache[("ground", int(value), int(rotation))][0]
                     for value, rotation in zip(query_ids, ground_rotations)])
    s = torch.stack([cache[("satellite", int(value), int(rotation))][0]
                     for value, rotation in zip(reference_ids, reference_rotations)]).reshape(len(query_ids), count, -1)
    global_scores = (g[:, None] * s).sum(2)
    fused = 0.6 * global_scores + 0.4 * local
    target = torch.zeros(len(query_ids), dtype=torch.long)
    loss = 0.5 * F.cross_entropy(local / 0.07, target, label_smoothing=0.1)
    loss = loss + 0.5 * F.cross_entropy(fused / 0.05, target, label_smoothing=0.1)
    return loss, heading[:, 0]


@torch.no_grad()
def evaluate(model, cache, test_ids, source):
    model.eval()
    candidate_ids = source["candidate_ids"]
    reference_ids = np.unique(candidate_ids)
    q = encode(model, cache, "ground", test_ids, np.zeros(len(test_ids), dtype=int))
    references = {}
    for start in range(0, len(reference_ids), 32):
        ids = reference_ids[start:start + 32]
        encoded = encode(model, cache, "satellite", ids, np.zeros(len(ids), dtype=int))
        references.update({int(value): encoded[index] for index, value in enumerate(ids)})
    ranks, predictions = [], []
    for row, query_id in enumerate(test_ids):
        ids = candidate_ids[row]
        satellite = torch.stack([references[int(value)] for value in ids])
        ground = q[row:row + 1].expand(len(ids), -1, -1)
        local, _ = model.pairs(ground, satellite)
        fused = 0.6 * torch.from_numpy(source["global_scores"][row]) + 0.4 * local
        correct = np.flatnonzero(ids == query_id)
        ranks.append(int((fused > fused[int(correct[0])]).sum()) if len(correct) else int(source["global_ranks"][row]))
        id_order = np.argsort(ids, kind="stable")
        winner = id_order[int(torch.argmax(fused[torch.from_numpy(id_order)]))]
        predictions.append(int(ids[winner]))
    ranks = np.asarray(ranks)
    return {"R@1": float((ranks < 1).mean() * 100), "R@5": float((ranks < 5).mean() * 100),
            "R@10": float((ranks < 10).mean() * 100), "correct": int((ranks == 0).sum()),
            "ranks": ranks.tolist(), "predictions": predictions}


@torch.no_grad()
def heading_evaluation(model, cache, ids, mismatch=False):
    model.eval()
    correct, total = 0, 0
    probabilities = []
    for a in range(4):
        for b in range(4):
            for start in range(0, len(ids), 8):
                batch = ids[start:start + 8]
                references = np.roll(ids, 1)[start:start + 8] if mismatch else batch
                ground = encode(model, cache, "ground", batch, np.full(len(batch), b))
                satellite = encode(model, cache, "satellite", references, np.full(len(batch), a))
                _, logits = model.pairs(ground, satellite)
                target = (b - a) % 4
                correct += int((logits.argmax(1) == target).sum())
                total += len(batch)
                probabilities.extend(logits.softmax(1)[:, target].tolist())
    return {"correct": correct, "total": total, "accuracy": correct / total * 100,
            "assigned_rotation_probability": float(np.mean(probabilities))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURMD_NODENAME"):
        raise RuntimeError("方向训练诊断必须在 Slurm 计算节点执行")
    torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    root = args.repository.resolve()
    experiment = root / "ME CVDisaster/geo_experiment_1"
    sys.path.insert(0, str(experiment))
    from geolocalization.data import make_datasets
    from geolocalization.local_cache import StageRecorder
    from geolocalization.local_matching import LocalMatcher, matching_evidence
    from sample4geo.model import TimmModel

    print("依赖加载完成", flush=True)
    checkpoint_sha = sha256(args.checkpoint)
    if checkpoint_sha != "23cf8789b0b04b5e564741972dcaf9c38eef46d16a3037db77c321a513d0bce1":
        raise ValueError("输入 checkpoint 与实验一不一致")
    saved = torch.load(args.checkpoint, map_location="cpu")
    config = copy.deepcopy(saved["config"])
    config["activation_checkpointing"] = False
    backbone = TimmModel("convnext_base.fb_in22k_ft_in1k_384", pretrained=False, img_size=384).eval()
    backbone.load_state_dict(saved["global"], strict=True)
    backbone.requires_grad_(False)
    datasets, manifest, _ = make_datasets(config, backbone.get_config())
    original_run = json.loads((experiment / "results/4316915/run.json").read_text(encoding="utf-8"))
    assert manifest == original_run["split_manifest"]
    rng = np.random.default_rng(20261205)
    train_ids = np.sort(rng.choice(np.asarray(datasets["train_ground"].label), 128, replace=False))
    all_scores = np.load(experiment / "results/4316915/retrieval_scores.npz", allow_pickle=False)
    selected = np.sort(rng.choice(len(all_scores["ids"]), 128, replace=False))
    test_ids = all_scores["ids"][selected]
    assert not set(train_ids.tolist()) & set(test_ids.tolist())
    source = {key: all_scores[key][selected].copy() for key in all_scores.files}
    heading_ids = test_ids[:32]
    plan = {"job_id": os.environ["SLURM_JOB_ID"], "node": socket.gethostname(),
            "checkpoint_sha256": checkpoint_sha, "manifest": manifest,
            "sampling_seed": 20261205, "train_ids": train_ids.tolist(), "test_ids": test_ids.tolist(),
            "heading_ids": heading_ids.tolist(), "train_gallery": 128, "test_gallery": 1649,
            "epochs": 4, "batch_size": 8, "candidates": 8, "seeds": [42, 43, 44],
            "heading_weights": [0.0, 0.1], "local_lr": 0.0001, "heading_lr": 0.001,
            "evaluation": "固定末轮原图评分；冻结原全局检索并复用同一 checkpoint 的完整图库 Top-20。",
            "scope": "已有实验一 checkpoint 的小样本继续训练对照；该 checkpoint 的历史选择曾参考原测试集。"}
    write_json(args.output / "plan.json", plan)

    # 冻结 backbone 后提取真实旋转图片的特征，所有对照复用同一份缓存。
    requests = {"train_ground": {int(value): set(range(4)) for value in train_ids},
                "train_satellite": {int(value): set(range(4)) for value in train_ids},
                "test_ground": {int(value): {0} for value in test_ids},
                "test_satellite": {int(value): {0} for value in np.unique(source["candidate_ids"])}}
    for view in ("test_ground", "test_satellite"):
        for value in heading_ids:
            requests[view].setdefault(int(value), set()).update(range(4))
    cache = {}
    with torch.no_grad():
        for name, mapping in requests.items():
            dataset = datasets[name]
            lookup = {int(value): index for index, value in enumerate(dataset.label)}
            view = "ground" if name.endswith("ground") else "satellite"
            tasks = [(image_id, rotation) for image_id in sorted(mapping) for rotation in sorted(mapping[image_id])]
            with StageRecorder(backbone, view) as recorder:
                for start in range(0, len(tasks), 4):
                    group = tasks[start:start + 4]
                    images = []
                    for image_id, rotation in group:
                        image, label = dataset[lookup[image_id]]
                        assert int(label) == image_id
                        image = (torch.roll(image, -(image.shape[2] // 4) * rotation, dims=2)
                                 if view == "ground" else torch.rot90(image, rotation, dims=(1, 2)))
                        images.append(image)
                    global_raw, stages = recorder.forward(torch.stack(images))
                    global_features = F.normalize(global_raw.float(), dim=-1)
                    for index, (image_id, rotation) in enumerate(group):
                        key = (view, image_id, rotation)
                        assert key not in cache
                        cache[key] = (global_features[index].clone(), stages[0][index].clone(), stages[1][index].clone())
                    if start % 64 == 0:
                        print(f"缓存 {name} {start + len(group)}/{len(tasks)}", flush=True)
    del backbone, datasets
    torch.save(cache, args.output / "features.pth")
    print("缓存提取完成", flush=True)

    # 在固定训练图库中选择全局高分错误候选；全部组别保持相同候选 ID。
    g = torch.stack([cache[("ground", int(value), 0)][0] for value in train_ids])
    s = torch.stack([cache[("satellite", int(value), 0)][0] for value in train_ids])
    similarities = g @ s.T
    candidates = []
    for row, image_id in enumerate(train_ids):
        order = torch.argsort(similarities[row], descending=True, stable=True).tolist()
        negative = [int(train_ids[index]) for index in order if index != row][:7]
        candidates.append([int(image_id)] + negative)
    candidates = np.asarray(candidates)
    assert all(len(set(row)) == 8 for row in candidates.tolist())
    write_json(args.output / "training_candidates.json", candidates.tolist())

    torch.manual_seed(42)
    original = LocalMatcher(config).eval()
    original.load_state_dict(saved["local"], strict=True)
    original.requires_grad_(False)
    check_model = HeadingProbe(copy.deepcopy(original), matching_evidence).eval()
    with torch.no_grad():
        check_ids = train_ids[:2]
        ground = encode(check_model, cache, "ground", check_ids, [0, 0])
        satellite = encode(check_model, cache, "satellite", check_ids, [0, 0])
        expected = original.match(ground, satellite)[0]
        actual = check_model.pairs(ground, satellite)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)
    initial = evaluate(check_model, cache, test_ids, source)
    write_json(args.output / "initial.json", initial)
    print(f"原模型最终检索 R@1 {initial['R@1']:.4f}", flush=True)
    del check_model
    results = []
    for seed in plan["seeds"]:
        torch.manual_seed(seed)
        template = HeadingProbe(copy.deepcopy(original), matching_evidence)
        template.requires_grad_(True)
        # 数据顺序与 16 种旋转组合只按 seed 生成一次，两组完全复用。
        random = np.random.default_rng(seed)
        schedules = []
        for epoch in range(plan["epochs"]):
            order = random.permutation(len(train_ids))
            combinations = np.tile(np.arange(16), len(train_ids) // 16)
            random.shuffle(combinations)
            schedules.append((order, combinations))
        seed_results = []
        for weight in plan["heading_weights"]:
            model = copy.deepcopy(template).train()
            optimizer = torch.optim.AdamW([
                {"params": model.matcher.parameters(), "lr": plan["local_lr"]},
                {"params": model.heading.parameters(), "lr": plan["heading_lr"]}], weight_decay=0.01)
            history = []
            for epoch, (order, combinations) in enumerate(schedules):
                sums = np.zeros(4, dtype=float)
                for start in range(0, len(order), plan["batch_size"]):
                    indices = order[start:start + plan["batch_size"]]
                    combinations_batch = combinations[start:start + plan["batch_size"]]
                    a, b = combinations_batch // 4, combinations_batch % 4
                    batch_ids = train_ids[indices]
                    optimizer.zero_grad(set_to_none=True)
                    base_loss, _ = retrieval_batch(model, cache, batch_ids, candidates[indices], np.zeros(len(indices), dtype=int), np.zeros(len(indices), dtype=int))
                    augmented_loss, headings = retrieval_batch(model, cache, batch_ids, candidates[indices], b, a)
                    labels = torch.from_numpy((b - a) % 4).long()
                    heading_loss = F.cross_entropy(headings, labels)
                    loss = 0.5 * (base_loss + augmented_loss) + weight * heading_loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError("训练损失包含非有限值")
                    loss.backward()
                    for name, parameter in model.named_parameters():
                        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                            raise FloatingPointError(f"梯度缺失或包含非有限值: {name}")
                    torch.nn.utils.clip_grad_value_(model.parameters(), 100.0)
                    optimizer.step()
                    sums += [float(base_loss.detach()), float(augmented_loss.detach()), float(heading_loss.detach()), float(loss.detach())]
                history.append({"epoch": epoch + 1, "losses": (sums / (len(order) // plan["batch_size"])).tolist()})
                print(f"训练 seed={seed} weight={weight} epoch={epoch + 1} losses={history[-1]['losses']}", flush=True)
            evaluation = evaluate(model, cache, test_ids, source)
            orientation = heading_evaluation(model, cache, heading_ids)
            # 打乱配对只检查指定方向概率，不能解释为错误地点的方向真值。
            mismatch = heading_evaluation(model, cache, heading_ids, mismatch=True) if weight else None
            checkpoint = args.output / f"model_seed{seed}_weight{weight}.pth"
            torch.save(model.state_dict(), checkpoint)
            reloaded = copy.deepcopy(template)
            reloaded.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
            reloaded.eval()
            model.eval()
            with torch.no_grad():
                ground = encode(model, cache, "ground", test_ids[:2], [0, 0])
                satellite = encode(model, cache, "satellite", source["candidate_ids"][:2, 0], [0, 0])
                restored_ground = encode(reloaded, cache, "ground", test_ids[:2], [0, 0])
                restored_satellite = encode(reloaded, cache, "satellite", source["candidate_ids"][:2, 0], [0, 0])
                torch.testing.assert_close(model.pairs(ground, satellite)[0], reloaded.pairs(restored_ground, restored_satellite)[0], rtol=0, atol=0)
            entry = {"seed": seed, "heading_weight": weight, "history": history, "retrieval": evaluation,
                     "heading": orientation, "mismatched_pair_assigned_probability": mismatch["assigned_rotation_probability"] if mismatch else None,
                     "reload_verified": True}
            results.append(entry)
            seed_results.append(entry)
            write_json(args.output / "progress.json", results)
            print(f"评价 seed={seed} weight={weight} R@1={evaluation['R@1']:.4f} heading={orientation['accuracy']:.4f}", flush=True)
            del model, reloaded, optimizer
        control = np.asarray(seed_results[0]["retrieval"]["ranks"]) == 0
        auxiliary = np.asarray(seed_results[1]["retrieval"]["ranks"]) == 0
        print(f"配对比较 seed={seed} 纠正={int((~control & auxiliary).sum())} 新增错误={int((control & ~auxiliary).sum())}", flush=True)
    assert sha256(args.checkpoint) == checkpoint_sha
    comparisons = []
    for seed in plan["seeds"]:
        pair = [entry for entry in results if entry["seed"] == seed]
        control = np.asarray(pair[0]["retrieval"]["ranks"]) == 0
        auxiliary = np.asarray(pair[1]["retrieval"]["ranks"]) == 0
        comparisons.append({"seed": seed, "control_correct": int(control.sum()), "auxiliary_correct": int(auxiliary.sum()),
                            "repaired": int((~control & auxiliary).sum()), "harmed": int((control & ~auxiliary).sum()),
                            "difference_pp": float((auxiliary.mean() - control.mean()) * 100)})
    result = {"plan": plan, "initial": initial, "results": results, "comparisons": comparisons,
              "mean_difference_pp": float(np.mean([entry["difference_pp"] for entry in comparisons])),
              "elapsed_seconds": time.monotonic() - started, "torch": torch.__version__}
    write_json(args.output / "result.json", result)
    print(json.dumps(comparisons, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
