import csv
from pathlib import Path

import torch

from benchmark import evaluate, load_predictions
from impact import SEEDS, assignment, from_directory
from model import parallel, order


def chunks(n, size):
    return torch.arange(n).split(size)


@torch.no_grad()
def index(model, data, detailed=False):
    model.eval()
    n = len(data.rows)
    vectors, tokens = [], []
    for column, view in enumerate(("ground", "satellite")):
        store, maps = [], []
        for idx in chunks(n, 16):
            images = data.read(idx, column)
            if detailed:
                vector, local = model.extract(images, view)
                maps.append(local.cpu())
            else:
                vector = parallel(model.geo, images)
            store.append(vector.cpu())
        vectors.append(torch.cat(store))
        if detailed:
            tokens.append(torch.cat(maps))
    scores = vectors[0] @ vectors[1].T
    if not scores.isfinite().all():
        raise FloatingPointError("全局相似度异常")
    return scores, scores.argsort(dim=1, descending=True, stable=True)[:, :20], tokens, vectors[1]


def ranking(model, data, scores, candidates, tokens, street, root):
    n = len(data.rows)
    final = torch.empty_like(candidates)
    initial = torch.empty_like(candidates)
    with (root/"ranking.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "stage", "rank", "satellite_id", "score"])
        for idx in chunks(n, 8):
            ids = candidates[idx]
            cols = ids.flatten()
            glob = scores[idx[:, None], ids]
            local, ev, _, _ = model.pairs(tokens[0][idx].repeat_interleave(20, 0).to(data.device),
                                           tokens[1][cols].to(data.device), glob.flatten().to(data.device))
            base = .6*glob+.4*local.cpu().view(-1, 20)
            perm = order(base, ids)
            fusion = ids.gather(1, perm)
            initial[idx] = fusion
            top = perm[:, :5]
            evidence = ev.cpu().view(len(idx), 20, -1)[torch.arange(len(idx))[:, None], top]
            z = model.selector(evidence.to(data.device), street[idx].to(data.device),
                               base.gather(1, top).to(data.device)).cpu()
            if not z.isfinite().all() or not base.isfinite().all():
                raise FloatingPointError("重排分数异常")
            chosen = order(z, fusion[:, :5])
            final[idx] = fusion
            final[idx, :5] = fusion[:, :5].gather(1, chosen)
            sorted_base = base.gather(1, perm)
            values = torch.cat((z.gather(1, chosen), sorted_base[:, 5:]), 1)
            for stage, items, vals in (("global", ids, glob), ("fusion", fusion, sorted_base),
                                        ("final", final[idx], values)):
                for query, keys, line in zip(data.ids[idx].tolist(), data.ids[items].tolist(), vals.tolist()):
                    writer.writerows((query, stage, j, key, score)
                                     for j, (key, score) in enumerate(zip(keys, line), 1))
    return initial, final


@torch.no_grad()
def predict(model, data, root, positions):
    scores, candidates, tokens, _ = index(model, data, True)
    n = len(data.rows)
    street, overhead = [torch.cat([parallel(net, data.read(idx, col)).cpu() for idx in chunks(n, 8)])
                        for col, net in ((2, model.est.street), (3, model.est.overhead))]
    fusion, final = ranking(model, data, scores, candidates, tokens, street, root)
    choices = {"retrieved": final[:, 0], "paired": torch.arange(n)}
    for seed in SEEDS:
        mapping = assignment(range(n), seed)
        choices[f"shuffled_{seed}"] = torch.tensor([mapping[i] for i in range(n)])
    result = {}
    reliability = []
    for name, selected in choices.items():
        predictions = []
        for idx in chunks(n, 16):
            sat = selected[idx]
            _, _, heat, confidence = model.pairs(tokens[0][idx].to(data.device), tokens[1][sat].to(data.device),
                                                 scores[idx, sat].to(data.device))
            logits = model.est(street[idx].to(data.device), overhead[sat].to(data.device), heat, confidence)
            if name == "retrieved":
                reliability.append(confidence.cpu().sigmoid())
            if not torch.isfinite(logits).all():
                raise FloatingPointError(name)
            predictions.append(logits.cpu().softmax(1))
        prob = torch.cat(predictions)
        path = root/f"{name}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "satellite_id", "damage", "p0", "p1", "p2"])
            for q, s, line in zip(data.ids.tolist(), data.ids[selected].tolist(), prob.tolist()):
                writer.writerow([q, s, line.index(max(line)), *line])
        metrics = evaluate(data.truth, load_predictions(path), positions if name == "retrieved" else None)
        result[name] = metrics if name == "retrieved" else {k: metrics[k] for k in ("est_accuracy", "est_macro_f1")}
        if name == "retrieved":
            estimated = prob.argmax(1) == data.labels.cpu()
        if name == "paired":
            correct = prob.argmax(1) == data.labels.cpu()
    result["impact"] = from_directory(data.truth, root)
    matched = final[:, 0] == torch.arange(n)
    previous = fusion[:, 0] == torch.arange(n)
    result["selection"] = dict(gained=int((correct & matched & ~previous).sum()),
                               lost=int((correct & ~matched & previous).sum()))
    inside = (fusion[:, :5] == torch.arange(n)[:, None]).any(1)
    available = (candidates == torch.arange(n)[:, None]).any(1)
    result["stages"] = dict(outside20=int((~available).sum()), ranks6_20=int((available & ~inside).sum()),
                            ranks2_5=int((inside & ~matched).sum()), wrong_damage=int((matched & ~estimated).sum()),
                            successful=int((matched & estimated).sum()))
    if sum(result["stages"].values()) != n or not torch.equal(estimated[matched], correct[matched]):
        raise ValueError("联合成功计数不一致")
    bins = (torch.cat(reliability)*4).long().clamp(max=3)
    result["confidence"] = []
    for i in range(4):
        group = bins == i
        count = int(group.sum())
        result["confidence"].append(dict(n=count, geo=int(matched[group].sum())/count if count else None,
                                         est=int(estimated[group].sum())/count if count else None))
    for name, ranking_ids in (("global", candidates), ("fusion", fusion), ("final", final)):
        hits = ranking_ids == torch.arange(n)[:, None]
        for k in (1, 3, 5, 10, 20):
            success = hits[:, :k].any(1)
            result[f"{name}_r{k}"] = int(success.sum())/n
            if k <= 5:
                result[f"{name}_ja{k}"] = int((success & correct).sum())/n
    if (result["final_ja1"] != result["retrieved"]["joint_accuracy"]
            or result["final_ja5"] != result["fusion_ja5"]):
        raise ValueError("逐图联合评价不一致")
    return result
