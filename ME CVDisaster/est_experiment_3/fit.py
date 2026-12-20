import json
import math
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from zoom import Zoom, Pairs, author_data


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))


def rate(step):
    if step < 10:
        return .001 + .009 * step / 10
    return .005 * (1 + math.cos(math.pi * (step - 10) / (41200 - 10)))


def objective(output, labels):
    return F.cross_entropy(output["logits"], labels)


def scores(result, labels):
    pred = result["logits"].argmax(1)
    return dict(accuracy=accuracy_score(labels, pred), macro_f1=f1_score(labels, pred, average="macro"),
                confusion=confusion_matrix(labels, pred, labels=[0, 1, 2]).tolist())


def loader(dataset, batch):
    return torch.utils.data.DataLoader(dataset, batch_size=batch, num_workers=4, pin_memory=True,
                                       shuffle=False, drop_last=False, persistent_workers=True)


@torch.no_grad()
def evaluate(model, batches, metrics):
    model.eval()
    values, targets = {}, []
    for inputs, labels in batches:
        output = model(*inputs)
        for key, tensor in output.items():
            values.setdefault(key, []).append(tensor.cpu())
        targets.append(labels)
    result = {key: torch.cat(tensors) for key, tensors in values.items()}
    labels = torch.cat(targets)
    if len(labels) != 1649 or not all(torch.isfinite(x).all() for x in result.values()):
        raise ValueError("评价数量或输出异常")
    return metrics(result, labels), dict(result, labels=labels)


def train(model, data, directory, loss=objective, metrics=scores, batch=4, selection="accuracy", seed=626):
    if torch.cuda.device_count() != 2 or 12 % batch or 2472 % batch:
        raise ValueError("设备数量或批次配置错误")
    training, validation = [loader(dataset, batch) for dataset in data]
    ids = [[int(r["sample_id"]) for r in dataset.rows] for dataset in data]
    if list(map(len, ids)) != [2472, 1649] or len(set(ids[0] + ids[1])) != 4121:
        raise ValueError("训练与留出名单错误")
    write(directory / "run.json", dict(ids=ids, split_seed=seed, selection=selection, batch_size=12,
          microbatch=batch, epochs=200, commit=os.environ["CVDISASTER_COMMIT"], job=os.environ["SLURM_JOB_ID"]))
    net = torch.nn.DataParallel(model.cuda())
    optimizer = torch.optim.SGD(net.parameters(), lr=rate(0))
    accumulation = 12 // batch
    step, best, history = 0, -1., []
    for epoch in range(1, 201):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        for index, (inputs, labels) in enumerate(training, 1):
            value = loss(net(*inputs), labels.cuda()) / accumulation
            if not torch.isfinite(value):
                raise FloatingPointError("训练损失异常")
            value.backward()
            if index % accumulation == 0:
                optimizer.param_groups[0]["lr"] = rate(step)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step == 1:
                    print("GPU", [torch.cuda.max_memory_allocated(i) for i in range(2)])
        if step != 206 * epoch:
            raise RuntimeError("每轮更新次数错误")
        report, result = evaluate(net, validation, metrics)
        print(epoch, report, flush=True)
        history.append(dict(epoch=epoch, step=step, **report))
        write(directory / "history.json", history)
        if report[selection] > best:
            best = report[selection]
            torch.save(dict(epoch=epoch, model=model.state_dict(), report=report), directory / "best.pth")
            torch.save(dict(ids=ids[1], **result), directory / "predictions.pt")
    state = torch.load(directory / "best.pth", map_location="cpu")
    model.load_state_dict(state["model"])
    report, result = evaluate(net, validation, metrics)
    saved = torch.load(directory / "predictions.pt", map_location="cpu")
    for key in ("logits", "ranking"):
        if key in result and not torch.equal(result[key].argmax(1), saved[key].argmax(1)):
            raise RuntimeError("最佳权重复评结果不一致")
    write(directory / "result.json", dict(epoch=state["epoch"], **report))
    return result


def check(model, dataset, directory, loss=objective):
    inputs, labels = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2)))
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=.001)
    value = loss(model(*inputs), labels)
    value.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and (p.grad is None or not p.grad.isfinite().all()):
            raise RuntimeError(f"梯度异常 {name}")
        if name.endswith(("query.weight", "scale.weight", "contrast.relation.2.weight")) and not p.grad.abs().sum():
            raise RuntimeError(f"梯度为零 {name}")
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected = model(*inputs)
        torch.save(model.state_dict(), directory / "check.pth")
        model.load_state_dict(torch.load(directory / "check.pth", map_location="cpu"))
        actual = model(*inputs)
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key])
        print("CHECK_OK", float(value), actual["windows"])


if __name__ == "__main__":
    datasets = [Pairs(rows) for rows in author_data()]
    directory = Path(sys.argv[1])
    if sys.argv[2] == "check":
        check(Zoom(), datasets[0], directory)
    else:
        train(Zoom(), datasets, directory)
