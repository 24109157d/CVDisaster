import argparse
import csv
from pathlib import Path

import torch

from run4 import split
from margin import joint_margin, diagnostics


def check(data, directory):
    train, _ = split(data, False, True)

    def read(name):
        with (directory/name).open(encoding="utf8", newline="") as stream:
            return list(csv.DictReader(stream))

    ranked = read("ranking.csv")
    paired = {int(r["sample_id"]): r for r in read("paired.csv")}
    retrieved = {int(r["sample_id"]): r for r in read("retrieved.csv")}
    assert paired.keys() == retrieved.keys() == train.keys()
    scores, targets, logits, success = [], [], [], []
    for i, label in train.items():
        five = sorted((r for r in ranked if r["stage"] == "final" and int(r["sample_id"]) == i
                       and int(r["rank"]) <= 5), key=lambda r: int(r["rank"]))
        assert len(five) == 5 and five[0]["satellite_id"] == retrieved[i]["satellite_id"]
        scores.append([float(r["score"]) for r in five])
        targets.append([int(r["satellite_id"]) == i for r in five])
        logits.append([float(paired[i][f"p{k}"]) for k in range(3)])
        success.append(targets[-1][0] and int(retrieved[i]["damage"]) == label)
    z = torch.tensor(scores, requires_grad=True)
    hit = torch.tensor(targets)
    a = torch.tensor(logits).log().requires_grad_()
    y = torch.tensor(list(train.values()))
    valid = hit.any(1)
    assert valid.any() and (~valid).any()
    loss, values = joint_margin(z, hit, a, y)
    assert values.isfinite().all()
    strict = (values[:, :2] != 0).all(1)
    assert torch.equal((values[strict, :2] > 0).all(1), torch.tensor(success)[valid][strict])
    dz, da = torch.autograd.grad(loss, (z, a))
    assert (dz[hit] < 0).all() and (dz[~hit] >= 0).all()
    correct = y[:, None] == torch.arange(3)
    assert (da[valid][correct[valid]] < 0).all() and (da[~correct] >= 0).all()
    assert not dz[~valid].any() and not da[~valid].any()
    empty, rows = joint_margin(z[~valid], hit[~valid], a[~valid], y[~valid])
    assert empty == 0 and rows.shape == (0, 4)
    assert all(not x.any() for x in torch.autograd.grad(empty, (z, a)))
    parts = list(zip(z.split(2), hit.split(2), a.split(2), y.split(2)))
    combined = sum(joint_margin(*p)[0]*len(p[0]) for p in parts)/len(y)
    torch.testing.assert_close(combined, loss)
    torch.testing.assert_close(torch.autograd.grad(combined, (z, a)), (dz, da))
    for dtype in (torch.float16, torch.bfloat16):
        reduced, result = joint_margin(z.to(dtype), hit, a.to(dtype), y)
        assert reduced.dtype == torch.float32 and result.isfinite().all()
        assert all(g.isfinite().all() for g in torch.autograd.grad(reduced, (z, a)))
    predicted = torch.tensor([int(retrieved[i]["damage"]) for i in train])
    print("MARGIN_OK", sum(success), diagnostics([values], [2*hit[:, 0].long()+(predicted==y).long()]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    check(args.data, args.directory)
