import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from retrieve import samples, shortlist, CandidateMatcher, configuration
from candidate import Contrast
from zoom import Zoom, read_image, DATA
from fit import train, check, scores, write


class Candidates(torch.utils.data.Dataset):
    def __init__(self, rows, records, paired_eval=False):
        self.rows = rows
        self.records = records
        self.paired_eval = paired_eval
        self.paths = {r["sample_id"]: r["satellite"] for r in rows}
        if self.paths.keys() != records.keys():
            raise ValueError("查询名单与检索结果不同")
        for ids, *_ in records.values():
            if len(set(ids.tolist())) != 20 or not set(ids.tolist()) <= self.paths.keys():
                raise ValueError("候选存在重复或跨越划分")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        key = row["sample_id"]
        ids, global_scores, local_scores, heat = self.records[key]
        satellites = torch.stack([read_image(self.paths[int(i)], 512) for i in ids[:2]])
        target = int((ids[:2] == key).long().argmax()) if key in ids[:2] else -1
        inputs = read_image(row["ground"], 1024), satellites, global_scores, local_scores, heat
        if self.paired_eval:
            inputs += (read_image(row["satellite"], 512),)
        return inputs, torch.tensor([row["label"], target])


class Joint(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.est = Zoom()
        self.contrast = Contrast()
        self.contrast.load_state_dict(weights)
        self.compatibility = nn.Sequential(nn.Linear(512, 64), nn.GELU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, ground, satellites, global_scores, local_scores, heat, paired=None):
        base = self.contrast(global_scores, local_scores)
        g = self.est.street_vector(ground)
        repeated = g.repeat_interleave(2, 0)
        s, windows = self.est.observe(repeated, satellites.flatten(0, 1), .5 * heat.flatten(0, 1))
        evidence = torch.cat(((repeated - s).abs(), repeated * s), 1)
        ranking = base[:, :2] + .05 * self.compatibility(evidence).view(-1, 2)
        weights = (ranking / .06).softmax(1)
        pooled = (s.reshape(-1, 2, 256) * weights[:, :, None]).sum(1)
        output = dict(logits=self.est.classify(g, pooled), ranking=ranking, windows=windows.reshape(-1, 2, 4))
        if paired is not None:
            if self.training:
                raise ValueError("配对分支仅用于独立评价")
            output["paired"] = self.est.classify(g, self.est.observe(g, paired)[0])
        return output


def objective(output, labels):
    geo = F.cross_entropy(output["ranking"] / .06, labels[:, 1], ignore_index=-1, reduction="sum")
    return F.cross_entropy(output["logits"], labels[:, 0]) + .2 * geo / len(labels)


def metrics(output, labels):
    result = scores(output, labels[:, 0])
    correct = output["ranking"].argmax(1) == labels[:, 1]
    both = correct & (output["logits"].argmax(1) == labels[:, 0])
    paired = scores({"logits": output["paired"]}, labels[:, 0])
    return dict(result, paired_accuracy=paired["accuracy"], paired_macro_f1=paired["macro_f1"],
                geo_r1=correct.double().mean().item(), joint_accuracy=both.double().mean().item(),
                geo_correct=int(correct.sum()), both_correct=int(both.sum()))


def verify(directory):
    from check import real_views
    g, s = real_views()
    local = CandidateMatcher(configuration())
    local.load_state_dict(torch.load(directory / "checked.pth", map_location="cpu"))
    records = shortlist(local, g, s, g.global_features @ s.global_features.T, "cpu")
    rows = [r for r in samples("train") if r["sample_id"] in records]
    rows.sort(key=lambda r: r["sample_id"] not in records[r["sample_id"]][0][:2])
    data = Candidates(rows, records)
    model = Joint(local.contrast.state_dict())
    check(model, data, directory, objective)
    with torch.no_grad():
        inputs, labels = next(iter(torch.utils.data.DataLoader(Candidates(rows, records, True), batch_size=2)))
        regular = model(*inputs[:-1])
        paired = model(*inputs)
        for name in ("ranking", "logits"):
            torch.testing.assert_close(regular[name], paired[name])
        print("JOINT_CHECK_OK", metrics(paired, labels))


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if sys.argv[2] == "check":
        verify(directory)
    else:
        datasets = [Candidates(samples(split), torch.load(directory / f"{split}.pt", map_location="cpu"), split == "test")
                    for split in ("train", "test")]
        model = Joint(torch.load(directory / "contrast.pt", map_location="cpu"))
        result = train(model, datasets, directory, objective, metrics, batch=2, selection="paired_accuracy", seed=42)
        features = json.loads((DATA / "02_Position/CVIAN_position.geojson").read_text())["features"]
        positions = {int(f["properties"]["id"]): f["properties"] for f in features}
        rows = []
        for i, row in enumerate(datasets[1].rows):
            key = row["sample_id"]
            winner = int(datasets[1].records[key][0][result["ranking"][i].argmax()])
            pos = positions[winner]
            rows.append(dict(sample_id=key, satellite_id=winner, longitude=pos["lon"], latitude=pos["lat"],
                             damage=int(result["logits"][i].argmax()), probability=result["logits"][i].softmax(0).tolist()))
        write(directory / "locations.json", rows)
