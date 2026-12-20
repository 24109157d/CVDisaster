import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

ME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ME / "geo_experiment_3"), str(ME / "est_experiment_3")]
from candidate import CandidateMatcher, configuration, BASE
from geo_train import (build_global, reproduction_configuration, cached_global_evaluation,
                       make_datasets, make_loaders)
from geolocalization.local_retrieval import score_candidates
from geolocalization.local_cache import ranked_candidates
from zoom import DATA, CLASSES


def samples(split):
    name = "train_60.csv" if split == "train" else "val_60.csv"
    path = DATA / name
    manifest = json.loads((BASE / "results/4316915/run.json").read_text())["split_manifest"]["splits"][name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("联合实验一的划分指纹不符")
    rows = []
    with path.open(newline="") as stream:
        for satellite, aligned in csv.reader(stream):
            relative = Path(satellite).relative_to("01_Satellite")
            if relative != Path(aligned).relative_to("00_SVI_aligned"):
                raise ValueError("两种视角配对错误")
            rows.append(dict(sample_id=int(relative.stem), ground=str(Path("00_SVI") / relative),
                             satellite=satellite, label=CLASSES.index(relative.parent.name)))
    return rows


@torch.no_grad()
def shortlist(model, g, s, scores, device):
    model.eval()
    top = ranked_candidates(scores, s.ids, 20)
    results = {}
    # 使用匹配到卫星各位置的最大传输质量，保留可用于局部放大的二维位置。
    maps = []
    def record(module, inputs, output):
        maps.append(output[0].amax(1).cpu())
    with model.transport.register_forward_hook(record):
        for start in range(0, len(g.ids), 16):
            idx = torch.arange(start, min(len(g.ids), start + 16))
            choices = top[idx]
            maps.clear()
            local = score_candidates(model, g, s, idx, choices, device)[0]
            global_values = scores[idx[:, None], choices]
            fused = model.fuse(global_values.to(device), local)[0].cpu()
            order = fused.argsort(descending=True, stable=True)
            spatial = torch.cat(maps).reshape(len(idx), 20, 12, 12)
            for j, i in enumerate(idx.tolist()):
                selected = order[j]
                heat = spatial[j, selected[:2]]
                heat = (heat - heat.mean((1, 2), keepdim=True)) / (heat.std((1, 2), keepdim=True) + 1e-5)
                results[int(g.ids[i])] = (s.ids[choices[j, selected]], global_values[j, selected],
                                          local[j, selected].cpu(), heat.clamp(-3, 3))
    return results


@torch.no_grad()
def retrieve(checkpoint, directory):
    config = configuration()
    state = torch.load(checkpoint, map_location="cpu")
    if state["config"] != config:
        raise ValueError("GEO 实验三配置不符")
    original = reproduction_configuration(config)
    base = build_global(config, original, load_initial=False)
    base.load_state_dict(state["global"])
    network = torch.nn.DataParallel(base).cuda().eval()
    model = CandidateMatcher(config).cuda()
    model.load_state_dict(state["local"])
    datasets, manifest, _ = make_datasets(config, base.get_config())
    if manifest != state["split_manifest"]:
        raise ValueError("GEO 权重划分不符")
    loaders = make_loaders(datasets, config)
    for split in ("train", "test"):
        g, s, result, _ = cached_global_evaluation(original, network, loaders, split, "joint", config)
        records = shortlist(model, g, s, result["scores"], "cuda")
        if split == "test":
            expected = json.loads((checkpoint.parent / "best_queries.json").read_text())
            if [int(records[i][0][0]) for i in expected["ids"]] != expected["top1_ids"]:
                raise RuntimeError("联合检索与 GEO 实验三不一致")
        torch.save(records, directory / f"{split}.pt")
        del g, s, result, records
    torch.save(model.contrast.state_dict(), directory / "contrast.pt")


if __name__ == "__main__":
    retrieve(Path(sys.argv[1]), Path(sys.argv[2]))
