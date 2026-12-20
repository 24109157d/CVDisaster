import json
from pathlib import Path
import random
import sys

import torch
from candidate import CandidateMatcher, configuration
from geo_train import reproduction_configuration, build_global, make_datasets, BASE
from geolocalization.local_cache import FeatureCache, ranked_candidates
from geolocalization.local_retrieval import direction_losses, rerank


def real_views():
    source = Path("/scratch/liuzeyu/heyinxi/runs/geo2-heading-cpu-4873838/output")
    cache = torch.load(source / "features.pth", map_location="cpu")
    ids = json.loads((source / "plan.json").read_text())["train_ids"][:24]

    def view(name):
        values = [cache[name, int(i), 0] for i in ids]
        return FeatureCache(torch.tensor(ids), *(torch.stack(v) for v in zip(*values)), name, "train")
    return view("ground"), view("satellite")


if __name__ == "__main__":
    torch.manual_seed(42)
    config = configuration()
    original = reproduction_configuration(config)
    backbone = build_global(config, original)
    _, manifest, transforms = make_datasets(config, backbone.get_config())
    reference = json.loads((BASE / "results/4316915/run.json").read_text())
    assert manifest == reference["split_manifest"] and json.loads(json.dumps(transforms)) == reference["transforms"]
    g, s = real_views()
    scores = g.global_features @ s.global_features.T
    model = CandidateMatcher(config)
    for query, reference, grid in ((g, s, scores), (s, g, scores.T)):
        top = ranked_candidates(grid, reference.ids, 20)
        indices = [i for i in range(24) if i in top[i]][:2]
        assert indices
        a, b, _ = direction_losses(model, query, reference, indices, top, grid, config, "cpu", random.Random(42))
        (a + b).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        assert model.contrast.relation[-1].weight.grad.abs().sum() > 0
        torch.optim.AdamW(model.parameters(), lr=0.0005).step()
        model.zero_grad()
    result = rerank(model, g, s, scores, config, "cpu")
    x, y = (torch.tensor(result[k]) for k in ("global_scores", "local_scores"))
    order = torch.randperm(20)
    torch.testing.assert_close(model.fuse(x[:, order], y[:, order])[0], model.fuse(x, y)[0][:, order])
    path = Path(sys.argv[1]) / "checked.pth"
    torch.save(model.state_dict(), path)
    restored = CandidateMatcher(config)
    restored.load_state_dict(torch.load(path, map_location="cpu"))
    assert rerank(restored, g, s, scores, config, "cpu")["ranks"] == result["ranks"]
    print("GEO_CHECK_OK")
