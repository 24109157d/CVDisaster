import argparse
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def sample(root):
    from data import split
    train, _ = split(root, False, False)
    keys = random.Random(42).sample(sorted(train), 384)
    sequences = {int(x["properties"]["id"]): x["properties"]["sequence_i"]
                 for x in json.loads((root/"02_Position/CVIAN_position.geojson").read_text())["features"]}
    return keys, train, sequences


@torch.no_grad()
def extract(args):
    sys.path.insert(0, str(args.base.resolve()))
    from data import Images, prepare, image
    from model import Global, tiny, weights, TINY_SHA
    from local_matching import PartialTransport
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    keys, truth, seq = sample(args.data)
    keys = sorted(keys[args.shard::4])
    dataset = Images(args.data, {i: truth[i] for i in keys})
    geo = Global(args.weights/"weights_e40_98.6830.pth").eval()
    est = tiny(weights(args.weights/"convnext_tiny-983f1562.pth", TINY_SHA)).eval()
    transport = PartialTransport(.1, 30, 500, 10, .001).eval()
    bank = []
    start = time.monotonic()
    for i in range(0, len(keys), 2):
        batch = list(zip(dataset[i], dataset[i+1]))
        if args.views:
            rows = []
            for j in (i, i+1):
                x = image(args.data/"00_SVI_aligned"/dataset.names[j])
                full = torch.from_numpy(x).permute(2, 0, 1)
                rows.append((full, full[:, 160:360], batch[0][j-i]))
            bank.append({name: est(torch.cat([prepare(v[None], "cpu", 1024) for v in view])).mean((2, 3))
                         for name, view in zip(("aligned", "crop", "small"), zip(*rows))})
            print(i+2, round(time.monotonic()-start, 2), flush=True)
            continue
        g, s, street, overhead = [torch.cat([prepare(x[None], "cpu", width) for x in row])
                                  for row, width in zip(batch, (None, None, 1024, 512))]
        gv, gm, _ = geo(g, True)
        sv, sm, _ = geo(s, True)
        a, b = [F.normalize(F.avg_pool2d(x, 2).flatten(2).transpose(1, 2), dim=2) for x in (gm, sm)]
        mass, diagnostics = transport(a, b)
        diff = (a[:, :, None]-b[:, None]).abs()
        matched = (diff*mass[..., None]).sum((1, 2))/mass.sum((1, 2))[:, None]
        uniform = diff.mean((1, 2))
        center = F.interpolate(overhead[:, :, 128:384, 128:384], (512, 512),
                               mode="bilinear", align_corners=False)
        eg = est(street).mean((2, 3))
        es, ec = est(torch.cat((overhead, center))).mean((2, 3)).chunk(2)
        bank.append(dict(geo_g=gv, geo_s=sv, est_g=eg, est_s=es, center=ec,
                         matched=matched, uniform=uniform, diagnostics=diagnostics))
        print(i+2, round(time.monotonic()-start, 2), flush=True)
    arrays = {k: torch.cat([row[k] for row in bank]).numpy() for k in bank[0]}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("特征中存在非有限值")
    with args.output.open("xb") as stream:
        np.savez(stream, **arrays, ids=keys, y=[truth[i] for i in keys], sequence=[seq[i] for i in keys])
    print("EXTRACT_OK", len(keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("data", "base", "weights", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=range(4), required=True)
    parser.add_argument("--views", action="store_true")
    extract(parser.parse_args())
