import hashlib
import json
import random

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import normalize

from benchmark import CLASSES, manifest
from model import CONFIG
from sample4geo.transforms import get_transforms_train


def split(root, final, check):
    train, test = [manifest(root / name) for name in ("train_60.csv", "val_60.csv")]
    if train.keys() & test.keys() or (len(train), len(test)) != (2472, 1649):
        raise ValueError("名单错误")
    path = root / "02_Position/CVIAN_position.geojson"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "e3f44025d24d66630f164622c688603e1bbb53f320ae3fc39d48f198333de3cb":
        raise ValueError("位置文件指纹不符")
    sequence = {int(f["properties"]["id"]): f["properties"]["sequence_i"]
                for f in json.loads(path.read_text(encoding="utf8"))["features"]}
    groups = sorted({sequence[i] for i in train}, key=lambda x: (hashlib.sha256(("42:"+x).encode()).digest(), x))
    valid = {i: y for i, y in train.items() if sequence[i] in groups[:38]}
    dev = {i: y for i, y in train.items() if i not in valid}
    if (len(groups), len(dev), len(valid)) != (188, 2061, 411):
        raise ValueError("内部序列划分不匹配")
    if check:
        subset = dict(list(dev.items())[:21])
        return subset, subset
    return (train, test) if final else (dev, valid)


def image(path):
    x = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if x is None:
        raise ValueError(path)
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def geo_resize(x, width, height):
    return torch.from_numpy(cv2.resize(x, (width, height), interpolation=cv2.INTER_LINEAR_EXACT)).permute(2, 0, 1)


class Images(Dataset):
    def __init__(self, root, truth):
        self.root = root
        self.names = [f"{CLASSES[truth[i]]}/{i}.png" for i in sorted(truth)]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        ground = image(self.root / "00_SVI_aligned" / name)
        sat = image(self.root / "01_Satellite" / name)
        original = image(self.root / "00_SVI" / name)
        return (geo_resize(ground[160:360], 768, 140), geo_resize(sat, 384, 384),
                torch.from_numpy(original).permute(2, 0, 1), torch.from_numpy(sat).permute(2, 0, 1),
                torch.from_numpy(ground[160:350]))


def prepare(x, device, width=None):
    value = x.to(device, dtype=torch.float32)
    if width is not None:
        value = F.interpolate(value, (512, width), mode="bilinear", align_corners=False)
    return normalize(value/255, (.485, .456, .406), (.229, .224, .225))


class Bank:
    def __init__(self, root, truth, device):
        self.truth = truth
        self.ids = torch.tensor(sorted(truth))
        self.labels = torch.tensor([truth[i] for i in sorted(truth)], device=device)
        self.device = device
        self.images = Images(root, truth)
        loader = DataLoader(self.images, batch_size=1, num_workers=1, prefetch_factor=1,
                            persistent_workers=False, pin_memory=False, multiprocessing_context="spawn")
        self.rows = []
        for row in loader:
            self.rows.append(tuple(x[0].clone() for x in row))
        self.sat_aug, self.ground_aug = get_transforms_train((384, 384), (140, 768))

    def read(self, indices, column):
        # 在传输后进行浮点插值，保留原始像素的精度。
        images = [self.rows[i][column] for i in indices.tolist()]
        width = (None, None, 1024, 512)[column]
        if any(x.shape != images[0].shape for x in images):
            return torch.cat([prepare(x[None], self.device, width) for x in images])
        return prepare(torch.stack(images), self.device, width)

    def augmented(self, indices):
        grounds, satellites = [], []
        for i in indices.tolist():
            g = self.rows[i][4].numpy().copy()
            s = self.rows[i][3].permute(1, 2, 0).contiguous().numpy().copy()
            if random.random() < CONFIG["prob_flip"]:
                g, s = cv2.flip(g, 1), cv2.flip(s, 1)
            g = self.ground_aug(image=g)["image"]
            s = self.sat_aug(image=s)["image"]
            if random.random() < CONFIG["prob_rotate"]:
                r = random.randint(1, 3)
                g, s = g.roll(-192*r, 2), s.rot90(r, (1, 2))
            grounds.append(g)
            satellites.append(s)
        return torch.stack(grounds).to(self.device), torch.stack(satellites).to(self.device)

    def batches(self, scores, epoch):
        # 使用全局相似度选择难负样本，每轮完整遍历所有训练查询。
        remaining = set(range(len(self.rows)))
        order = torch.randperm(len(self.rows)).tolist()
        near = scores.argsort(dim=1, descending=True, stable=True)[:, :128].tolist()
        for query in order:
            if query not in remaining:
                continue
            batch = [query]
            remaining.remove(query)
            if epoch > 0:
                choices = [i for i in near[query] if i in remaining]
                batch.extend(random.sample(choices, min(63, len(choices))))
                remaining.difference_update(batch)
            batch.extend([i for i in order if i in remaining][:64-len(batch)])
            remaining.difference_update(batch)
            yield torch.tensor(batch)
