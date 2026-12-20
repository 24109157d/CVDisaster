import csv
import hashlib
import io
from pathlib import Path

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
from torchvision.transforms.functional import to_tensor

ROOT = Path("/scratch/liuzeyu/heyinxi")
DATA = ROOT / "dataset/m1749324/CVIAN"
WEIGHTS = ROOT / "pretrained/convnext_tiny-983f1562.pth"
CLASSES = ("0_MinorDamage", "1_ModerateDamage", "2_SevereDamage")


def author_data():
    directory = ROOT / "runs/est-experiment-1-4663308/manifest"
    groups = []
    for name, count, digest in (
        ("refit", 2472, "d4c8793214d2f99878232b54dfefa9c040c8d48e2c1f657ff38a4b457d5abb5a"),
        ("test", 1649, "516a07589b7f41a889a209a7b3852e4b81c0ae6cc290a410273f6ff1c504c41c")):
        with (directory / f"{name}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["svi_relative_path", "label"])
        for row in rows:
            label = CLASSES[int(row["label"])]
            image = f"{label}/{row['sample_id']}.png"
            if row["ground"] != "00_SVI/" + image or row["satellite"] != "01_Satellite/" + image:
                raise ValueError("街景与卫星图配对错误")
            writer.writerow([image, label])
        if len(rows) != count or hashlib.sha256(output.getvalue().encode()).hexdigest() != digest:
            raise ValueError("与作者 seed 626 的名单、顺序或标签不符")
        groups.append(rows)
    if len({r["sample_id"] for rows in groups for r in rows}) != 4121:
        raise ValueError("样本重复")
    return groups


def read_image(path, width):
    with Image.open(DATA / path) as source:
        image = to_tensor(source.convert("RGB"))
    image = F.interpolate(image[None], size=(512, width), mode="bilinear", align_corners=False)[0]
    return (image - image.new_tensor([.485, .456, .406])[:, None, None]) / image.new_tensor(
        [.229, .224, .225])[:, None, None]


class Pairs(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return (read_image(row["ground"], 1024), read_image(row["satellite"], 512)), int(row["label"])


def encoder(state):
    model = convnext_tiny(weights=None, stochastic_depth_prob=0.)
    model.load_state_dict(state, strict=True)
    return model.features


class Zoom(nn.Module):
    def __init__(self, path=WEIGHTS):
        super().__init__()
        if hashlib.sha256(path.read_bytes()).hexdigest() != "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d":
            raise ValueError("预训练参数指纹不符")
        state = torch.load(path, map_location="cpu")
        self.street, self.overhead = encoder(state), encoder(state)
        self.ground = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256), nn.LayerNorm(256))
        self.satellite = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256), nn.LayerNorm(256))
        self.query = nn.Linear(256, 128)
        self.key = nn.Linear(256, 128)
        self.scale = nn.Linear(512, 1)
        self.gate = nn.Linear(768, 1)
        self.head = nn.Sequential(nn.Linear(768, 64), nn.LeakyReLU(.3), nn.Dropout(.2), nn.Linear(64, 3))

    def street_vector(self, image):
        return self.ground(self.street(image).mean((2, 3)))

    def observe(self, g, image, prior=None):
        tokens = self.satellite(self.overhead(image).flatten(2).transpose(1, 2))
        full = tokens.mean(1)
        query = F.normalize(self.query(g), dim=-1)
        keys = F.normalize(self.key(tokens), dim=-1)
        scores = 12 * (keys * query[:, None]).sum(-1)
        if prior is not None:
            scores = scores + F.interpolate(prior[:, None], (16, 16), mode="bilinear",
                                            align_corners=False).flatten(1)
        attention = scores.softmax(1)
        axis = torch.linspace(-1, 1, 16, device=image.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        center = attention @ torch.stack((x, y), -1).reshape(256, 2)
        radius = .35 + .35 * self.scale(torch.cat((g, full), 1)).sigmoid()
        center = center * (1 - radius)
        # 限制采样范围，使用像素中心坐标，窗口位置和大小均参与反向传播。
        axis = (torch.arange(512, device=image.device) + .5) / 256 - 1
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        grid = center[:, None, None] + radius[:, None, None] * torch.stack((x, y), -1)
        crop = F.grid_sample(image, grid, align_corners=False)
        local = self.satellite(self.overhead(crop).mean((2, 3)))
        strength = self.gate(torch.cat((g, full, local), 1)).sigmoid()
        return full + strength * (local - full), torch.cat((center, radius, strength), 1)

    def classify(self, g, s):
        return self.head(torch.cat((g, s, g * s), 1))

    def forward(self, ground, satellite):
        g = self.street_vector(ground)
        s, windows = self.observe(g, satellite)
        return {"logits": self.classify(g, s), "windows": windows}
