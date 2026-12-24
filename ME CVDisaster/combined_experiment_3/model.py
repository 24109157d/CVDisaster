import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny

ME = Path(__file__).resolve().parents[1]
GEO = ME / "geo_experiment_1"
sys.path[1:1] = [str(GEO / "geolocalization"), str(ME.parent / "Author CVDisaster/geolocalization")]
from local_matching import LocalMatcher, matching_evidence
from sample4geo.model import TimmModel

CONFIG = json.loads((GEO / "configs/geo_partial_match_fixed40.json").read_text())
TINY_SHA = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"


def weights(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"预训练参数指纹不匹配 {path}")
    return torch.load(path, map_location="cpu")


def parallel(module, *inputs):
    if inputs[0].is_cuda and len(inputs[0]) > 1:
        return nn.parallel.data_parallel(module, inputs, device_ids=[0, 1])
    return module(*inputs)


class Global(TimmModel):
    def __init__(self, path):
        super().__init__("convnext_base.fb_in22k_ft_in1k_384", pretrained=False, img_size=384)
        missing, extra = self.load_state_dict(weights(path, CONFIG["cvusa_sha256"]), strict=False)
        if missing:
            raise ValueError(missing)
        print("CVUSA extra", extra)

    def forward(self, image, local=False):
        x = self.model.stem(image)
        for i, stage in enumerate(self.model.stages):
            x = stage(x)
            if i == 2:
                mid = x
        vector = F.normalize(self.model.forward_head(self.model.norm_pre(x)).float(), dim=1)
        return (vector, mid, x) if local else vector


class Matcher(LocalMatcher):
    def encode(self, stage2, stage3, view):
        # 当前训练步的两个层级都参与反向传播。
        h, w = stage3.shape[-2:]
        low = self.projection2(F.adaptive_avg_pool2d(stage2, (h, w)))
        high = self.projection3(stage3)
        features = torch.cat((low, high), 1).flatten(2).transpose(1, 2)
        y, x = torch.meshgrid(torch.arange(h, device=low.device), torch.arange(w, device=low.device),
                              indexing="ij")
        xy = torch.stack(((x+.5)*2/w-1, (y+.5)*2/h-1), -1).reshape(-1, 2)
        return features + self.position(xy) + self.view_embedding[int(view == "satellite")]

    def forward(self, ground, satellite):
        for i, layer in enumerate(self.layers):
            ground, satellite = layer(ground, satellite, cross=i % 2 == 1)
        g = F.normalize(self.final_projection(ground), dim=-1, eps=1e-8)
        s = F.normalize(self.final_projection(satellite), dim=-1, eps=1e-8)
        mass, _ = self.transport(g, s)
        evidence, stats = matching_evidence(g, s, mass)
        score = self.scoring(evidence).squeeze(-1)
        heat = mass.amax(1)
        heat = (heat-heat.mean(1, keepdim=True))/(heat.std(1, keepdim=True)+1e-6)
        return score, evidence, stats, heat.clamp(-3, 3).reshape(-1, 1, 12, 12)


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(262), nn.Linear(262, 64))
        self.scene = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64))
        self.score = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, evidence, street, base):
        v = self.visual(evidence)
        a = self.scene(street.mean(1))[:, None]
        pair = torch.cat((v, v-v.mean(1, keepdim=True), v*a, (v-a).abs()), -1)
        return base + .05*self.score(pair).squeeze(-1).tanh()


def tiny(state):
    net = convnext_tiny(weights=None, stochastic_depth_prob=0.)
    net.load_state_dict(state)
    return net.features


class Encoder(nn.Module):
    def __init__(self, state, satellite):
        super().__init__()
        self.body = tiny(state)
        self.project = nn.Conv2d(768, 256, 1)
        self.satellite = satellite
        self.position = nn.Parameter(torch.randn(1, 128 if satellite else 512, 256)*.02)

    def forward(self, x):
        if self.satellite:
            center = F.interpolate(x[:, :, 128:384, 128:384], (512, 512), mode="bilinear",
                                   align_corners=False)
            x = torch.cat((x, center))
        x = self.project(self.body(x))
        if self.satellite:
            x = torch.cat(F.avg_pool2d(x, 2).flatten(2).chunk(2), dim=2)
        return x.flatten(2).transpose(1, 2) + self.position


def classifier():
    return nn.Sequential(nn.Linear(256, 64), nn.LeakyReLU(.3), nn.Dropout(.2), nn.Linear(64, 3))


class Estimator(nn.Module):
    def __init__(self, path):
        super().__init__()
        state = weights(path, TINY_SHA)
        self.street = Encoder(state, False)
        self.overhead = Encoder(state, True)
        self.query = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128))
        self.kv = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))
        self.reader = nn.Linear(128, 256)
        self.film = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 512))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.alpha = nn.Parameter(torch.tensor(.25))
        self.gnorm = nn.LayerNorm(256)
        self.snorm = nn.LayerNorm(256)
        self.head = nn.Sequential(nn.Linear(768, 256), nn.GELU(), classifier())
        self.aux = classifier()

    def forward(self, street, satellite, heat, confidence):
        def heads(x):
            return x.reshape(len(x), -1, 2, 64).transpose(1, 2)
        r = confidence.detach().sigmoid()[:, None]
        q = heads(self.query(street))
        k, v = self.kv(satellite[:, :64]).chunk(2, -1)
        prior = F.interpolate(heat, (8, 8), mode="bilinear", align_corners=False).flatten(1)
        scores = q @ heads(k).transpose(-1, -2)/8 + (self.alpha.clamp(0, 1)*r*prior)[:, None, None]
        context = (scores.softmax(-1) @ heads(v)).transpose(1, 2).reshape(len(q), -1, 128)
        gamma, beta = self.film(self.reader(context)).tanh().chunk(2, -1)
        w = .25 + .75*r
        g = self.gnorm((street + .1*w[:, :, None]*(gamma*self.query[0](street)+beta)).mean(1))
        s = self.snorm(satellite.mean(1))*w
        return self.head(torch.cat((g, s, g*s), 1))


class Joint(nn.Module):
    def __init__(self, cvusa, tiny_path):
        super().__init__()
        self.geo = Global(cvusa)
        self.matcher = Matcher(CONFIG)
        self.selector = Selector()
        self.confidence = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
        self.est = Estimator(tiny_path)

    def extract(self, images, view):
        vector, mid, high = parallel(self.geo, images, True)
        return vector, self.matcher.encode(mid, high, view)

    def pairs(self, g, s, global_score):
        chunks = [self.matcher(x, y) for x, y in zip(g.split(16), s.split(16))]
        local, evidence, stats, heat = [torch.cat(values) for values in zip(*chunks)]
        inputs = torch.cat((global_score[:, None], local[:, None], stats), dim=1)
        return local, evidence, heat, self.confidence(inputs).squeeze(1)


def order(scores, ids):
    by_id = ids.argsort(dim=1, stable=True)
    return by_id.gather(1, scores.gather(1, by_id).argsort(dim=1, descending=True, stable=True))
