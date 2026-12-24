import math

import torch
from torch.nn import functional as F

from model import parallel, order


def ce(scores, labels):
    return F.cross_entropy(scores, labels, label_smoothing=.1)


def global_loss(model, data, idx):
    ground, satellite = data.augmented(idx)
    # 合并全批次分数计算 InfoNCE，分段重算图像编码的梯度。
    blocks = [ground.split(8), satellite.split(8)]
    with torch.no_grad():
        vectors = [torch.cat([parallel(model.geo, x) for x in parts]) for parts in blocks]
    g, s = [v.requires_grad_() for v in vectors]
    scores = model.geo.logit_scale.exp()*(g @ s.T)
    target = torch.arange(len(idx), device=scores.device)
    loss = .5*(ce(scores, target)+ce(scores.T, target))
    loss.backward()
    for parts, v in zip(blocks, vectors):
        for x, cached, grad in zip(parts, v.detach().split(8), v.grad.split(8)):
            feature = parallel(model.geo, x)
            torch.testing.assert_close(feature.detach(), cached, rtol=1e-4, atol=1e-5)
            feature.backward(grad)
    return loss.item()


def local_losses(model, data, idx, candidates, check=False):
    device = data.device
    b = len(idx)
    row = torch.arange(b, device=device)
    y = data.labels[idx]
    # 最后一列仅供监督，绝不进入自然前五名。
    columns = torch.cat((candidates, idx[:, None]), dim=1)
    unique, inverse = columns.unique(return_inverse=True)
    inverse = inverse.to(device)
    g, gt = model.extract(data.read(idx, 0), "ground")
    # 候选编码保留输出和梯度，逐组重放相同像素，限制同时保留的激活。
    blocks = data.read(unique, 1).split(8 if device.type == "cuda" else 2)
    with torch.no_grad():
        features = [model.extract(block, "satellite") for block in blocks]
    s, st = [torch.cat(part).requires_grad_() for part in zip(*features)]
    glob = (g[:, None]*s[inverse]).sum(-1)
    local, evidence, heat, confidence = model.pairs(
        gt.repeat_interleave(21, 0), st[inverse.flatten()], glob.flatten())
    local = local.view(b, 21)
    confidence = confidence.view(b, 21)
    heat = heat.view(b, 21, 1, 12, 12)
    base = .6*glob+.4*local
    natural = candidates.to(device)
    target = idx.to(device)
    rank = order(base[:, :20], natural)
    top = rank[:, :5]
    positive = natural == target[:, None]
    valid = positive.any(1)
    pos = positive.long().argmax(1)
    hardest = base[:, :20].masked_fill(positive, -torch.inf).argmax(1)
    # 缺席时单独加入正例。已在候选中的正例只计一次。
    def supervised(values, temperature):
        present = F.cross_entropy(values[:, :20]/temperature, pos, reduction="none", label_smoothing=.1)
        absent = F.cross_entropy(values/temperature, torch.full_like(pos, 20),
                                 reduction="none", label_smoothing=.1)
        return torch.where(valid, present, absent).mean()
    geo = .5*supervised(local, .07)+.5*supervised(base, .05)
    geo = geo + .05*(F.softplus(-confidence[:, 20])+F.softplus(confidence[row, hardest])).mean()
    street = parallel(model.est.street, data.read(idx, 2))
    five = natural.gather(1, top)
    z = model.selector(evidence.reshape(b, 21, -1)[row[:, None], top], street, base.gather(1, top))
    hit = five == target[:, None]
    geo = geo - (F.log_softmax(z/.05, 1)*hit).sum()/b
    p = (F.softmax(z/.05, 1)*hit).sum(1)
    winner = top.gather(1, order(z, five)[:, :1]).flatten()
    wrong = natural[row, winner] != target
    indices = torch.cat((target, natural[row, winner][wrong]))
    sat_ids, back = indices.unique(return_inverse=True)
    sat = parallel(model.est.overhead, data.read(sat_ids.cpu(), 3))[back]
    logits = model.est(street, sat[:b], heat[:, 20], confidence[:, 20])
    probabilities = logits.softmax(1)
    q = probabilities[row, y]
    ordinal = .5*(probabilities-F.one_hot(y, 3)).cumsum(1)[:, :2].square().sum(1).mean()
    est = 1.3*F.cross_entropy(logits, y)+.2*ordinal+.1*F.cross_entropy(model.est.aux(sat[:b].mean(1)), y)
    joint = (1-p*q).mean()
    wrong_loss = joint.new_zeros(())
    if wrong.any():
        alternate = model.est(street[wrong], sat[b:], heat[row, winner][wrong].detach(),
                              confidence[row, winner][wrong])
        wrong_loss = F.cross_entropy(alternate, y[wrong], reduction="sum")/b
        joint = joint + .1*wrong_loss
    if check:
        dz = torch.autograd.grad(joint, z, retain_graph=True)[0]
        if (dz[hit] > 1e-6).any() or (dz[~hit] < -1e-6).any():
            raise RuntimeError("候选梯度方向异常")
    counts = [int(valid.sum()), int(hit.sum()), int((~wrong).sum()), len(unique)]
    return (geo, est, joint), counts, (blocks, s, st), wrong_loss.detach()


def groups(model):
    return [list(model.geo.parameters()), list(model.matcher.parameters()) +
            list(model.selector.parameters()) + list(model.confidence.parameters()), list(model.est.parameters())]


def accumulate(model, params, extra, losses, weight, replay):
    # 将不同损失对同一参数的梯度分别累计。共享计算图在最后一次求导后释放。
    flat = [p for group in params for p in group]
    boundary = len(params[0])+len(params[1])
    blocks, s, st = replay
    routes = [[torch.zeros_like(s), torch.zeros_like(st)] for _ in range(2)]

    def add(p, grad, base):
        if base:
            if p.grad is None:
                p.grad = grad
            else:
                p.grad.add_(grad)
        elif p in extra:
            extra[p].add_(grad)
        else:
            extra[p] = grad

    for i, loss in enumerate(losses):
        gradients = torch.autograd.grad(loss*weight, flat+[s, st], retain_graph=i < 2, allow_unused=True)
        for j, (p, grad) in enumerate(zip(flat, gradients)):
            if grad is None:
                continue
            add(p, grad, (i == 0 and j < boundary) or (i == 1 and j >= boundary))
        for saved, grad in zip(routes[int(i != 0)], gradients[-2:]):
            if grad is not None:
                saved.add_(grad)
    del gradients
    start = 0
    for block in blocks:
        end = start+len(block)
        out = model.extract(block, "satellite")
        for x, original in zip(out, (s, st)):
            torch.testing.assert_close(x.detach(), original[start:end].detach(), rtol=1e-4, atol=1e-5)
        for j, route in enumerate(routes):
            grads = torch.autograd.grad(out, flat[:boundary], tuple(v[start:end] for v in route),
                                        retain_graph=j == 0, allow_unused=True)
            for p, grad in zip(flat, grads):
                if grad is not None:
                    add(p, grad, j == 0)
        start = end


def balance(group, extra, rho):
    pairs = [(p.grad, extra[p] if p in extra else torch.zeros_like(p)) for p in group if p.grad is not None]
    if not pairs:
        raise RuntimeError("缺少基础监督梯度")
    gg, hh, gh = torch.stack([torch.stack((torch.sum(g*g), torch.sum(h*h), torch.sum(g*h)))
                              for g, h in pairs]).sum(0).tolist()
    if not math.isfinite(gg+hh+gh):
        raise FloatingPointError("梯度异常")
    if gg <= 1e-24:
        return [0., 0., 0., 0.]
    projection = min(0., gh/gg)
    for g, h in pairs:
        h.add_(g, alpha=-projection)
    norm = torch.stack([torch.sum(h*h) for _, h in pairs]).sum().sqrt().item()
    scale = min(1., rho*math.sqrt(gg)/max(norm, 1e-30))
    dot = scale*torch.stack([torch.sum(g*h) for g, h in pairs]).sum().item()
    if dot < -1e-5*gg or norm*scale > (rho+1e-6)*math.sqrt(gg):
        raise FloatingPointError("投影后梯度异常")
    for g, h in pairs:
        g.add_(h, alpha=scale)
    return [gh/max(math.sqrt(gg*hh), 1e-30), norm*scale/math.sqrt(gg), float(gh < 0), dot]


def optimizers(model):
    geo, local, est = groups(model)
    return [torch.optim.AdamW(geo+local, lr=.0005, weight_decay=.01),
            torch.optim.SGD(est, lr=.01)]


def step(model, opts, data, idx, candidates, number, total, per_epoch, check):
    params = groups(model)
    for opt, warm, peak, initial in zip(opts, (per_epoch, 10), (.0005, .01), (0., .001)):
        warm = min(warm, total)
        lr = (initial+(peak-initial)*(number+1)/warm if number < warm else
              peak*.5*(1+math.cos(math.pi*(number-warm)/(total-warm))))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
    global_value = global_loss(model, data, idx)
    extra = {}
    sums = torch.zeros(4, device=data.device)
    counts = [0, 0, 0, 0]
    for sub in idx.split(2 if data.device.type == "cuda" else 1):
        terms, ns, replay, wrong_loss = local_losses(model, data, sub, candidates[sub], check)
        weight = len(sub)/len(idx)
        sums += torch.stack((*terms, wrong_loss)).detach()*weight
        counts = [x+y for x, y in zip(counts, ns)]
        accumulate(model, params, extra, terms, weight, replay)
        del terms, replay
    stats = [balance(group, extra, .25) for group in params]
    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            raise RuntimeError(f"未参与优化 {name}")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    for opt in opts:
        opt.step()
    return dict(losses=[global_value]+sums.tolist(), counts=counts, gradients=stats)
