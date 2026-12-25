import math

import torch
from torch.nn import functional as F

from model import parallel, order
from train import accumulate, balance, global_loss, groups
from margin import joint_margin


@torch.no_grad()
def epoch_weights(scores, candidates):
    # 只使用本轮训练图库的全局前五名，缺席的配对也保留基础监督。
    n = len(scores)
    if scores.shape != (n, n) or candidates.shape != (n, 20):
        raise ValueError("全局检索维度异常")
    top = candidates[:, :5]
    prob = (scores.gather(1, top)/.05).softmax(1)
    positive = top == torch.arange(n, device=top.device)[:, None]
    raw = 1+(prob*positive).sum(1)
    if not torch.isfinite(raw).all() or (raw > 2.000001).any():
        raise FloatingPointError("样本权重异常")
    return raw/raw.mean()


def paired_loss(logits, auxiliary, labels, weights):
    if weights.shape != labels.shape or weights.requires_grad:
        raise ValueError("分类权重应为每个查询一个常量")
    delta = logits.softmax(1)-F.one_hot(labels, 3)
    ordinal = .5*delta.cumsum(1)[:, :2].square().sum(1)
    main = F.cross_entropy(logits, labels, reduction="none")
    aux = F.cross_entropy(auxiliary, labels, reduction="none")
    return ((1.3*main+.2*ordinal+.1*aux)*weights).mean()


def local_losses(model, data, idx, candidates, weights, check=False, diagnostics=None):
    device = data.device
    b = len(idx)
    row = torch.arange(b, device=device)
    labels = data.labels[idx]
    target = idx.to(device)
    natural = candidates.to(device)
    # 第 21 列只参与真实配对监督。
    columns = torch.cat((candidates, idx[:, None]), dim=1)
    unique, inverse = columns.unique(return_inverse=True)
    inverse = inverse.to(device)
    g, gt = model.extract(data.read(idx, 0), "ground")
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
    top = order(base[:, :20], natural)[:, :5]
    positive = natural == target[:, None]
    valid = positive.any(1)
    pos = positive.long().argmax(1)
    hardest = base[:, :20].masked_fill(positive, -torch.inf).argmax(1)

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
    winner = top.gather(1, order(z, five)[:, :1]).flatten()
    wrong = natural[row, winner] != target
    indices = torch.cat((target, natural[row, winner][wrong]))
    sat_ids, back = indices.unique(return_inverse=True)
    sat = parallel(model.est.overhead, data.read(sat_ids.cpu(), 3))[back]
    logits = model.est(street, sat[:b], heat[:, 20], confidence[:, 20])
    auxiliary = model.est.aux(sat[:b].mean(1))
    if weights is None:
        est = paired_loss(logits, auxiliary, labels, logits.new_ones(b))
        joint, values = joint_margin(z, hit, logits, labels)
        if diagnostics is not None:
            diagnostics[0].append(values)
    else:
        est = paired_loss(logits, auxiliary, labels, weights[idx].to(device))
        p = (F.softmax(z/.05, 1)*hit).sum(1)
        q = logits.softmax(1)[row, labels]
        joint = (1-p*q).mean()
    wrong_loss = joint.new_zeros(())
    if wrong.any():
        alternate = model.est(street[wrong], sat[b:], heat[row, winner][wrong].detach(),
                              confidence[row, winner][wrong])
        wrong_loss = F.cross_entropy(alternate, labels[wrong], reduction="sum")/b
        joint = joint + .1*wrong_loss
    if diagnostics is not None:
        correct = logits.detach().argmax(1) == labels
        if wrong.any():
            correct[wrong] = alternate.detach().argmax(1) == labels[wrong]
        diagnostics[1].append(2*(~wrong).long()+correct.long())
    if check:
        dz = torch.autograd.grad(joint, z, retain_graph=True)[0]
        if (dz[hit] > 1e-6).any() or (dz[~hit] < -1e-6).any():
            raise RuntimeError("候选梯度方向异常")
    counts = [int(valid.sum()), int(hit.sum()), int((~wrong).sum()), len(unique)]
    return (geo, est, joint), counts, (blocks, s, st), wrong_loss.detach()


def step(model, opts, data, idx, candidates, number, total, per_epoch, check, diagnostics):
    params = groups(model)
    for opt, warm, peak, initial in zip(opts, (per_epoch, 10), (.0005, .01), (0., .001)):
        warm = min(warm, total)
        opt.param_groups[0]["lr"] = (initial+(peak-initial)*(number+1)/warm if number < warm else
                                    peak*.5*(1+math.cos(math.pi*(number-warm)/(total-warm))))
        opt.zero_grad(set_to_none=True)
    global_value = global_loss(model, data, idx)
    extra = {}
    sums = torch.zeros(4, device=data.device)
    counts = [0, 0, 0, 0]
    for sub in idx.split(2 if data.device.type == "cuda" else 1):
        terms, ns, replay, wrong_loss = local_losses(model, data, sub, candidates[sub], None, check, diagnostics)
        weight = len(sub)/len(idx)
        sums += torch.stack((*terms, wrong_loss)).detach()*weight
        counts = [x+y for x, y in zip(counts, ns)]
        accumulate(model, params, extra, terms, weight, replay)
        del terms, replay
    stats = []
    for group in params:
        norms = torch.stack([extra[p].square().sum() for p in group if p in extra] + [sums.new_zeros(())]).sum().sqrt()
        base = torch.stack([p.grad.square().sum() for p in group if p.grad is not None]).sum().sqrt()
        stats.append(balance(group, extra, .25))
        after = base*stats[-1][1]
        stats[-1].extend([norms.item(), after.item()])
    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            raise RuntimeError(f"未参与优化 {name}")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    for opt in opts:
        opt.step()
    return dict(losses=[global_value]+sums.tolist(), counts=counts, gradients=stats)
