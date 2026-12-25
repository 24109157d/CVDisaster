import torch


def joint_margin(z, hit, logits, labels):
    # 仅对自然前五包含真实地点的行计算，空张量求和仍保留梯度。
    eligible = hit.any(1)
    positive = hit[eligible]
    scores = z[eligible].float()
    classes = logits[eligible].float()
    y = labels[eligible, None]
    correct = torch.arange(classes.size(1), device=z.device) == y
    geo = (scores[positive] - scores.masked_fill(positive, -torch.inf).amax(1)) / .05
    est = classes.gather(1, y).flatten() - classes.masked_fill(correct, -torch.inf).amax(1)
    terms = torch.stack((torch.zeros_like(geo), -geo, -est), 1)
    loss = torch.logsumexp(terms, 1).sum() / len(z)
    slopes = terms.detach().softmax(1)[:, 1:]
    return loss, torch.cat((-terms.detach()[:, 1:], slopes), 1)


def diagnostics(rows, outcomes):
    values = torch.cat(rows).cpu()
    if not values.isfinite().all():
        raise FloatingPointError("联合分差异常")
    report = dict(eligible=len(values), outcomes=torch.cat(outcomes).bincount(minlength=4).tolist())
    if len(values):
        report.update(quantiles=torch.quantile(values[:, :2], torch.tensor([.1, .5, .9]), dim=0).tolist(),
                      mean_abs_grad=values[:, 2:].mean(0).tolist(),
                      ties=(values[:, :2] == 0).sum(0).tolist())
    return report
