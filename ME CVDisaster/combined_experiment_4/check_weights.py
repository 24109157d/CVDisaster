import argparse
from pathlib import Path

import numpy as np
import torch

from run4 import Bank, Joint, index, split
from train import local_losses as reference
from weighting import epoch_weights, local_losses


def check(args):
    torch.manual_seed(42)
    train, _ = split(args.data, False, True)
    bank = Bank(args.data, train, torch.device("cpu"))
    net = Joint(args.cvusa, args.weights).eval()
    scores, candidates, _, _ = index(net, bank)
    weights = epoch_weights(scores.requires_grad_(), candidates)
    assert not weights.requires_grad
    torch.testing.assert_close(weights.mean(), weights.new_tensor(1.))
    prob = torch.softmax(scores.detach().double().gather(1, candidates[:, :5])/.05, dim=1)
    raw = [1+float(prob[i, row.tolist().index(i)]) if i in row.tolist() else 1
           for i, row in enumerate(candidates[:, :5])]
    np.testing.assert_allclose(weights.numpy(), np.array(raw)/np.mean(raw), rtol=1e-6)
    easy, hard = weights.argmax(), weights.argmin()
    assert weights[easy] > 1 > weights[hard]
    with torch.no_grad():
        for i in (easy, hard):
            idx = i.reshape(1)
            inputs = (net, bank, idx, candidates[idx])
            original, counts, _, wrong = reference(*inputs)
            updated, current, _, other = local_losses(*inputs, weights)
            assert counts == current
            torch.testing.assert_close(original[0], updated[0])
            torch.testing.assert_close(original[1]*weights[i], updated[1])
            torch.testing.assert_close(original[2], updated[2])
            torch.testing.assert_close(wrong, other)
            margin, active, _, auxiliary = local_losses(*inputs, None)
            assert counts == active
            torch.testing.assert_close(original[0], margin[0])
            torch.testing.assert_close(original[1], margin[1])
            torch.testing.assert_close(wrong, auxiliary)
    print("WEIGHTS_OK", len(train), weights.min().item(), weights.max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("cvusa", "weights", "data"):
        parser.add_argument("--"+name, type=Path, required=True)
    check(parser.parse_args())
