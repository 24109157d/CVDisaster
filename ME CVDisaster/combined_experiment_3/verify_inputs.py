import argparse
from pathlib import Path

import torch

from data import Bank, image, prepare, split
from sample4geo.transforms import get_transforms_val


def verify(root):
    train, _ = split(root, False, True)
    bank = Bank(root, train, torch.device("cpu"))
    sat, ground = get_transforms_val((384, 384), (140, 768))
    maximum = 0.
    for i, name in enumerate(bank.images.names):
        idx = torch.tensor([i])
        aligned = image(root / "00_SVI_aligned" / name)
        overhead = image(root / "01_Satellite" / name)
        street = image(root / "00_SVI" / name)
        for column, reference in enumerate((ground(image=aligned[160:360])["image"],
                                            sat(image=overhead)["image"])):
            value = bank.read(idx, column)[0]
            maximum = max(maximum, (value-reference).abs().max().item())
            torch.testing.assert_close(value, reference, rtol=0., atol=1e-6)
        for column, pixels, width in ((2, street, 1024), (3, overhead, 512)):
            raw = torch.from_numpy(pixels).permute(2, 0, 1)
            if bank.rows[i][column].dtype != torch.uint8 or not torch.equal(raw, bank.rows[i][column]):
                raise ValueError(name)
            expected = prepare(raw[None].float(), bank.device, width)
            torch.testing.assert_close(bank.read(idx, column), expected, rtol=0., atol=0.)
        if not torch.equal(bank.rows[i][4], torch.from_numpy(aligned[160:350])):
            raise ValueError(name)
    print("INPUTS_OK", len(train), "geo_max_abs", maximum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
