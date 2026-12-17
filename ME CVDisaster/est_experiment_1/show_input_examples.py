from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont

from common import ROOT, read_json


def main():
    cases = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    output = ROOT / '.local-cache/input-examples-20261217'
    output.mkdir(exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
    small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 18)
    for row in cases['targets'][1:]:
        images = {}
        for name, size in (('ground', (512, 1024)), ('satellite', (512, 512))):
            path = Path(cases['data_root']) / row[name]
            images[name] = tf.image.resize(tf.io.decode_png(tf.io.read_file(str(path)), channels=3), size)
        satellite = images['satellite']
        center = tf.keras.layers.CenterCrop(256, 256)(satellite)
        np.testing.assert_array_equal(center.numpy(), satellite[128:384, 128:384].numpy())
        images['center'] = tf.keras.layers.Resizing(512, 512)(center)
        canvas = Image.new('RGB', (1064, 900), '#f3f5f8')
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 12), f"真实配对样本 {row['sample_id']}", font=font, fill='#172334')
        draw.text((20, 47), '街景输入 1024×512', font=font, fill='#172334')
        for name, position in (('ground', (20, 80)), ('satellite', (20, 366)), ('center', (552, 366))):
            pixels = np.clip(np.rint(images[name].numpy()), 0, 255).astype(np.uint8)
            picture = Image.fromarray(pixels)
            picture.save(output / f"{row['sample_id']}_{name}.png")
            if name == 'ground':
                picture = picture.resize((512, 256), Image.Resampling.BILINEAR)
            canvas.paste(picture, position)
        draw.text((20, 338), '完整卫星输入 512×512', font=font, fill='#172334')
        draw.text((552, 338), '中心 256×256 → 放大至 512×512', font=font, fill='#172334')
        # 标框仅用于展示，模型输入没有标框。
        draw.rectangle((148, 494, 403, 749), outline='#ff3333', width=3)
        draw.text((552, 100), '下方红框表示右侧图的来源区域', font=font, fill='#172334')
        draw.text((552, 143), '截取正中央，保留原图四分之一面积', font=small, fill='#344256')
        draw.text((552, 178), '宽度和高度分别放大两倍', font=small, fill='#344256')
        draw.text((552, 213), '放大使用插值，不会增加原图细节', font=small, fill='#344256')
        path = output / f"{row['sample_id']}_comparison.png"
        canvas.save(path)
        print(path)


if __name__ == '__main__':
    main()
