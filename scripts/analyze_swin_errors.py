"""Export real validation predictions and illustrated error examples for a DL classifier."""
import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.inspection import load_inspector
from scripts.benchmark_dl_multilabel import WoodImages


def font(size, bold=False):
    path = Path('C:/Windows/Fonts') / ('arialbd.ttf' if bold else 'arial.ttf')
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def boxes_for(path, class_id, size):
    w, h = size
    boxes = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        c, x, y, bw, bh = map(float, line.split())
        if int(c) == class_id:
            boxes.append((max(0, (x-bw/2)*w), max(0, (y-bh/2)*h),
                          min(w, (x+bw/2)*w), min(h, (y+bh/2)*h)))
    return boxes


def choose_examples(truth, pred, scores, thresholds, per_group):
    used, groups = set(), {}
    for group in ('confusion', 'false_negative', 'false_positive', 'correct'):
        candidates = []
        for i in range(len(truth)):
            fp = np.flatnonzero(pred[i] & ~truth[i])
            fn = np.flatnonzero(truth[i] & ~pred[i])
            if group == 'confusion' and len(fp) and len(fn):
                c = int(fn[np.argmax(thresholds[fn]-scores[i, fn])])
                rank = float(thresholds[c]-scores[i, c])
            elif group == 'false_negative' and len(fn):
                c = int(fn[np.argmax(thresholds[fn]-scores[i, fn])])
                rank = float(thresholds[c]-scores[i, c])
            elif group == 'false_positive' and len(fp):
                c = int(fp[np.argmax(scores[i, fp]-thresholds[fp])])
                rank = float(scores[i, c]-thresholds[c])
            elif group == 'correct' and not len(fp) and not len(fn) and truth[i].any():
                c = int(np.flatnonzero(truth[i])[np.argmax(scores[i, truth[i]])])
                rank = float(scores[i, c])
            else:
                continue
            candidates.append((rank, i, c))
        candidates.sort(reverse=True)
        selected, classes = [], set()
        for diverse in (True, False):
            for _, i, c in candidates:
                if len(selected) >= per_group:
                    break
                if i in used or (diverse and c in classes):
                    continue
                selected.append((i, c))
                used.add(i)
                classes.add(c)
        groups[group] = selected
    return groups


def make_card(path, label_path, classes, truth, pred, scores, thresholds, group, focus):
    with Image.open(path) as opened:
        original = opened.convert('RGB')
    boxes = boxes_for(label_path, focus, original.size) if truth[focus] else []
    marked = original.copy()
    draw = ImageDraw.Draw(marked)
    for box in boxes:
        draw.rectangle(box, outline='#00e5ff', width=max(3, original.width//400))
    canvas = Image.new('RGB', (1100, 660), '#151c24')
    draw = ImageDraw.Draw(canvas)
    names = lambda mask: ', '.join(c for c, flag in zip(classes, mask) if flag) or 'Aucune'
    draw.text((20, 12), f'{group}  |  {path.name}', font=font(25, True), fill='white')
    for y, prefix, value in ((48, 'Réel', names(truth)), (78, 'Prédit', names(pred))):
        draw.text((20, y), f'{prefix} : {value}', font=font(19), fill='#e0e9f0')
    draw.text((20, 108), f'{classes[focus]}  |  score {scores[focus]:.3f}  |  seuil {thresholds[focus]:.3f}',
              font=font(19, True), fill='#ffcb72')
    view = ImageOps.contain(marked, (1060, 365))
    canvas.paste(view, ((1100-view.width)//2, 145+(365-view.height)//2))
    if boxes:
        box = max(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
        x1,y1,x2,y2 = box
        pad = max(25, (x2-x1)*0.3, (y2-y1)*0.3)
        crop = original.crop((max(0,int(x1-pad)), max(0,int(y1-pad)),
                              min(original.width,int(x2+pad)), min(original.height,int(y2+pad))))
        crop = ImageOps.contain(crop, (340, 130))
        canvas.paste(crop, (20, 520))
        note = 'Zoom sur une boîte réelle de la classe étudiée. Les contours cyan viennent des annotations.'
    else:
        note = 'Aucune boîte réelle pour la classe prédite. Le classifieur ne fournit pas de localisation.'
    draw.multiline_text((390, 530) if boxes else (20, 535), textwrap.fill(note, 63),
                        font=font(18), fill='#c0d0dc', spacing=5)
    return canvas


def make_overview(output, examples):
    groups = ('correct', 'false_positive', 'false_negative', 'confusion')
    sheet = Image.new('RGB', (1650, 990), '#151c24')
    for index, group in enumerate(groups):
        items = examples.get(group, [])
        if not items:
            continue
        item = items[1] if group == 'confusion' and len(items) > 1 else items[0]
        with Image.open(output/item['card']) as card:
            sheet.paste(card.resize((825, 495), Image.Resampling.LANCZOS),
                        ((index % 2)*825, (index // 2)*495))
    sheet.save(output/'overview.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/wood_yolo')
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'results/dl_multilabel/swin_t/best.pt')
    parser.add_argument('--output', type=Path, default=ROOT/'results/error_analysis/swin_t')
    parser.add_argument('--limit', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--examples', type=int, default=3)
    args = parser.parse_args()
    if args.limit < 0 or args.examples < 1 or args.output.exists():
        parser.error('Utilisez des limites valides et un nouveau dossier de sortie.')
    torch.set_num_threads(4)
    model, device, transform, classes, thresholds = load_inspector('dl', args.checkpoint)
    names = yaml.safe_load((args.data/'data.yaml').read_text(encoding='utf-8'))['names']
    names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
    if names != classes:
        raise ValueError('Les classes du modèle et du dataset diffèrent.')
    dataset = WoodImages(args.data, 'val', args.limit, args.seed+1, len(classes), transform)
    scores = []
    with torch.inference_mode():
        for images, _ in DataLoader(dataset, batch_size=16, shuffle=False):
            scores.append(model(images.to(device)).sigmoid().cpu().numpy())
    scores = np.concatenate(scores)
    truth = np.asarray(dataset.targets, dtype=bool)
    thresholds = np.asarray(thresholds)
    pred = scores >= thresholds
    groups = choose_examples(truth, pred, scores, thresholds, args.examples)
    args.output.mkdir(parents=True)
    with (args.output/'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['image','class','true','predicted','score','threshold'])
        for i, path in enumerate(dataset.paths):
            for j, name in enumerate(classes):
                writer.writerow([path.name, name, int(truth[i,j]), int(pred[i,j]),
                                 float(scores[i,j]), float(thresholds[j])])
    with (args.output/'per_class.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['class','TP','FP','FN','TN','precision','recall'])
        for j, name in enumerate(classes):
            t, p = truth[:,j], pred[:,j]
            tp, fp, fn, tn = (int(x.sum()) for x in (t&p, ~t&p, t&~p, ~t&~p))
            writer.writerow([name,tp,fp,fn,tn,tp/(tp+fp) if tp+fp else '',tp/(tp+fn) if tp+fn else ''])
    manifest = {'validation_images': len(dataset), 'seed': args.seed+1,
                'f1_macro': float(f1_score(truth, pred, average='macro', zero_division=0)),
                'f1_micro': float(f1_score(truth, pred, average='micro', zero_division=0)),
                'checkpoint': str(args.checkpoint), 'examples': {}}
    for group, items in groups.items():
        folder = args.output/group
        folder.mkdir()
        manifest['examples'][group] = []
        for number, (i, focus) in enumerate(items, 1):
            path = dataset.paths[i]
            card = make_card(path, args.data/'labels/val'/f'{path.stem}.txt', classes,
                             truth[i], pred[i], scores[i], thresholds, group, focus)
            filename = f'{number:02d}_{path.stem}.png'
            card.save(folder/filename)
            manifest['examples'][group].append({'card': f'{group}/{filename}', 'image': path.name,
                'focus': classes[focus], 'true': [c for c,v in zip(classes, truth[i]) if v],
                'predicted': [c for c,v in zip(classes, pred[i]) if v]})
    (args.output/'summary.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    make_overview(args.output, manifest['examples'])
    print(json.dumps({k:v for k,v in manifest.items() if k != 'examples'}, indent=2))


if __name__ == '__main__':
    main()
