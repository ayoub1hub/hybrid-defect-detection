"""Inspect a webcam or video file using a trained project model."""
import argparse
import sys
import time
import unicodedata
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.inspection import discover_models, draw_detections, inspect_image, load_inspector


def ascii_text(value):
    return unicodedata.normalize('NFKD', str(value)).encode('ascii', 'ignore').decode('ascii')


def select_model(models, index):
    if not models:
        raise SystemExit('Aucun modèle entraîné trouvé dans le projet.')
    for number, spec in enumerate(models, 1):
        print(f'{number}. {spec.label}')
    if index is None:
        if not sys.stdin.isatty():
            raise SystemExit('Indiquez un numéro avec --model.')
        try:
            index = int(input('Numéro du modèle : '))
        except (ValueError, EOFError):
            raise SystemExit('Numéro de modèle invalide.')
    if not 1 <= index <= len(models):
        raise SystemExit('Numéro de modèle invalide.')
    return models[index - 1]


def classification_caption(result):
    labels = [row for row in result['rows'] if row['Présent']]
    labels.sort(key=lambda row: row['Score'], reverse=True)
    return ', '.join(f"{row['Classe']} {row['Score']:.2f}" for row in labels[:4]) or 'Aucune classe retenue'


def annotate_frame(frame, spec, bundle, previous, infer, args):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if infer:
        if spec.backend == 'unet':
            from models.segmentation.inference import segment_image
            previous = {'mask': segment_image(image, bundle)}
        else:
            previous = inspect_image(spec.backend, bundle, image, confidence=args.confidence,
                                     iou=args.iou, imgsz=args.imgsz)
    if previous is None:
        return frame, previous, ''
    if spec.backend == 'unet':
        from models.segmentation.inference import overlay_mask
        mask = previous['mask']
        if mask.shape == frame.shape[:2]:
            image = overlay_mask(image, mask)
        caption = 'Segmentation'
    elif previous['task'] == 'detection':
        image = draw_detections(image, previous['rows'])
        caption = f"{len(previous['rows'])} detection(s)"
    else:
        caption = classification_caption(previous)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), previous, caption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='0', help='Numéro de webcam ou chemin vidéo')
    parser.add_argument('--model', type=int, help='Numéro du modèle dans la liste')
    parser.add_argument('--list-models', action='store_true')
    parser.add_argument('--output', type=Path, help='Nouveau fichier MP4 annoté')
    parser.add_argument('--stride', type=int, default=1, help='Analyser une image sur N')
    parser.add_argument('--max-width', type=int, default=960)
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--threads', type=int, default=4, help='Threads PyTorch sur CPU')
    parser.add_argument('--no-window', action='store_true', help='Traiter sans fenêtre')
    parser.add_argument('--max-frames', type=int, default=0, help='0 pour toute la vidéo')
    args = parser.parse_args()
    if min(args.stride, args.max_width, args.imgsz, args.threads) < 1 or args.max_frames < 0:
        parser.error('Les tailles et le pas doivent être positifs.')
    if not 0 <= args.confidence <= 1 or not 0 <= args.iou <= 1:
        parser.error('Les seuils doivent être compris entre 0 et 1.')
    models = discover_models(ROOT)
    if args.list_models:
        for number, spec in enumerate(models, 1):
            print(f'{number}. {spec.label}')
        return
    spec = select_model(models, args.model)
    camera = args.source.isdecimal()
    source = int(args.source) if camera else args.source
    if not camera and not Path(source).is_file():
        parser.error('Fichier vidéo introuvable.')
    if args.output and (args.output.exists() or args.output.suffix.lower() != '.mp4'):
        parser.error('La sortie doit être un nouveau fichier .mp4.')

    import torch
    torch.set_num_threads(args.threads)
    capture = cv2.VideoCapture(source)
    writer = None
    try:
        if not capture.isOpened():
            raise SystemExit('Impossible d’ouvrir la source vidéo.')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 1 <= fps <= 240:
            fps = 25.0
        print(f'Chargement de {spec.label}…', flush=True)
        bundle = load_inspector(spec.backend, spec.path)
        previous = None
        count = 0
        timestamps = deque(maxlen=30)
        print('Appuyez sur Q ou Échap pour quitter.', flush=True)
        while True:
            start = time.monotonic()
            timestamps.append(start)
            rate = ((len(timestamps) - 1) / max(start - timestamps[0], 1e-6)
                    if len(timestamps) > 1 else 0.0)
            ok, frame = capture.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > args.max_width:
                frame = cv2.resize(frame, (args.max_width, max(1, round(h * args.max_width / w))),
                                   interpolation=cv2.INTER_AREA)
            infer = count % args.stride == 0
            annotated, previous, caption = annotate_frame(frame, spec, bundle, previous, infer, args)
            header = f'{spec.label} | {rate:.1f} FPS | frame {count + 1}'
            if not infer:
                caption += ' [previous result]'
            lines = [ascii_text(header), ascii_text(caption)]
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 53), (35, 39, 43), -1)
            for line_no, line in enumerate(lines):
                cv2.putText(annotated, line[:120], (10, 21 + 23 * line_no),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
            if args.output and writer is None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                out_h, out_w = annotated.shape[:2]
                writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h))
                if not writer.isOpened():
                    raise SystemExit('Impossible de créer la vidéo de sortie.')
            if writer is not None:
                writer.write(annotated)
            count += 1
            if not args.no_window:
                cv2.imshow('Inspection video - Q pour quitter', annotated)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
                if not camera:
                    time.sleep(max(0, 1 / fps - (time.monotonic() - start)))
            if args.max_frames and count >= args.max_frames:
                break
        print(f'{count} image(s) traitée(s).', flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
