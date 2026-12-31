"""Build visual review sheets for the YOLO audit. READ-ONLY on the dataset.

Writes only under --out (default data/audit/review):
  empty_all.csv        every image whose label file is empty
  empty_sample.csv     random sample to review (fill the 'verdict' column)
  empty_sheet_XX.jpg   contact sheets of that sample (full image + file name)
  boxes_review.csv     boxes to review (fill the 'verdict' column)
  boxes_<group>_XX.jpg each tile = crop without box | same crop with box in red

Box groups (a box goes to the first matching group):
  overgrown        every 'overgrown' box
  one_px           both sides <= --one-px pixels (default 2)
  quartzity_tiny   Quartzity with a side < --tiny-px (default 4)
  kwc_tiny         knot_with_crack with a side < --tiny-px
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SPLITS = ("train", "val", "test")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FONT = ImageFont.load_default()


def read_names(path: Path) -> list[str]:
    names, on = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "names:":
            on = True
        elif on and line.startswith("  ") and ":" in line:
            names.append(line.strip().split(":", 1)[1].strip())
    if not names:
        raise SystemExit(f"Aucune classe dans {path}")
    return names


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sheet(tiles: list[Image.Image], cols: int, rows: int, path_prefix: Path) -> int:
    """Pack equally sized tiles into numbered sheets. Returns number of sheets."""
    per = cols * rows
    if not tiles:
        return 0
    tw, th = tiles[0].size
    n = 0
    for start in range(0, len(tiles), per):
        canvas = Image.new("RGB", (cols * tw, rows * th), (30, 30, 30))
        for k, tile in enumerate(tiles[start:start + per]):
            canvas.paste(tile, ((k % cols) * tw, (k // cols) * th))
        n += 1
        canvas.save(f"{path_prefix}_{n:02d}.jpg", quality=92)
    return n


def caption(img: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 13], fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 0), font=FONT)
    return img


def empty_tile(path: Path, label: str, size=(600, 450)) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail(size)
        tile = Image.new("RGB", size, (60, 60, 60))
        tile.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    return caption(tile, label)


def box_tile(path: Path, box_px: tuple[float, float, float, float], label: str, side=192) -> Image.Image:
    xc, yc, bw, bh = box_px
    with Image.open(path) as im:
        im = im.convert("RGB")
        W, H = im.size
        s = int(min(max(96, max(bw, bh) * 6), W, H))
        x0 = int(min(max(xc - s / 2, 0), W - s))
        y0 = int(min(max(yc - s / 2, 0), H - s))
        crop = im.crop((x0, y0, x0 + s, y0 + s)).resize((side, side), Image.LANCZOS)
    k = side / s
    plain = crop.copy()
    d = ImageDraw.Draw(crop)
    bx0, by0 = (xc - bw / 2 - x0) * k, (yc - bh / 2 - y0) * k
    bx1, by1 = (xc + bw / 2 - x0) * k, (yc + bh / 2 - y0) * k
    d.rectangle([bx0 - 3, by0 - 3, bx1 + 3, by1 + 3], outline=(255, 0, 0), width=1)
    tile = Image.new("RGB", (side * 2, side + 14), (0, 0, 0))
    tile.paste(plain, (0, 14))
    tile.paste(crop, (side, 14))
    return caption(tile, label)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/wood_yolo"))
    ap.add_argument("--out", type=Path, default=Path("data/audit/review"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-empty", type=int, default=60, help="empty images to review")
    ap.add_argument("--n-per-group", type=int, default=40, help="max boxes per group (overgrown: all)")
    ap.add_argument("--tiny-px", type=float, default=4.0)
    ap.add_argument("--one-px", type=float, default=2.0)
    a = ap.parse_args()

    names = read_names(a.data / "data.yaml")
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    empties: list[dict] = []
    groups: dict[str, list[dict]] = {g: [] for g in ("overgrown", "one_px", "quartzity_tiny", "kwc_tiny")}

    for split in SPLITS:
        for img in sorted(p for p in (a.data / "images" / split).iterdir() if p.suffix.lower() in EXTS):
            lab = a.data / "labels" / split / f"{img.stem}.txt"
            if not lab.exists():
                continue
            lines = [l.strip() for l in lab.read_text(encoding="utf-8").splitlines() if l.strip()]
            rel = img.relative_to(a.data).as_posix()
            if not lines:
                empties.append({"split": split, "image": rel})
                continue
            with Image.open(img) as im:
                W, H = im.size
            for n, line in enumerate(lines, 1):  # same numbering as audit_yolo.py
                p = line.split()
                if len(p) != 5:
                    continue
                cls = int(p[0])
                xc, yc, bw, bh = (float(v) for v in p[1:])
                wpx, hpx = bw * W, bh * H
                name = names[cls]
                if name == "overgrown":
                    g = "overgrown"
                elif wpx <= a.one_px and hpx <= a.one_px:
                    g = "one_px"
                elif name == "Quartzity" and min(wpx, hpx) < a.tiny_px:
                    g = "quartzity_tiny"
                elif name == "knot_with_crack" and min(wpx, hpx) < a.tiny_px:
                    g = "kwc_tiny"
                else:
                    continue
                groups[g].append({"group": g, "split": split, "image": rel, "line": n, "class": name,
                                  "w_px": round(wpx, 1), "h_px": round(hpx, 1), "verdict": "",
                                  "_box": (xc * W, yc * H, wpx, hpx)})

    # 1) empty images
    write_csv(a.out / "empty_all.csv", empties, ["split", "image"])
    sample = rng.sample(empties, min(a.n_empty, len(empties)))
    write_csv(a.out / "empty_sample.csv", [dict(r, verdict="") for r in sample], ["split", "image", "verdict"])
    tiles = [empty_tile(a.data / r["image"], f"{i + 1}. {r['image']}") for i, r in enumerate(sample)]
    n_sheets = sheet(tiles, 3, 2, a.out / "empty_sheet")
    print(f"Images sans annotation: {len(empties)} (par split: "
          + ", ".join(f"{s}={sum(r['split'] == s for r in empties)}" for s in SPLITS) + ")")
    print(f"  échantillon: {len(sample)} images -> {n_sheets} planches empty_sheet_XX.jpg")

    # 2) boxes
    review_rows = []
    for g, rows in groups.items():
        picked = rows if g == "overgrown" else rng.sample(rows, min(a.n_per_group, len(rows)))
        tiles = [box_tile(a.data / r["image"], r["_box"],
                          f"{i + 1}. {r['class']} {r['w_px']}x{r['h_px']}px {Path(r['image']).stem}")
                 for i, r in enumerate(picked)]
        n_sheets = sheet(tiles, 3, 4, a.out / f"boxes_{g}")
        review_rows += [{k: v for k, v in r.items() if k != "_box"} for r in picked]
        print(f"Boîtes {g}: {len(rows)} trouvées, {len(picked)} à revoir -> {n_sheets} planches")
    write_csv(a.out / "boxes_review.csv", review_rows,
              ["group", "split", "image", "line", "class", "w_px", "h_px", "verdict"])
    print(f"Terminé. Rien n'a été modifié dans {a.data}. Sorties: {a.out}")


if __name__ == "__main__":
    main()