#!/usr/bin/env python3
"""Convert DeepPCB annotations (space-delimited x1 y1 x2 y2 class_id[1..6]) to YOLO format."""

from __future__ import annotations

import os
import random
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
DEEPPCB_DATA = ROOT_DIR / "data" / "raw" / "DeepPCB" / "PCBData"
OUT_DIR = ROOT_DIR / "data" / "processed" / "deeppcb_yolo"

CLASS_NAMES = [
    "open",
    "short",
    "mousebite",
    "spur",
    "copper",
    "pinhole",
]


def _parse_manifest(manifest_path: Path) -> list[tuple[Path, Path, str]]:
    records: list[tuple[Path, Path, str]] = []
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        img_rel, ann_rel = line.split()
        stem = Path(img_rel).stem
        test_img = DEEPPCB_DATA / Path(img_rel).parent / f"{stem}_test.jpg"
        ann_file = DEEPPCB_DATA / ann_rel
        if not test_img.exists() or not ann_file.exists():
            raise FileNotFoundError(f"Missing DeepPCB asset: {test_img} or {ann_file}")
        records.append((test_img, ann_file, stem))
    return records


def _convert_boxes(ann_file: Path, img_w: int, img_h: int, counts: Counter) -> list[str]:
    yolo_lines: list[str] = []
    for raw in ann_file.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().replace(",", " ").split()
        if len(parts) != 5:
            continue
        x1, y1, x2, y2, cls_raw = map(int, parts)
        cls_id = cls_raw - 1  # DeepPCB 1..6 -> YOLO 0..5
        if cls_id < 0 or cls_id >= len(CLASS_NAMES):
            continue
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)
        xc = ((x_min + x_max) / 2.0) / img_w
        yc = ((y_min + y_max) / 2.0) / img_h
        bw = (x_max - x_min) / img_w
        bh = (y_max - y_min) / img_h
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)
        yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        counts[CLASS_NAMES[cls_id]] += 1
    return yolo_lines


def main() -> int:
    if not DEEPPCB_DATA.exists():
        print("DeepPCB not found. Run scripts/fetch_datasets.py first.", file=sys.stderr)
        return 1

    trainval = _parse_manifest(DEEPPCB_DATA / "trainval.txt")
    test_records = _parse_manifest(DEEPPCB_DATA / "test.txt")

    rng = random.Random(42)
    shuffled = list(trainval)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(0.10 * len(shuffled))))
    splits = {
        "val": shuffled[:val_count],
        "train": shuffled[val_count:],
        "test": test_records,
    }

    counts: Counter = Counter()
    for split_name, items in splits.items():
        img_out_dir = OUT_DIR / "images" / split_name
        lbl_out_dir = OUT_DIR / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for test_img, ann_file, stem in items:
            dst_img = img_out_dir / f"{stem}_test.jpg"
            if dst_img.is_symlink() or dst_img.exists():
                dst_img.unlink()
            os.symlink(test_img.resolve(), dst_img)

            with Image.open(test_img) as im:
                w, h = im.size
            yolo_lines = _convert_boxes(ann_file, w, h, counts)
            (lbl_out_dir / f"{stem}_test.txt").write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
                encoding="utf-8",
            )

    dataset_yaml = {
        "path": str(OUT_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    (OUT_DIR / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False))

    print(
        f"[YOLO Export] train={len(splits['train'])}, val={len(splits['val'])}, "
        f"test={len(splits['test'])}"
    )
    print(f"[YOLO Class Counts] {dict(counts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
