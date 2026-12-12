#!/usr/bin/env python3
"""Fetch DeepPCB (GitHub) and MVTec AD transistor/grid subset (Hugging Face Voxel51)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DEEPPCB_DIR = ROOT_DIR / "data" / "raw" / "DeepPCB"
MVTEC_DIR = ROOT_DIR / "data" / "raw" / "mvtec_ad"

DEEPPCB_REPO_URL = "https://github.com/tangsanli5201/DeepPCB.git"
HF_BASE_URL = "https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve/main"
TARGET_CATEGORIES = ("transistor", "grid")


def fetch_deeppcb() -> None:
    if (DEEPPCB_DIR / "PCBData").exists():
        print(f"[DeepPCB] Already present at {DEEPPCB_DIR}")
        return
    DEEPPCB_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DeepPCB] Cloning {DEEPPCB_REPO_URL} -> {DEEPPCB_DIR} ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", DEEPPCB_REPO_URL, str(DEEPPCB_DIR)],
        check=True,
    )


def _download_with_retry(url: str, dest: Path, retries: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(resp.content)
            tmp.replace(dest)
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.5 * (2 ** (attempt - 1)))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def fetch_mvtec_subset(max_workers: int = 10) -> None:
    MVTEC_DIR.mkdir(parents=True, exist_ok=True)
    manifest_cache = MVTEC_DIR / "voxel51_samples.json"
    if not manifest_cache.exists():
        print("[MVTec AD] Downloading Voxel51 samples.json index...")
        _download_with_retry(f"{HF_BASE_URL}/samples.json", manifest_cache)

    data = json.loads(manifest_cache.read_text(encoding="utf-8"))
    samples = data.get("samples", data)

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for sample in samples:
        cat = sample.get("category", {}).get("label")
        if cat not in TARGET_CATEGORIES:
            continue
        split = sample.get("split", "train")
        defect = sample.get("defect", {}).get("label", "good")
        grouped[(cat, split, defect)].append(sample)

    tasks: list[tuple[str, Path]] = []
    for (cat, split, defect), items in sorted(grouped.items()):
        items_sorted = sorted(items, key=lambda x: x["filepath"])
        for idx, item in enumerate(items_sorted):
            img_dest = MVTEC_DIR / cat / split / defect / f"{idx:03d}.png"
            tasks.append((f"{HF_BASE_URL}/{item['filepath']}", img_dest))
            mask_info = item.get("defect_mask") or {}
            mask_path = mask_info.get("mask_path")
            if defect != "good" and mask_path:
                mask_dest = MVTEC_DIR / cat / "ground_truth" / defect / f"{idx:03d}_mask.png"
                tasks.append((f"{HF_BASE_URL}/{mask_path}", mask_dest))

    pending = [(u, p) for u, p in tasks if not (p.exists() and p.stat().st_size > 0)]
    print(f"[MVTec AD] Total target files: {len(tasks)} (to download: {len(pending)})")
    if not pending:
        return

    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_with_retry, url, dest) for url, dest in pending]
        for fut in as_completed(futures):
            fut.result()
            completed += 1
            if completed % 100 == 0 or completed == len(pending):
                print(f"[MVTec AD] Downloaded {completed}/{len(pending)} files...")


def verify_datasets() -> int:
    ok = True
    pcb_root = DEEPPCB_DIR / "PCBData"
    if not pcb_root.exists():
        print("[FAIL] DeepPCB PCBData directory missing.")
        return 1

    trainval_lines = [
        l.strip() for l in (pcb_root / "trainval.txt").read_text().splitlines() if l.strip()
    ]
    test_lines = [
        l.strip() for l in (pcb_root / "test.txt").read_text().splitlines() if l.strip()
    ]
    all_lines = trainval_lines + test_lines
    valid_pairs = 0
    for line in all_lines:
        img_rel, ann_rel = line.split()
        stem = Path(img_rel).stem
        parent = pcb_root / Path(img_rel).parent
        temp_p = parent / f"{stem}_temp.jpg"
        test_p = parent / f"{stem}_test.jpg"
        ann_p = pcb_root / ann_rel
        if temp_p.exists() and test_p.exists() and ann_p.exists():
            valid_pairs += 1

    print(
        f"[DeepPCB] trainval={len(trainval_lines)}, test={len(test_lines)}, "
        f"verified_pairs={valid_pairs}/{len(all_lines)}"
    )
    if valid_pairs != len(all_lines) or valid_pairs < 1500:
        print("[FAIL] Incomplete DeepPCB image/annotation pairs.")
        ok = False

    total_mvtec_imgs = 0
    for cat in TARGET_CATEGORIES:
        cat_dir = MVTEC_DIR / cat
        train_good = list((cat_dir / "train" / "good").glob("*.png"))
        test_good = list((cat_dir / "test" / "good").glob("*.png"))
        test_bad = [
            p
            for p in (cat_dir / "test").glob("*/*.png")
            if p.parent.name != "good"
        ]
        missing_masks = []
        for img_p in test_bad:
            mask_p = cat_dir / "ground_truth" / img_p.parent.name / f"{img_p.stem}_mask.png"
            if not mask_p.exists():
                missing_masks.append(str(mask_p))
        cat_total = len(train_good) + len(test_good) + len(test_bad)
        total_mvtec_imgs += cat_total
        print(
            f"[MVTec:{cat}] train_good={len(train_good)}, test_good={len(test_good)}, "
            f"test_defective={len(test_bad)}, missing_masks={len(missing_masks)}"
        )
        if not train_good or not test_bad or missing_masks:
            ok = False

    print(f"[Summary] DeepPCB pairs={valid_pairs}, MVTec target images={total_mvtec_imgs}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify DeepPCB and MVTec AD datasets.")
    parser.add_argument("--verify", action="store_true", help="Verify downloaded datasets only.")
    args = parser.parse_args()

    if not args.verify:
        fetch_deeppcb()
        fetch_mvtec_subset()

    return verify_datasets()


if __name__ == "__main__":
    sys.exit(main())
