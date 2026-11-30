#!/usr/bin/env python3
"""Simple OpenCV viewer for inspecting images that already have YOLO .txt labels."""

from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path
from typing import List, Tuple

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_sort_key(path: Path) -> List[object]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


class YoloLabelViewer:
    """Interactive viewer for reviewing labeled images and YOLO bounding boxes."""

    WINDOW_NAME = "YOLO Label Viewer (n/Right: next | b/Left: prev | d: delete label | q: quit)"

    def __init__(self, pairs: List[Tuple[Path, Path]]) -> None:
        self.pairs = pairs
        self.idx = 0
        self.logger = logging.getLogger(self.__class__.__name__)

    def _draw_labeled_image(self, img_path: Path, lbl_path: Path):
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Cannot read image: {img_path}")
        h, w = img.shape[:2]

        lines = lbl_path.read_text(encoding="utf-8").splitlines()
        count = 0
        for raw in lines:
            parts = raw.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            x0 = int(round((cx - bw * 0.5) * w))
            y0 = int(round((cy - bh * 0.5) * h))
            x1 = int(round((cx + bw * 0.5) * w))
            y1 = int(round((cy + bh * 0.5) * h))
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 100), 2)
            cv2.putText(
                img,
                f"cls:{cls_id}",
                (x0, max(y0 - 6, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 100),
                2,
                cv2.LINE_AA,
            )
            count += 1

        header = f"[{self.idx + 1}/{len(self.pairs)}] {img_path.name} | boxes={count}"
        cv2.rectangle(img, (0, 0), (w, 30), (20, 20, 20), -1)
        cv2.putText(img, header, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def run(self) -> None:
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        while self.pairs:
            img_path, lbl_path = self.pairs[self.idx]
            try:
                vis = self._draw_labeled_image(img_path, lbl_path)
            except Exception as exc:
                self.logger.error("Failed to render %s: %s", img_path, exc)
                break

            cv2.imshow(self.WINDOW_NAME, vis)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("n"), ord(" "), 83):  # n, Space, Right
                self.idx = (self.idx + 1) % len(self.pairs)
            elif key in (ord("b"), 81):  # b, Left
                self.idx = (self.idx - 1) % len(self.pairs)
            elif key == ord("d"):
                try:
                    lbl_path.unlink()
                    self.logger.info("Deleted label: %s", lbl_path)
                    self.pairs.pop(self.idx)
                    if self.pairs:
                        self.idx %= len(self.pairs)
                except OSError as exc:
                    self.logger.error("Failed to delete %s: %s", lbl_path, exc)

        cv2.destroyAllWindows()


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="View images that have YOLO .txt labels")
    parser.add_argument("--images-dir", type=Path, default=Path("./data"))
    parser.add_argument("--labels-dir", type=Path, default=Path("./labels"))
    args = parser.parse_args()

    label_map = {p.stem: p for p in args.labels_dir.glob("*.txt") if p.is_file()}
    images = sorted(
        (p for p in args.images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=natural_sort_key,
    )
    pairs = [(img, label_map[img.stem]) for img in images if img.stem in label_map]

    if not pairs:
        logging.error("No labeled images found matching %s and %s", args.images_dir, args.labels_dir)
        return 1

    logging.info("Found %d labeled images", len(pairs))
    YoloLabelViewer(pairs).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
