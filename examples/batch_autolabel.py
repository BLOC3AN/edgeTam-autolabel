#!/usr/bin/env python3
"""One-Shot Batch AutoLabel client: enroll 1 exemplar box, then label the whole dataset."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dotenv_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    except OSError as exc:
        logging.warning("Failed to read .env %s: %s", env_path, exc)


def natural_sort_key(path: Path) -> List[object]:
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", path.name.lower())]


class AutoLabelClient:
    """HTTP client for /autolabel/enroll and /autolabel/predict."""

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} on {path}: {exc.read().decode('utf-8', 'replace')}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Connection error to {self.base_url}{path}: {exc.reason}") from exc

    def enroll(self, img_bytes: bytes, box_px: Tuple[float, float, float, float]) -> dict:
        return self._post(
            "/autolabel/enroll",
            {
                "image_base64": base64.b64encode(img_bytes).decode("ascii"),
                "exemplar_box": {"x0": box_px[0], "y0": box_px[1], "x1": box_px[2], "y1": box_px[3]},
            },
        )

    def predict(self, img_bytes: bytes) -> dict:
        return self._post(
            "/autolabel/predict",
            {"image_base64": base64.b64encode(img_bytes).decode("ascii")},
        )


def select_exemplar_box(img_path: Path) -> Optional[Tuple[float, float, float, float]]:
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Cannot read exemplar image: {img_path}")
    h, w = img.shape[:2]
    win = "Select 1 Exemplar Box (Drag box, ENTER/SPACE to confirm, r to reset, ESC to cancel)"

    state = {"dragging": False, "start": None, "curr": None, "box": None}

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        cx = max(0, min(x, w - 1))
        cy = max(0, min(y, h - 1))
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["start"] = (cx, cy)
            state["curr"] = (cx, cy)
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["curr"] = (cx, cy)
        elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
            state["dragging"] = False
            sx, sy = state["start"]
            x0, x1 = min(sx, cx), max(sx, cx)
            y0, y1 = min(sy, cy), max(sy, cy)
            if x1 - x0 > 3 and y1 - y0 > 3:
                state["box"] = (float(x0), float(y0), float(x1), float(y1))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = img.copy()
        if state["dragging"] and state["start"] and state["curr"]:
            cv2.rectangle(vis, state["start"], state["curr"], (0, 200, 255), 2)
        elif state["box"] is not None:
            bx0, by0, bx1, by1 = [int(round(v)) for v in state["box"]]
            cv2.rectangle(vis, (bx0, by0), (bx1, by1), (0, 255, 100), 2)
            cv2.putText(
                vis,
                f"Box: ({bx0},{by0})-({bx1},{by1}) on {w}x{h} | ENTER to run",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 100),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                vis,
                f"Image {w}x{h}: Drag box around exemplar, then press ENTER/SPACE",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):
            cv2.destroyWindow(win)
            return None
        if key == ord("r"):
            state["box"] = None
        if key in (13, 10, ord(" ")) and state["box"] is not None:
            cv2.destroyWindow(win)
            logging.info("Selected exemplar box %s on image %dx%d", state["box"], w, h)
            return state["box"]


def draw_matches(
    mat: np.ndarray,
    matches: List[dict],
    img_name: str,
    idx: int,
    total: int,
    gallery_size: int,
    latency_ms: float,
) -> np.ndarray:
    vis = mat.copy()
    h, w = vis.shape[:2]
    for m in matches:
        det = m["detection"]
        mw, mh = int(det["mask_width"]), int(det["mask_height"])
        mask_png = base64.b64decode(det["mask_png_base64"])
        mask_small = cv2.imdecode(np.frombuffer(mask_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask_small is not None:
            mask_full = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
            overlay = vis.copy()
            overlay[mask_full > 0] = (0, 220, 80)
            vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

        b = det["bbox"]
        x0 = int(round(b["x0"] * w / float(mw)))
        y0 = int(round(b["y0"] * h / float(mh)))
        x1 = int(round(b["x1"] * w / float(mw)))
        y1 = int(round(b["y1"] * h / float(mh)))
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 100), 2)
        label = f"s={m['s_final']:.2f} (fpn={m['s_fpn']:.2f}, reid={m['s_reid']:.2f})"
        cv2.putText(vis, label, (x0, max(y0 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 2, cv2.LINE_AA)

    header = f"[{idx}/{total}] {img_name} | matches={len(matches)} | gallery={gallery_size} | {latency_ms:.0f}ms (q: stop)"
    cv2.rectangle(vis, (0, 0), (w, 30), (20, 20, 20), -1)
    cv2.putText(vis, header, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def write_yolo_boxes(
    out_path: Path,
    matches: List[dict],
    orig_w: int,
    orig_h: int,
    class_id: int,
) -> int:
    lines: List[str] = []
    for m in matches:
        det = m["detection"]
        mw, mh = float(det["mask_width"]), float(det["mask_height"])
        b = det["bbox"]
        x0, x1 = b["x0"] * orig_w / mw, b["x1"] * orig_w / mw
        y0, y1 = b["y0"] * orig_h / mh, b["y1"] * orig_h / mh
        bw, bh = max(0.0, x1 - x0), max(0.0, y1 - y0)
        if bw <= 1.0 or bh <= 1.0:
            continue
        cx = min(max(((x0 + x1) * 0.5) / orig_w, 0.0), 1.0)
        cy = min(max(((y0 + y1) * 0.5) / orig_h, 0.0), 1.0)
        nw = min(max(bw / orig_w, 0.0), 1.0)
        nh = min(max(bh / orig_h, 0.0), 1.0)
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    if lines:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif out_path.exists():
        out_path.unlink()
    return len(lines)


def main() -> int:
    load_dotenv_file(Path(".env"))
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    default_url = f"http://{os.environ.get('SERVER_HOST', '127.0.0.1')}:{os.environ.get('SERVER_PORT', '8091')}"

    parser = argparse.ArgumentParser(description="One-Shot Batch AutoLabel using EdgeTAM + OSNet INT8")
    parser.add_argument("--images-dir", type=Path, default=Path("./data"))
    parser.add_argument("--out-dir", type=Path, default=Path("./labels"))
    parser.add_argument("--ref-index", type=int, default=0, help="Index of image to select exemplar")
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--no-gui", action="store_true", help="Disable live OpenCV preview window")
    parser.add_argument("--server-url", default=default_url)
    args = parser.parse_args()

    images = sorted(
        (p for p in args.images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=natural_sort_key,
    )
    if not images:
        logging.error("No images found in %s", args.images_dir)
        return 1

    ref_img_path = images[min(max(args.ref_index, 0), len(images) - 1)]
    box_px = select_exemplar_box(ref_img_path)
    if box_px is None:
        logging.info("Cancelled by user.")
        return 0

    client = AutoLabelClient(args.server_url)
    enroll_res = client.enroll(ref_img_path.read_bytes(), box_px)
    logging.info(
        "Enrolled exemplar from %s (iou=%.3f, %.1f ms)",
        ref_img_path.name,
        enroll_res["exemplar_detection"]["iou_score"],
        enroll_res["latency_ms"],
    )

    total_boxes = 0
    labeled_images = 0
    preview_win = "EdgeTAM One-Shot AutoLabel Live Preview"
    if not args.no_gui:
        cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL)

    for idx, img_path in enumerate(images, start=1):
        raw = img_path.read_bytes()
        mat = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if mat is None:
            continue
        h, w = mat.shape[:2]
        res = client.predict(raw)
        matches = res.get("matches", [])
        n_written = write_yolo_boxes(args.out_dir / f"{img_path.stem}.txt", matches, w, h, args.class_id)
        if n_written > 0:
            labeled_images += 1
            total_boxes += n_written
        lat = res.get("latency_ms", 0.0)
        gal = res.get("gallery_size", 1)
        logging.info(
            "[%d/%d] %s -> %d matches (gallery=%d, %.1f ms)",
            idx,
            len(images),
            img_path.name,
            n_written,
            gal,
            lat,
        )
        if not args.no_gui:
            vis = draw_matches(mat, matches, img_path.name, idx, len(images), gal, lat)
            cv2.imshow(preview_win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                logging.info("Stopped early by user.")
                break

    if not args.no_gui:
        cv2.destroyAllWindows()

    logging.info("Done! Labeled %d/%d images (%d total boxes) -> %s", labeled_images, len(images), total_boxes, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
