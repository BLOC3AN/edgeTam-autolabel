#!/usr/bin/env python3
"""Interactive EdgeTAM AutoLabel client connecting to edgetam-server over HTTP."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dotenv_file(env_path: Path) -> None:
    """Load key=value pairs from a .env file into os.environ if not already set."""
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())
    except OSError as exc:
        logging.warning("Failed to read .env file %s: %s", env_path, exc)


def natural_sort_key(path: Path) -> List[object]:
    """Natural sort key so image2 precedes image10."""
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


@dataclass
class FrameAnnotation:
    """Segmentation and bounding-box result in original image pixel coordinates."""

    bbox_xyxy: Tuple[float, float, float, float]
    iou_score: float
    score: float
    mask: np.ndarray


class EdgeTamApiClient:
    """Thin HTTP client for edgetam-server (/health, /track/init, /track/propagate, /track/reset)."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.logger = logging.getLogger(self.__class__.__name__)

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} on {path}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Connection failed to {url}: {exc.reason}") from exc

    def health(self) -> dict:
        return self._request("GET", "/health")

    def track_init(
        self,
        image_bytes: bytes,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        pos_points: Optional[List[Tuple[float, float]]] = None,
    ) -> dict:
        payload: dict = {
            "image_base64": base64.b64encode(image_bytes).decode("ascii"),
            "pos_points": [{"x": x, "y": y} for x, y in (pos_points or [])],
            "neg_points": [],
            "multimask": False,
        }
        if bbox is not None:
            payload["bbox"] = {"x0": bbox[0], "y0": bbox[1], "x1": bbox[2], "y1": bbox[3]}
        return self._request("POST", "/track/init", payload)

    def track_propagate(self, image_bytes: bytes) -> dict:
        payload = {"image_base64": base64.b64encode(image_bytes).decode("ascii")}
        return self._request("POST", "/track/propagate", payload)

    def track_reset(self) -> dict:
        return self._request("POST", "/track/reset", {})


class InteractiveAutoLabelApp:
    """OpenCV interactive UI for selecting track-init frames and propagating YOLO labels."""

    WINDOW_NAME = "EdgeTAM AutoLabel (Drag box: track_init | p: propagate | a: auto | s: save | q: quit)"

    def __init__(
        self,
        client: EdgeTamApiClient,
        images: List[Path],
        out_dir: Path,
        class_id: int,
        model_img_size: int,
    ) -> None:
        self.client = client
        self.images = images
        self.out_dir = out_dir
        self.class_id = class_id
        self.model_img_size = model_img_size
        self.logger = logging.getLogger(self.__class__.__name__)

        self.idx = 0
        self.tracker_active = False
        self.annotations: Dict[int, FrameAnnotation] = {}
        self.last_status = "Draw a box (or left-click) on any frame to run /track/init"

        self.dragging = False
        self.drag_start: Optional[Tuple[int, int]] = None
        self.drag_curr: Optional[Tuple[int, int]] = None
        self.current_img: Optional[np.ndarray] = None

    def _load_image_bytes_and_mat(self, idx: int) -> Tuple[bytes, np.ndarray]:
        path = self.images[idx]
        raw_bytes = path.read_bytes()
        mat = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if mat is None:
            raise RuntimeError(f"Failed to decode image: {path}")
        return raw_bytes, mat

    def _decode_detection(self, det: dict, orig_w: int, orig_h: int) -> FrameAnnotation:
        mw = int(det["mask_width"])
        mh = int(det["mask_height"])
        mask_png = base64.b64decode(det["mask_png_base64"])
        mask_small = cv2.imdecode(np.frombuffer(mask_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask_small is None:
            mask_small = np.zeros((mh, mw), dtype=np.uint8)
        mask_full = cv2.resize(mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        b = det["bbox"]
        sx = orig_w / float(mw)
        sy = orig_h / float(mh)
        bbox_orig = (b["x0"] * sx, b["y0"] * sy, b["x1"] * sx, b["y1"] * sy)

        return FrameAnnotation(
            bbox_xyxy=bbox_orig,
            iou_score=float(det["iou_score"]),
            score=float(det["score"]),
            mask=mask_full,
        )

    def _save_yolo_label(self, idx: int) -> None:
        ann = self.annotations.get(idx)
        if ann is None or self.current_img is None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        h, w = self.current_img.shape[:2]
        x0, y0, x1, y1 = ann.bbox_xyxy
        bw = max(0.0, x1 - x0)
        bh = max(0.0, y1 - y0)
        if bw <= 1.0 or bh <= 1.0:
            return
        cx = min(max(((x0 + x1) * 0.5) / w, 0.0), 1.0)
        cy = min(max(((y0 + y1) * 0.5) / h, 0.0), 1.0)
        nw = min(max(bw / w, 0.0), 1.0)
        nh = min(max(bh / h, 0.0), 1.0)

        out_path = self.out_dir / f"{self.images[idx].stem}.txt"
        out_path.write_text(
            f"{self.class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n",
            encoding="utf-8",
        )

    def _run_track_init(
        self,
        bbox_px: Optional[Tuple[float, float, float, float]] = None,
        pt_px: Optional[Tuple[float, float]] = None,
    ) -> None:
        if self.current_img is None:
            return
        h, w = self.current_img.shape[:2]
        sx = self.model_img_size / float(w)
        sy = self.model_img_size / float(h)

        bbox_model = None
        if bbox_px is not None:
            x0, y0, x1, y1 = bbox_px
            bbox_model = (min(x0, x1) * sx, min(y0, y1) * sy, max(x0, x1) * sx, max(y0, y1) * sy)
        pts_model = [(pt_px[0] * sx, pt_px[1] * sy)] if pt_px is not None else []

        try:
            raw_bytes = self.images[self.idx].read_bytes()
            resp = self.client.track_init(raw_bytes, bbox=bbox_model, pos_points=pts_model)
            dets = resp.get("detections", [])
            if dets:
                self.annotations[self.idx] = self._decode_detection(dets[0], w, h)
                self._save_yolo_label(self.idx)
                self.tracker_active = True
                lat = resp.get("latency_ms", 0.0)
                iou = self.annotations[self.idx].iou_score
                self.last_status = f"track_init OK | iou={iou:.3f} | {lat:.1f} ms"
                self.logger.info("[%s] %s", self.images[self.idx].name, self.last_status)
        except Exception as exc:
            self.last_status = f"Error: {exc}"
            self.logger.error("track_init failed: %s", exc)

    def _propagate_next(self) -> bool:
        if not self.tracker_active:
            self.last_status = "Draw a box first to run /track/init!"
            return False
        if self.idx + 1 >= len(self.images):
            self.last_status = "Reached last image."
            return False

        self.idx += 1
        try:
            raw_bytes, mat = self._load_image_bytes_and_mat(self.idx)
            self.current_img = mat
            h, w = mat.shape[:2]
            resp = self.client.track_propagate(raw_bytes)
            dets = resp.get("detections", [])
            if dets:
                self.annotations[self.idx] = self._decode_detection(dets[0], w, h)
                self._save_yolo_label(self.idx)
                lat = resp.get("latency_ms", 0.0)
                iou = self.annotations[self.idx].iou_score
                self.last_status = f"propagate OK | iou={iou:.3f} | {lat:.1f} ms"
                self.logger.info("[%s] %s", self.images[self.idx].name, self.last_status)
            return True
        except Exception as exc:
            self.last_status = f"Error: {exc}"
            self.logger.error("track_propagate failed: %s", exc)
            return False

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.drag_start = (x, y)
            self.drag_curr = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.drag_curr = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            start = self.drag_start
            self.drag_start = None
            self.drag_curr = None
            if start is None:
                return
            dx = abs(x - start[0])
            dy = abs(y - start[1])
            if dx > 5 and dy > 5:
                self._run_track_init(bbox_px=(float(start[0]), float(start[1]), float(x), float(y)))
            else:
                self._run_track_init(pt_px=(float(x), float(y)))

    def _render(self) -> np.ndarray:
        assert self.current_img is not None
        vis = self.current_img.copy()
        ann = self.annotations.get(self.idx)
        if ann is not None:
            fg = ann.mask > 0
            overlay = vis.copy()
            overlay[fg] = (0, 220, 80)
            vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
            x0, y0, x1, y1 = [int(round(v)) for v in ann.bbox_xyxy]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 100), 2)

        if self.dragging and self.drag_start and self.drag_curr:
            cv2.rectangle(vis, self.drag_start, self.drag_curr, (0, 200, 255), 2)

        header = f"[{self.idx + 1}/{len(self.images)}] {self.images[self.idx].name} | {self.last_status}"
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (20, 20, 20), -1)
        cv2.putText(vis, header, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    def run(self) -> None:
        _, self.current_img = self._load_image_bytes_and_mat(self.idx)
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)

        auto_mode = False
        while True:
            cv2.imshow(self.WINDOW_NAME, self._render())
            key = cv2.waitKey(15 if auto_mode else 30) & 0xFF

            if auto_mode:
                if key in (ord("q"), 27, ord("a")):
                    auto_mode = False
                    self.last_status = "Auto-propagate paused"
                elif not self._propagate_next():
                    auto_mode = False
                continue

            if key in (ord("q"), 27):
                break
            if key in (ord("p"), ord(" ")):
                self._propagate_next()
            elif key == ord("a"):
                if self.tracker_active:
                    auto_mode = True
                else:
                    self.last_status = "Draw a box first to run /track/init!"
            elif key in (ord("n"), 83):  # n or Right arrow
                if self.idx + 1 < len(self.images):
                    self.idx += 1
                    _, self.current_img = self._load_image_bytes_and_mat(self.idx)
            elif key in (ord("b"), 81):  # b or Left arrow
                if self.idx > 0:
                    self.idx -= 1
                    _, self.current_img = self._load_image_bytes_and_mat(self.idx)
            elif key == ord("r"):
                try:
                    self.client.track_reset()
                except Exception as exc:
                    self.logger.warning("reset failed: %s", exc)
                self.tracker_active = False
                self.annotations.pop(self.idx, None)
                self.last_status = "Tracker reset"
            elif key == ord("s"):
                for k in list(self.annotations.keys()):
                    self._save_yolo_label(k)
                self.last_status = f"Saved {len(self.annotations)} labels to {self.out_dir}"

        cv2.destroyAllWindows()


def main() -> int:
    load_dotenv_file(Path(".env"))
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    default_host = os.environ.get("SERVER_HOST", "127.0.0.1")
    default_port = os.environ.get("SERVER_PORT", "8091")
    default_url = f"http://{default_host}:{default_port}"

    parser = argparse.ArgumentParser(description="Interactive EdgeTAM AutoLabel client")
    parser.add_argument("--images-dir", type=Path, default=Path("./data"), help="Folder containing images (recursive)")
    parser.add_argument("--out-dir", type=Path, default=Path("./labels"), help="Output folder for YOLO .txt labels")
    parser.add_argument("--class-id", type=int, default=0, help="YOLO class ID")
    parser.add_argument("--server-url", default=default_url, help="edgetam-server base URL")
    args = parser.parse_args()

    images = sorted(
        (p for p in args.images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=natural_sort_key,
    )
    if not images:
        logging.error("No images found in %s", args.images_dir)
        return 1

    client = EdgeTamApiClient(args.server_url)
    try:
        health = client.health()
        logging.info("Connected to edgetam-server: %s", health)
    except Exception as exc:
        logging.error("Cannot reach edgetam-server at %s: %s", args.server_url, exc)
        return 1

    img_size = int(health.get("img_size", 1024))
    app = InteractiveAutoLabelApp(client, images, args.out_dir, args.class_id, img_size)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
