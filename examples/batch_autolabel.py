#!/usr/bin/env python3
"""Multi-Object One-Shot Batch AutoLabel client (Multi-Session EdgeTAM + OSNet INT8)."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Distinct BGR colors per object_id / YOLO class_id
PALETTE: List[Tuple[int, int, int]] = [
    (0, 255, 100),   # 0: green
    (255, 180, 0),   # 1: cyan-blue
    (0, 140, 255),   # 2: orange
    (255, 80, 200),  # 3: magenta
    (0, 230, 255),   # 4: yellow
    (255, 100, 100), # 5: light blue
    (120, 255, 200), # 6: mint
    (180, 120, 255), # 7: salmon
    (255, 220, 120), # 8: sky
    (100, 100, 255), # 9: red
]


def color_for_id(object_id: int) -> Tuple[int, int, int]:
    return PALETTE[object_id % len(PALETTE)]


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
    """HTTP client for multi-session / multi-object EdgeTAM AutoLabel endpoints."""

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {exc.read().decode('utf-8', 'replace')}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Connection error to {self.base_url}{path}: {exc.reason}") from exc

    def enroll(
        self,
        session_id: str,
        img_bytes: bytes,
        exemplars: List[dict],
    ) -> dict:
        return self._request(
            "POST",
            "/autolabel/enroll",
            {
                "session_id": session_id,
                "image_base64": base64.b64encode(img_bytes).decode("ascii"),
                "exemplars": exemplars,
            },
        )

    def predict(
        self,
        session_id: str,
        img_bytes: bytes,
        object_ids: Optional[List[int]] = None,
    ) -> dict:
        payload: Dict[str, object] = {
            "session_id": session_id,
            "image_base64": base64.b64encode(img_bytes).decode("ascii"),
        }
        if object_ids is not None:
            payload["object_ids"] = object_ids
        return self._request("POST", "/autolabel/predict", payload)

    def delete_session(self, session_id: str) -> Optional[dict]:
        try:
            return self._request("DELETE", f"/autolabel/session/{session_id}")
        except RuntimeError as exc:
            logging.warning("Failed to delete session %s: %s", session_id, exc)
            return None


def select_exemplar_boxes(
    img_path: Path, initial_class_id: int = 0
) -> Optional[List[dict]]:
    """Interactive multi-object selector with positive (L-click) & negative (R-click) points."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Cannot read exemplar image: {img_path}")
    h, w = img.shape[:2]
    win = "Exemplar Selector (0-9: id | Drag: box | L-click: +pos | R-click: -neg | c: clear pts | ENTER: run)"

    state: Dict[str, object] = {
        "dragging": False,
        "start": None,
        "curr": None,
        "active_id": initial_class_id,
        "boxes": {},   # Dict[int, Tuple[float, float, float, float]]
        "pos_pts": {}, # Dict[int, List[Tuple[float, float]]]
        "neg_pts": {}, # Dict[int, List[Tuple[float, float]]]
        "order": [],   # List[int]
    }

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        cx = max(0, min(x, w - 1))
        cy = max(0, min(y, h - 1))
        active_id = int(state["active_id"])  # type: ignore[arg-type]
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["start"] = (cx, cy)
            state["curr"] = (cx, cy)
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["curr"] = (cx, cy)
        elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
            state["dragging"] = False
            sx, sy = state["start"]  # type: ignore[misc]
            x0, x1 = min(sx, cx), max(sx, cx)
            y0, y1 = min(sy, cy), max(sy, cy)
            if x1 - x0 > 4 and y1 - y0 > 4:
                boxes: dict = state["boxes"]  # type: ignore[assignment]
                order: list = state["order"]  # type: ignore[assignment]
                boxes[active_id] = (float(x0), float(y0), float(x1), float(y1))
                if active_id not in order:
                    order.append(active_id)
            else:
                # Single left click -> Positive point (+)
                pos_pts: dict = state["pos_pts"]  # type: ignore[assignment]
                pos_pts.setdefault(active_id, []).append((float(cx), float(cy)))
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Right click -> Negative point (-) to exclude distractors (e.g., hand)
            neg_pts: dict = state["neg_pts"]  # type: ignore[assignment]
            neg_pts.setdefault(active_id, []).append((float(cx), float(cy)))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = img.copy()
        boxes: Dict[int, Tuple[float, float, float, float]] = state["boxes"]  # type: ignore[assignment]
        pos_pts: Dict[int, List[Tuple[float, float]]] = state["pos_pts"]  # type: ignore[assignment]
        neg_pts: Dict[int, List[Tuple[float, float]]] = state["neg_pts"]  # type: ignore[assignment]
        order: List[int] = state["order"]  # type: ignore[assignment]
        active_id = int(state["active_id"])  # type: ignore[arg-type]

        for oid in order:
            if oid not in boxes:
                continue
            bx0, by0, bx1, by1 = boxes[oid]
            col = color_for_id(oid)
            p0, p1 = (int(round(bx0)), int(round(by0))), (int(round(bx1)), int(round(by1)))
            cv2.rectangle(vis, p0, p1, col, 2)
            cv2.putText(vis, f"id={oid}", (p0[0], max(p0[1] - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)

        for oid, pts in pos_pts.items():
            for px, py in pts:
                cv2.circle(vis, (int(round(px)), int(round(py))), 6, (0, 255, 0), -1)
                cv2.circle(vis, (int(round(px)), int(round(py))), 7, (255, 255, 255), 1)
        for oid, pts in neg_pts.items():
            for px, py in pts:
                cv2.circle(vis, (int(round(px)), int(round(py))), 6, (0, 0, 255), -1)
                cv2.circle(vis, (int(round(px)), int(round(py))), 7, (255, 255, 255), 1)

        if state["dragging"] and state["start"] and state["curr"]:
            cv2.rectangle(vis, state["start"], state["curr"], color_for_id(active_id), 2)

        n_pos = len(pos_pts.get(active_id, []))
        n_neg = len(neg_pts.get(active_id, []))
        header = (
            f"id={active_id} (0-9) | Boxes={len(boxes)} | +pos={n_pos} (L-click) -neg={n_neg} (R-click) | "
            f"c: clear pts | r: reset | ENTER: run"
        )
        cv2.rectangle(vis, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(vis, header, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_for_id(active_id), 2, cv2.LINE_AA)

        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):
            cv2.destroyWindow(win)
            return None
        if ord("0") <= key <= ord("9"):
            state["active_id"] = key - ord("0")
        elif key == ord("c"):
            pos_pts.pop(active_id, None)
            neg_pts.pop(active_id, None)
        elif key == ord("r"):
            boxes.clear()
            pos_pts.clear()
            neg_pts.clear()
            order.clear()
        elif key in (ord("u"), 8) and order:
            last_id = order.pop()
            boxes.pop(last_id, None)
            pos_pts.pop(last_id, None)
            neg_pts.pop(last_id, None)
        elif key in (13, 10, ord(" ")) and boxes:
            cv2.destroyWindow(win)
            result = []
            for oid in order:
                if oid not in boxes:
                    continue
                b = boxes[oid]
                result.append(
                    {
                        "object_id": oid,
                        "bbox": {"x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3]},
                        "pos_points": [{"x": x, "y": y} for x, y in pos_pts.get(oid, [])],
                        "neg_points": [{"x": x, "y": y} for x, y in neg_pts.get(oid, [])],
                    }
                )
            logging.info("Selected %d exemplar(s) on %dx%d: %s", len(result), w, h, result)
            return result


def draw_matches(
    mat: np.ndarray,
    matches: List[dict],
    img_name: str,
    idx: int,
    total: int,
    latency_ms: float,
) -> np.ndarray:
    vis = mat.copy()
    h, w = vis.shape[:2]
    for m in matches:
        oid = int(m.get("object_id", 0))
        col = color_for_id(oid)
        det = m["detection"]
        mw, mh = int(det["mask_width"]), int(det["mask_height"])
        mask_png = base64.b64decode(det["mask_png_base64"])
        mask_small = cv2.imdecode(np.frombuffer(mask_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask_small is not None:
            mask_full = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
            overlay = vis.copy()
            overlay[mask_full > 0] = col
            vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

        b = det["bbox"]
        x0 = int(round(b["x0"] * w / float(mw)))
        y0 = int(round(b["y0"] * h / float(mh)))
        x1 = int(round(b["x1"] * w / float(mw)))
        y1 = int(round(b["y1"] * h / float(mh)))
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
        label = f"id={oid} s={m['s_final']:.2f} (fpn={m['s_fpn']:.2f}, reid={m['s_reid']:.2f})"
        cv2.putText(vis, label, (x0, max(y0 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

    header = f"[{idx}/{total}] {img_name} | matches={len(matches)} | {latency_ms:.0f}ms (q: stop)"
    cv2.rectangle(vis, (0, 0), (w, 30), (20, 20, 20), -1)
    cv2.putText(vis, header, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def write_yolo_boxes(
    out_path: Path,
    matches: List[dict],
    orig_w: int,
    orig_h: int,
    default_class_id: int,
) -> int:
    lines: List[str] = []
    for m in matches:
        cid = int(m.get("object_id", default_class_id))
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
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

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

    parser = argparse.ArgumentParser(description="Multi-Object One-Shot Batch AutoLabel using EdgeTAM + OSNet INT8")
    parser.add_argument("--images-dir", type=Path, default=Path("./data"))
    parser.add_argument("--out-dir", type=Path, default=Path("./labels"))
    parser.add_argument("--ref-index", type=int, default=0, help="Index of image to select exemplars")
    parser.add_argument("--class-id", type=int, default=0, help="Initial class_id / object_id (press 0-9 in GUI)")
    parser.add_argument("--session-id", default=None, help="Session ID (default: auto-generated)")
    parser.add_argument("--keep-session", action="store_true", help="Do not delete session on server when finished")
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
    exemplars = select_exemplar_boxes(ref_img_path, initial_class_id=args.class_id)
    if not exemplars:
        logging.info("Cancelled by user.")
        return 0

    session_id = args.session_id or f"batch-{uuid.uuid4().hex[:8]}"
    client = AutoLabelClient(args.server_url)
    try:
        enroll_res = client.enroll(session_id, ref_img_path.read_bytes(), exemplars)
        enrolled_summary = ", ".join(
            f"id={item['object_id']}(iou={item['detection']['iou_score']:.3f})"
            for item in enroll_res.get("enrolled", [])
        )
        logging.info(
            "Session '%s' enrolled %d object(s) from %s [%s] (%.1f ms)",
            session_id,
            len(enroll_res.get("enrolled", [])),
            ref_img_path.name,
            enrolled_summary,
            enroll_res.get("latency_ms", 0.0),
        )

        total_boxes = 0
        labeled_images = 0
        preview_win = f"EdgeTAM Multi-Object AutoLabel ({session_id})"
        if not args.no_gui:
            cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL)

        for idx, img_path in enumerate(images, start=1):
            raw = img_path.read_bytes()
            mat = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if mat is None:
                continue
            h, w = mat.shape[:2]
            res = client.predict(session_id, raw)
            matches = res.get("matches", [])
            n_written = write_yolo_boxes(args.out_dir / f"{img_path.stem}.txt", matches, w, h, args.class_id)
            if n_written > 0:
                labeled_images += 1
                total_boxes += n_written
            lat = res.get("latency_ms", 0.0)
            logging.info("[%d/%d] %s -> %d matches (%.1f ms)", idx, len(images), img_path.name, n_written, lat)
            if not args.no_gui:
                vis = draw_matches(mat, matches, img_path.name, idx, len(images), lat)
                cv2.imshow(preview_win, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    logging.info("Stopped early by user.")
                    break

        if not args.no_gui:
            cv2.destroyAllWindows()

        logging.info(
            "Done! Session '%s' labeled %d/%d images (%d total boxes) -> %s",
            session_id,
            labeled_images,
            len(images),
            total_boxes,
            args.out_dir,
        )
        return 0
    finally:
        if not args.keep_session:
            client.delete_session(session_id)


if __name__ == "__main__":
    raise SystemExit(main())
