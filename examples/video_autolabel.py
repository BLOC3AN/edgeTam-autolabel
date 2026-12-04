#!/usr/bin/env python3
"""Video AutoLabel & Tracking client for EdgeTAM + DINOv3 + OSNet INT8.

Supports:
  - `--mode autolabel` (default): Multi-object DINOv3 + Background Bank + Adaptive SAHI + SLIC
  - `--mode track`: Single-object EdgeTAM MemoryAttention video tracker (/track/init + /track/propagate)

Controls on reference frame selector:
  - n / p : jump +1s / -1s through video to find a clear reference frame
  - f / b : step +1 / -1 frame
  - 0 - 9 : select active class_id / object_id
  - Drag L-mouse : draw bounding box
  - Click L-mouse: add Positive point (+, green)
  - Click R-mouse: add Negative point (-, red)
  - c : clear points for active id | r : reset all | u : undo last box
  - ENTER / SPACE : confirm and start processing video
  - ESC / q : cancel
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Reuse clean helpers from batch_autolabel without duplicating logic
sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch_autolabel import (  # noqa: E402
    AutoLabelClient,
    color_for_id,
    draw_matches,
    load_dotenv_file,
    write_yolo_boxes,
)


def encode_jpg(frame: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode video frame")
    return buf.tobytes()


def select_video_exemplars(
    cap: cv2.VideoCapture,
    fps: float,
    total_frames: int,
    initial_class_id: int = 0,
) -> Optional[Tuple[int, np.ndarray, List[dict]]]:
    """Interactive video frame scrubber + multi-object box & pos/neg point selector."""
    step_1s = max(1, int(round(fps))) if fps > 0 else 25
    frame_idx = 0

    def read_frame(idx: int) -> Optional[np.ndarray]:
        clamped = max(0, min(idx, max(total_frames - 1, 0)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
        ok, mat = cap.read()
        return mat if ok else None

    frame = read_frame(frame_idx)
    if frame is None:
        raise RuntimeError("Cannot read first frame from video")
    h, w = frame.shape[:2]

    win = "Video Exemplar Selector (n/p: +-1s | f/b: +-1f | 0-9: id | Drag: box | L:+pos R:-neg | ENTER: run)"
    state: Dict[str, object] = {
        "dragging": False,
        "start": None,
        "curr": None,
        "active_id": initial_class_id,
        "boxes": {},
        "pos_pts": {},
        "neg_pts": {},
        "order": [],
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
                pos_pts: dict = state["pos_pts"]  # type: ignore[assignment]
                pos_pts.setdefault(active_id, []).append((float(cx), float(cy)))
        elif event == cv2.EVENT_RBUTTONDOWN:
            neg_pts: dict = state["neg_pts"]  # type: ignore[assignment]
            neg_pts.setdefault(active_id, []).append((float(cx), float(cy)))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = frame.copy()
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

        for pts in pos_pts.values():
            for px, py in pts:
                cv2.circle(vis, (int(round(px)), int(round(py))), 6, (0, 255, 0), -1)
                cv2.circle(vis, (int(round(px)), int(round(py))), 7, (255, 255, 255), 1)
        for pts in neg_pts.values():
            for px, py in pts:
                cv2.circle(vis, (int(round(px)), int(round(py))), 6, (0, 0, 255), -1)
                cv2.circle(vis, (int(round(px)), int(round(py))), 7, (255, 255, 255), 1)

        if state["dragging"] and state["start"] and state["curr"]:
            cv2.rectangle(vis, state["start"], state["curr"], color_for_id(active_id), 2)

        header = (
            f"Frame {frame_idx}/{total_frames} (n/p:+-1s f/b:+-1f) | id={active_id} | "
            f"Boxes={len(boxes)} +pos={len(pos_pts.get(active_id, []))} -neg={len(neg_pts.get(active_id, []))} | ENTER: run"
        )
        cv2.rectangle(vis, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(vis, header, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_for_id(active_id), 2, cv2.LINE_AA)

        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):
            cv2.destroyWindow(win)
            return None
        if key in (ord("n"), ord("p"), ord("f"), ord("b")):
            delta = step_1s if key == ord("n") else (-step_1s if key == ord("p") else (1 if key == ord("f") else -1))
            new_idx = max(0, min(frame_idx + delta, max(total_frames - 1, 0)))
            nxt = read_frame(new_idx)
            if nxt is not None:
                frame_idx = new_idx
                frame = nxt
                boxes.clear()
                pos_pts.clear()
                neg_pts.clear()
                order.clear()
        elif ord("0") <= key <= ord("9"):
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
            return frame_idx, frame, result


class VideoAutoLabelRunner:
    """Orchestrates video reading, server inference (autolabel or track), MP4 output & YOLO export."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.client = AutoLabelClient(args.server_url, timeout=120.0)

    def _get_img_size(self) -> float:
        health = self.client._request("GET", "/health")
        return float(health.get("img_size", 1024))

    def _track_init(self, img_bytes: bytes, exemplars: List[dict], frame_w: int, frame_h: int) -> dict:
        img_sz = self._get_img_size()
        sx = img_sz / float(frame_w)
        sy = img_sz / float(frame_h)
        scaled = []
        for ex in exemplars:
            b = ex["bbox"]
            scaled.append(
                {
                    "object_id": ex["object_id"],
                    "bbox": {
                        "x0": b["x0"] * sx,
                        "y0": b["y0"] * sy,
                        "x1": b["x1"] * sx,
                        "y1": b["y1"] * sy,
                    },
                    "pos_points": [
                        {"x": p["x"] * sx, "y": p["y"] * sy} for p in ex.get("pos_points", [])
                    ],
                    "neg_points": [
                        {"x": p["x"] * sx, "y": p["y"] * sy} for p in ex.get("neg_points", [])
                    ],
                }
            )
        return self.client._request(
            "POST",
            "/track/init",
            {
                "image_base64": base64.b64encode(img_bytes).decode("ascii"),
                "exemplars": scaled,
            },
        )

    def _track_propagate(self, img_bytes: bytes) -> dict:
        return self.client._request(
            "POST",
            "/track/propagate",
            {"image_base64": base64.b64encode(img_bytes).decode("ascii")},
        )

    def _track_reset(self) -> None:
        try:
            self.client._request("POST", "/track/reset", {})
        except RuntimeError:
            pass

    def run(self) -> int:
        video_path: Path = self.args.video
        if not video_path.exists():
            logging.error("Video not found: %s", video_path)
            return 1

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logging.error("Failed to open video: %s", video_path)
            return 1

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logging.info("Opened video %s (%dx%d @ %.2f fps, %d frames)", video_path.name, w, h, fps, total_frames)

        if self.args.exemplars_json is not None:
            payload = json.loads(self.args.exemplars_json.read_text(encoding="utf-8"))
            ref_idx = int(payload.get("ref_frame_idx", 0))
            exemplars = payload["exemplars"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
            ok, ref_frame = cap.read()
            if not ok or ref_frame is None:
                cap.release()
                logging.error("Cannot read ref frame %d from %s", ref_idx, video_path)
                return 1
            logging.info("Loaded %d exemplar(s) at frame %d from %s", len(exemplars), ref_idx, self.args.exemplars_json)
        else:
            selection = select_video_exemplars(cap, fps, total_frames, initial_class_id=self.args.class_id)
            if selection is None:
                cap.release()
                logging.info("Cancelled by user.")
                return 0
            ref_idx, ref_frame, exemplars = selection
            if self.args.save_exemplars is not None:
                self.args.save_exemplars.parent.mkdir(parents=True, exist_ok=True)
                self.args.save_exemplars.write_text(
                    json.dumps({"ref_frame_idx": ref_idx, "exemplars": exemplars}, indent=2),
                    encoding="utf-8",
                )
                cap.release()
                logging.info("Saved %d exemplar(s) at frame %d -> %s", len(exemplars), ref_idx, self.args.save_exemplars)
                return 0

        out_video_path: Optional[Path] = self.args.out_video
        if out_video_path is None:
            out_video_path = video_path.with_name(f"{video_path.stem}_labeled.mp4")

        stride = max(1, int(self.args.stride))
        out_fps = max(1.0, fps / stride)
        out_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            out_fps,
            (w, h),
        )
        if not writer.isOpened():
            cap.release()
            logging.error("Cannot open VideoWriter for %s", out_video_path)
            return 1

        img_out_dir: Optional[Path] = None
        lbl_out_dir: Optional[Path] = None
        if self.args.save_dataset_dir is not None:
            img_out_dir = self.args.save_dataset_dir / "images"
            lbl_out_dir = self.args.save_dataset_dir / "labels"
            img_out_dir.mkdir(parents=True, exist_ok=True)
            lbl_out_dir.mkdir(parents=True, exist_ok=True)

        session_id = self.args.session_id or f"vid-{uuid.uuid4().hex[:8]}"
        mode = self.args.mode

        try:
            ref_jpg = encode_jpg(ref_frame, self.args.jpeg_quality)
            if mode == "track":
                init_res = self._track_init(ref_jpg, exemplars, w, h)
                logging.info(
                    "Tracker initialized %d object(s) at frame %d (%.1f ms)",
                    len(init_res.get("detections", [])),
                    ref_idx,
                    init_res.get("latency_ms", 0.0),
                )
                start_frame = ref_idx + stride
            else:
                enroll_res = self.client.enroll(session_id, ref_jpg, exemplars)
                logging.info(
                    "Session '%s' enrolled %d object(s) from frame %d (%.1f ms)",
                    session_id,
                    len(enroll_res.get("enrolled", [])),
                    ref_idx,
                    enroll_res.get("latency_ms", 0.0),
                )
                start_frame = 0 if self.args.from_start else ref_idx

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            preview_win = f"EdgeTAM Video ({mode}: {video_path.name})"
            if not self.args.no_gui:
                cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(preview_win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

            cur_idx = start_frame
            processed = 0
            labeled_frames = 0
            total_boxes = 0

            while cur_idx < total_frames:
                if self.args.max_frames and processed >= self.args.max_frames:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, cur_idx)
                ok, frame = cap.read()
                if not ok:
                    break

                jpg = encode_jpg(frame, self.args.jpeg_quality)
                if mode == "track":
                    res = self._track_propagate(jpg)
                    matches = [
                        {
                            "object_id": int(d.get("instance_id", 0)),
                            "detection": d,
                            "s_fpn": d.get("iou_score", 0.0),
                            "s_reid": d.get("score", 0.0),
                            "s_final": d.get("score", 0.0),
                        }
                        for d in res.get("detections", [])
                    ]
                else:
                    res = self.client.predict(session_id, jpg)
                    matches = res.get("matches", [])

                lat = res.get("latency_ms", 0.0)
                processed += 1

                if img_out_dir is not None and lbl_out_dir is not None:
                    stem = f"{video_path.stem}_f{cur_idx:06d}"
                    cv2.imwrite(str(img_out_dir / f"{stem}.jpg"), frame)
                    n_written = write_yolo_boxes(lbl_out_dir / f"{stem}.txt", matches, w, h, self.args.class_id)
                else:
                    n_written = len(matches)

                if n_written > 0:
                    labeled_frames += 1
                    total_boxes += n_written

                vis = draw_matches(frame, matches, f"f{cur_idx:06d}", cur_idx + 1, total_frames, lat)
                writer.write(vis)
                logging.info(
                    "[frame %d/%d] matches=%d (%.1f ms)",
                    cur_idx,
                    total_frames,
                    n_written,
                    lat,
                )

                if not self.args.no_gui:
                    cv2.imshow(preview_win, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        logging.info("Stopped early by user.")
                        break

                cur_idx += stride

            if not self.args.no_gui:
                cv2.destroyAllWindows()
            logging.info(
                "Done! Processed %d frames (%d labeled, %d boxes) -> %s",
                processed,
                labeled_frames,
                total_boxes,
                out_video_path,
            )
            return 0
        finally:
            writer.release()
            cap.release()
            if mode == "track":
                self._track_reset()
            elif not self.args.keep_session:
                self.client.delete_session(session_id)


def main() -> int:
    load_dotenv_file(Path(".env"))
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    default_url = f"http://{os.environ.get('SERVER_HOST', '127.0.0.1')}:{os.environ.get('SERVER_PORT', '8091')}"

    parser = argparse.ArgumentParser(description="Video AutoLabel & Tracking using EdgeTAM + DINOv3")
    parser.add_argument("--video", type=Path, required=True, help="Path to input video (.mp4, .avi, .mkv)")
    parser.add_argument("--out-video", type=Path, default=None, help="Output annotated MP4 path")
    parser.add_argument(
        "--save-dataset-dir",
        type=Path,
        default=None,
        help="Optional directory to also export images/ and YOLO labels/",
    )
    parser.add_argument(
        "--mode",
        choices=("autolabel", "track"),
        default="autolabel",
        help="autolabel (DINOv3+SAHI multi-object) or track (EdgeTAM MemoryAttention tracker)",
    )
    parser.add_argument("--stride", type=int, default=1, help="Process every N-th frame (default: 1)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N processed frames (0 = all)")
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="In autolabel mode, process from frame 0 even if exemplar was picked later",
    )
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--keep-session", action="store_true")
    parser.add_argument("--save-exemplars", type=Path, default=None, help="Select exemplars on GUI, save JSON, and exit")
    parser.add_argument("--exemplars-json", type=Path, default=None, help="Load exemplars JSON for headless server run")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--server-url", default=default_url)
    args = parser.parse_args()

    return VideoAutoLabelRunner(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
