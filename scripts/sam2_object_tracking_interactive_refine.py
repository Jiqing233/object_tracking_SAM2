import os
import sys
import cv2
import shutil
import numpy as np
import torch

# ============================================================
# USER SETTINGS
# ============================================================
VIDEO_PATH = "/home/jwen/Documents/Github/object_tracking_SAM2/testing_data/LeadBall/LeadBall_Sora.mp4"
OUTPUT_DIR = "sam2_object_tracking_output/LeadBall_Interactive/Sora"

SAM2_REPO = "/home/jwen/Documents/Github/sam2"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
CHECKPOINT = "/home/jwen/Documents/Github/sam2/checkpoints/sam2.1_hiera_large.pt"

OBJ_ID = 1
MASK_THRESHOLD = 0.0
EXPORT_MASK_PNG = True
OVERLAY_ALPHA = 0.45
JPEG_QUALITY = 95
USE_VOS_OPTIMIZED = False

# Auto-suggest review of frames whose mask area drops below this fraction of the
# previous valid frame's area, or grows by more than the inverse. Used only to
# print a hint, never to skip frames.
AREA_DROP_RATIO = 0.25
AREA_GROW_RATIO = 4.0


# ============================================================
# Single-frame prompt editor
# ============================================================
class PromptUI:
    """Draw a box and/or click points on a single frame.

    - Drag LEFT mouse to draw a box
    - SHIFT + LEFT click  = positive point
    - SHIFT + RIGHT click = negative point
    - r = reset prompts on this frame
    - Backspace = remove last point
    - Enter / Space = confirm, q / Esc = cancel this annotation
    """

    def __init__(self, image_bgr, title_lines=None, background_overlay=None):
        # background_overlay: optional pre-rendered BGR image (e.g. with current mask) to use as canvas
        base = background_overlay if background_overlay is not None else image_bgr
        self.original = base.copy()
        self.image = base.copy()
        self.box = None
        self.points = []
        self.labels = []
        self.drawing = False
        self.start_xy = None
        self.temp_box = None
        self.window_name = "SAM2 prompt editor"
        self.title_lines = title_lines or [
            "Drag LEFT mouse = box",
            "SHIFT + LEFT click = positive point, SHIFT + RIGHT click = negative point",
            "r = reset, Backspace = undo last point, Enter/Space = confirm, q/Esc = cancel",
        ]

    def redraw(self):
        canvas = self.original.copy()
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        if self.temp_box is not None:
            x1, y1, x2, y2 = self.temp_box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 0), 1)
        for (x, y), lab in zip(self.points, self.labels):
            color = (0, 255, 0) if lab == 1 else (0, 0, 255)
            cv2.circle(canvas, (x, y), 5, color, -1)
            cv2.circle(canvas, (x, y), 9, color, 2)

        y = 25
        for t in self.title_lines:
            cv2.putText(canvas, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24
        self.image = canvas

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # SHIFT + LEFT = positive point. Plain LEFT = start drawing a box.
            if flags & cv2.EVENT_FLAG_SHIFTKEY:
                self.points.append((x, y))
                self.labels.append(1)
                self.redraw()
                return
            self.drawing = True
            self.start_xy = (x, y)
            self.temp_box = (x, y, x, y)
            self.redraw()
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing and self.start_xy is not None:
                x0, y0 = self.start_xy
                self.temp_box = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
                self.redraw()
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing and self.start_xy is not None:
                self.drawing = False
                x0, y0 = self.start_xy
                x1, y1, x2, y2 = min(x0, x), min(y0, y), max(x0, x), max(y0, y)
                if abs(x2 - x1) >= 3 and abs(y2 - y1) >= 3:
                    self.box = (x1, y1, x2, y2)
                self.temp_box = None
                self.start_xy = None
                self.redraw()
        elif event == cv2.EVENT_RBUTTONDOWN:
            # SHIFT + RIGHT = negative point. Plain right-click is ignored.
            if flags & cv2.EVENT_FLAG_SHIFTKEY:
                self.points.append((x, y))
                self.labels.append(0)
                self.redraw()

    def run(self, require_box=False):
        self.redraw()
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.on_mouse)
        while True:
            cv2.imshow(self.window_name, self.image)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32):  # Enter / Space
                if require_box and self.box is None:
                    print("[WARN] Please draw a box first.")
                    continue
                if self.box is None and len(self.points) == 0:
                    print("[WARN] Provide a box or at least one point.")
                    continue
                if self.box is None and not any(l == 1 for l in self.labels):
                    print("[WARN] Need at least one positive point if no box is drawn.")
                    continue
                break
            elif key in (ord('r'), ord('R')):
                self.box = None
                self.points = []
                self.labels = []
                self.temp_box = None
                self.start_xy = None
                self.redraw()
            elif key in (8, 127):  # Backspace / Delete
                if self.points:
                    self.points.pop()
                    self.labels.pop()
                    self.redraw()
            elif key in (27, ord('q'), ord('Q')):
                cv2.destroyWindow(self.window_name)
                return None
        cv2.destroyWindow(self.window_name)
        box_arr = np.array(self.box, dtype=np.float32) if self.box is not None else None
        pts_arr = np.array(self.points, dtype=np.float32) if self.points else np.zeros((0, 2), dtype=np.float32)
        lab_arr = np.array(self.labels, dtype=np.int32) if self.labels else np.zeros((0,), dtype=np.int32)
        return box_arr, pts_arr, lab_arr


# ============================================================
# Helpers
# ============================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def overlay_mask(frame_bgr, mask_bool, alpha=0.45, color=(0, 255, 0)):
    out = frame_bgr.copy()
    color_arr = np.array(color, dtype=np.uint8)
    if mask_bool is not None and mask_bool.any():
        out[mask_bool] = (alpha * color_arr + (1 - alpha) * out[mask_bool]).astype(np.uint8)
    return out


def draw_prompt_marks(frame, box, points, labels):
    out = frame.copy()
    if box is not None:
        x1, y1, x2, y2 = np.asarray(box).astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
    if points is not None and len(points) > 0:
        for (x, y), lab in zip(np.asarray(points).astype(int), labels):
            color = (0, 255, 0) if lab == 1 else (0, 0, 255)
            cv2.circle(out, (x, y), 5, color, -1)
            cv2.circle(out, (x, y), 9, color, 2)
    return out


def extract_frames(video_path, out_dir, jpeg_quality=95):
    ensure_dir(out_dir)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(os.path.join(out_dir, f"{idx:05d}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        idx += 1
    cap.release()
    return {"fps": fps, "width": width, "height": height,
            "frame_count": idx if frame_count_meta <= 0 else max(frame_count_meta, idx)}


def autocast_ctx(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    # No-op context manager for non-CUDA devices.
    import contextlib
    return contextlib.nullcontext()


# ============================================================
# Tracking session: holds inference state + per-frame annotations
# ============================================================
class TrackingSession:
    def __init__(self, predictor, frames_dir, device, obj_id=1):
        self.predictor = predictor
        self.frames_dir = frames_dir
        self.device = device
        self.obj_id = obj_id
        # frame_idx -> dict(box=ndarray|None, points=ndarray, labels=ndarray)
        self.annotations = {}
        # frame_idx -> bool ndarray
        self.video_segments = {}
        with torch.inference_mode():
            self.inference_state = predictor.init_state(video_path=frames_dir)

    def reset_predictor_state(self):
        with torch.inference_mode():
            self.predictor.reset_state(self.inference_state)

    def set_annotation(self, frame_idx, box, points, labels):
        self.annotations[frame_idx] = {
            "box": box,
            "points": points if points is not None else np.zeros((0, 2), dtype=np.float32),
            "labels": labels if labels is not None else np.zeros((0,), dtype=np.int32),
        }

    def remove_annotation(self, frame_idx):
        self.annotations.pop(frame_idx, None)

    def propagate(self):
        """Reset predictor state, re-add every annotation, run propagation forward."""
        if not self.annotations:
            print("[WARN] No annotations to propagate.")
            return
        self.reset_predictor_state()
        with torch.inference_mode(), autocast_ctx(self.device):
            for fidx in sorted(self.annotations.keys()):
                ann = self.annotations[fidx]
                pts = ann["points"] if len(ann["points"]) > 0 else None
                labs = ann["labels"] if len(ann["labels"]) > 0 else None
                self.predictor.add_new_points_or_box(
                    inference_state=self.inference_state,
                    frame_idx=fidx,
                    obj_id=self.obj_id,
                    points=pts,
                    labels=labs,
                    box=ann["box"],
                )
            self.video_segments = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(self.inference_state):
                for i, oid in enumerate(out_obj_ids):
                    if int(oid) != self.obj_id:
                        continue
                    mask = (out_mask_logits[i] > MASK_THRESHOLD).detach().cpu().numpy().squeeze().astype(bool)
                    self.video_segments[out_frame_idx] = mask
        self._report_suspicious_frames()

    def _report_suspicious_frames(self):
        prev_area = None
        suspicious = []
        for fidx in sorted(self.video_segments.keys()):
            area = int(self.video_segments[fidx].sum())
            if area == 0:
                if prev_area is not None and prev_area > 0:
                    suspicious.append((fidx, "mask vanished"))
            else:
                if prev_area is not None and prev_area > 0:
                    ratio = area / max(prev_area, 1)
                    if ratio < AREA_DROP_RATIO:
                        suspicious.append((fidx, f"area dropped {prev_area}->{area}"))
                    elif ratio > AREA_GROW_RATIO:
                        suspicious.append((fidx, f"area grew {prev_area}->{area}"))
                prev_area = area
        if suspicious:
            print(f"[HINT] {len(suspicious)} frame(s) look suspicious; consider reviewing them:")
            for fidx, reason in suspicious[:20]:
                print(f"       frame {fidx}: {reason}")
            if len(suspicious) > 20:
                print(f"       ... and {len(suspicious) - 20} more")


# ============================================================
# Review / refinement UI
# ============================================================
class ReviewUI:
    """Scrub through frames, view current mask, re-annotate failing frames.

    Controls:
      click/drag scrub bar  seek to any frame
      .  / ,                next / prev frame
      ]  / [                +10 / -10 frames
      g                     jump to specific frame index (typed in terminal)
      h / e                 first / last frame
      a                     annotate current frame (opens prompt editor)
      d                     delete annotation on current frame
      p                     propagate (re-run tracking with all annotations)
      s                     save outputs and exit
      q / Esc               quit without saving final outputs
    """

    def __init__(self, session, frame_count, frames_dir):
        self.session = session
        self.frame_count = frame_count
        self.frames_dir = frames_dir
        self.cur = 0
        self.window_name = "SAM2 review (drag scrub bar below; a=annotate p=propagate s=save q=quit)"
        self.dirty = False  # annotations changed since last propagation

        # In-frame scrubber geometry. Sized to match the video width so the
        # scrub bar looks like a normal video player's seek bar.
        first_frame = cv2.imread(os.path.join(frames_dir, "00000.jpg"))
        if first_frame is None:
            raise RuntimeError("ReviewUI could not read the first frame to size the scrubber.")
        self.img_h, self.img_w = first_frame.shape[:2]
        self.scrub_pad = 10                 # horizontal padding on each side
        self.scrub_h = 22                   # bar height
        self.scrub_bottom_margin = 8        # distance from bottom edge of image
        self._scrub_dragging = False

    def _frame_path(self, idx):
        return os.path.join(self.frames_dir, f"{idx:05d}.jpg")

    def _scrub_bar_rect(self):
        y1 = self.img_h - self.scrub_bottom_margin - self.scrub_h
        y2 = self.img_h - self.scrub_bottom_margin
        return self.scrub_pad, y1, self.img_w - self.scrub_pad, y2

    def _x_to_frame(self, x):
        usable = self.img_w - 2 * self.scrub_pad
        rel = (x - self.scrub_pad) / max(usable, 1)
        rel = max(0.0, min(1.0, rel))
        return int(round(rel * max(self.frame_count - 1, 0)))

    def _on_mouse(self, event, x, y, flags, param):
        x1, y1, x2, y2 = self._scrub_bar_rect()
        # Enlarge the hit area slightly so the bar is easy to click.
        in_bar = (x1 - 4 <= x <= x2 + 4) and (y1 - 6 <= y <= y2 + 6)
        if event == cv2.EVENT_LBUTTONDOWN and in_bar:
            self._scrub_dragging = True
            self.cur = self._x_to_frame(x)
        elif event == cv2.EVENT_MOUSEMOVE and self._scrub_dragging:
            self.cur = self._x_to_frame(x)
        elif event == cv2.EVENT_LBUTTONUP:
            self._scrub_dragging = False

    def _build_window(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._on_mouse)

    def _render(self):
        idx = self.cur
        frame = cv2.imread(self._frame_path(idx))
        if frame is None:
            return None
        mask = self.session.video_segments.get(idx)
        vis = frame
        if mask is not None and mask.any():
            vis = overlay_mask(frame, mask, alpha=OVERLAY_ALPHA)
            ys, xs = np.where(mask)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.circle(vis, (int(xs.mean()), int(ys.mean())), 4, (255, 255, 255), -1)
        if idx in self.session.annotations:
            ann = self.session.annotations[idx]
            vis = draw_prompt_marks(vis, ann["box"], ann["points"], ann["labels"])

        keyframes = sorted(self.session.annotations.keys())
        area = int(mask.sum()) if mask is not None else 0
        lines = [
            f"frame {idx}/{self.frame_count - 1}    mask area: {area}",
            f"keyframes: {keyframes}    {'[NEEDS PROPAGATION]' if self.dirty else ''}",
            ", . = -/+ 1 frame   [ ] = -/+ 10   a=annotate  d=del-kf  p=propagate  s=save  q=quit",
        ]
        y = 25
        for t in lines:
            cv2.putText(vis, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24

        # Full-width scrub bar at the bottom of the video (same length as the
        # image, minus a small horizontal pad). Click or drag to seek.
        x1, y1, x2, y2 = self._scrub_bar_rect()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (60, 60, 60), -1)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (180, 180, 180), 1)
        usable_w = x2 - x1
        if self.frame_count > 1:
            # keyframe ticks
            for kf in keyframes:
                kx = x1 + int(usable_w * kf / (self.frame_count - 1))
                cv2.line(vis, (kx, y1 + 2), (kx, y2 - 2), (0, 220, 0), 2)
            # playhead + handle
            cur_x = x1 + int(usable_w * idx / (self.frame_count - 1))
            cv2.line(vis, (cur_x, y1 - 3), (cur_x, y2 + 3), (0, 255, 255), 2)
            cv2.circle(vis, (cur_x, (y1 + y2) // 2),
                       (y2 - y1) // 2 - 2, (0, 255, 255), -1)
        return vis

    def _annotate_current(self):
        idx = self.cur
        frame = cv2.imread(self._frame_path(idx))
        if frame is None:
            return
        # Use current mask overlay as background to help the user line up corrections.
        mask = self.session.video_segments.get(idx)
        bg = overlay_mask(frame, mask, alpha=0.30) if mask is not None else frame
        title = [
            f"Annotating frame {idx}.  Drag LEFT = box, SHIFT+LEFT = pos pt, SHIFT+RIGHT = neg pt.",
            "r=reset  Backspace=undo  Enter/Space=confirm  q/Esc=cancel",
        ]
        result = PromptUI(frame, title_lines=title, background_overlay=bg).run(require_box=False)
        if result is None:
            print(f"[INFO] cancelled annotation on frame {idx}")
            return
        box, pts, labs = result
        self.session.set_annotation(idx, box, pts, labs)
        self.dirty = True
        print(f"[INFO] saved annotation on frame {idx} (box={'yes' if box is not None else 'no'}, pts={len(pts)})")

    def _delete_current(self):
        idx = self.cur
        if idx in self.session.annotations:
            self.session.remove_annotation(idx)
            self.dirty = True
            print(f"[INFO] removed annotation on frame {idx}")
        else:
            print(f"[INFO] frame {idx} has no annotation")

    def _jump_to_frame_via_terminal(self):
        try:
            s = input("Jump to frame index: ").strip()
            target = int(s)
            self.cur = max(0, min(self.frame_count - 1, target))
        except Exception as e:
            print(f"[WARN] invalid input: {e}")

    def run(self):
        self._build_window()
        print()
        print("[INFO] Review UI controls:")
        print("         - Click or drag the scrub bar at the bottom of the video to seek.")
        print("         - , / . : step -1 / +1 frame")
        print("         - [ / ] : step -10 / +10 frames")
        print("         - h / e : jump to first / last frame")
        print("         - a     : annotate current frame (add a keyframe)")
        print("         - d     : delete annotation on current frame")
        print("         - p     : propagate (re-run tracking with all keyframes)")
        print("         - g     : type a frame index in this terminal to jump to it")
        print("         - s     : save outputs and exit")
        print("         - q/Esc : quit without saving")
        print()

        save_requested = False
        while True:
            img = self._render()
            if img is not None:
                cv2.imshow(self.window_name, img)
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue

            if key == ord('.'):
                self.cur = min(self.frame_count - 1, self.cur + 1)
            elif key == ord(','):
                self.cur = max(0, self.cur - 1)
            elif key == ord(']'):
                self.cur = min(self.frame_count - 1, self.cur + 10)
            elif key == ord('['):
                self.cur = max(0, self.cur - 10)
            elif key in (ord('h'), ord('H')):
                self.cur = 0
            elif key in (ord('e'), ord('E')):
                self.cur = self.frame_count - 1
            elif key in (ord('a'), ord('A')):
                cv2.destroyWindow(self.window_name)
                self._annotate_current()
                self._build_window()
            elif key in (ord('d'), ord('D')):
                self._delete_current()
            elif key in (ord('p'), ord('P')):
                print("[INFO] propagating with all annotations...")
                cv2.imshow(self.window_name, self._render() if img is None else img)
                cv2.waitKey(1)
                self.session.propagate()
                self.dirty = False
                print("[INFO] propagation complete.")
            elif key in (ord('g'), ord('G')):
                self._jump_to_frame_via_terminal()
            elif key in (ord('s'), ord('S')):
                if self.dirty:
                    print("[INFO] propagating before save (annotations changed)...")
                    self.session.propagate()
                    self.dirty = False
                save_requested = True
                break
            elif key in (27, ord('q'), ord('Q')):
                ans = input("Quit without saving final outputs? (y/N): ").strip().lower()
                if ans == "y":
                    save_requested = False
                    break
        cv2.destroyAllWindows()
        return save_requested


# ============================================================
# Output writers
# ============================================================
def write_outputs(session, frames_dir, masks_dir, vis_dir, out_video, frame_count, fps, width, height):
    ensure_dir(masks_dir)
    ensure_dir(vis_dir)
    print("[INFO] writing mask images and visualization frames...")
    for fidx in range(frame_count):
        frame_path = os.path.join(frames_dir, f"{fidx:05d}.jpg")
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
        mask_bool = session.video_segments.get(fidx)
        if mask_bool is not None and EXPORT_MASK_PNG:
            cv2.imwrite(os.path.join(masks_dir, f"{fidx:05d}.png"), mask_bool.astype(np.uint8) * 255)
        vis = frame
        if mask_bool is not None and mask_bool.any():
            vis = overlay_mask(frame, mask_bool, alpha=OVERLAY_ALPHA)
            ys, xs = np.where(mask_bool)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.circle(vis, (int(xs.mean()), int(ys.mean())), 4, (255, 255, 255), -1)
        if fidx in session.annotations:
            ann = session.annotations[fidx]
            vis = draw_prompt_marks(vis, ann["box"], ann["points"], ann["labels"])
        cv2.imwrite(os.path.join(vis_dir, f"{fidx:05d}.jpg"), vis,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)])

    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps if fps > 0 else 30.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for: {out_video}")
    for fidx in range(frame_count):
        vis = cv2.imread(os.path.join(vis_dir, f"{fidx:05d}.jpg"))
        if vis is None:
            vis = cv2.imread(os.path.join(frames_dir, f"{fidx:05d}.jpg"))
        if vis is None:
            continue
        writer.write(vis)
    writer.release()


def save_annotations(session, path):
    """Persist keyframe annotations to a .npz so they can be inspected/reloaded."""
    payload = {}
    for fidx, ann in session.annotations.items():
        payload[f"f{fidx}_box"] = ann["box"] if ann["box"] is not None else np.array([], dtype=np.float32)
        payload[f"f{fidx}_points"] = ann["points"]
        payload[f"f{fidx}_labels"] = ann["labels"]
    payload["frame_indices"] = np.array(sorted(session.annotations.keys()), dtype=np.int64)
    np.savez(path, **payload)


# ============================================================
# Main
# ============================================================
def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"VIDEO_PATH not found: {VIDEO_PATH}")
    if not os.path.isdir(SAM2_REPO):
        raise FileNotFoundError(f"SAM2_REPO not found: {SAM2_REPO}")
    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(f"CHECKPOINT not found: {CHECKPOINT}")

    ensure_dir(OUTPUT_DIR)
    frames_dir = os.path.join(OUTPUT_DIR, "frames_jpg")
    masks_dir = os.path.join(OUTPUT_DIR, "masks_png")
    vis_dir = os.path.join(OUTPUT_DIR, "vis_frames")

    # Re-extract frames every run; SAM2's init_state expects a clean numbered dir.
    if os.path.isdir(frames_dir):
        shutil.rmtree(frames_dir)
    print("[INFO] extracting frames...")
    info = extract_frames(VIDEO_PATH, frames_dir, jpeg_quality=JPEG_QUALITY)
    fps, width, height = info["fps"], info["width"], info["height"]
    # Trust on-disk count over container metadata.
    frame_count = len([n for n in os.listdir(frames_dir) if n.endswith(".jpg")])
    print(f"[INFO] extracted {frame_count} frames, size={width}x{height}, fps={fps:.3f}")

    sys.path.insert(0, SAM2_REPO)
    from sam2.build_sam import build_sam2_video_predictor

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[INFO] device = {device}")

    predictor = build_sam2_video_predictor(MODEL_CFG, CHECKPOINT, device=device, vos_optimized=USE_VOS_OPTIMIZED)

    print("[INFO] initializing SAM2 video state (this encodes all frames once)...")
    session = TrackingSession(predictor, frames_dir, device, obj_id=OBJ_ID)

    # ---- initial annotation on frame 0 ----
    first_frame = cv2.imread(os.path.join(frames_dir, "00000.jpg"))
    print("[INFO] draw initial box around the object on frame 0.")
    title = [
        "Frame 0: initial annotation. Drag LEFT = box (required to start).",
        "SHIFT + LEFT click = positive point, SHIFT + RIGHT click = negative point.",
        "r=reset  Backspace=undo  Enter/Space=confirm  q/Esc=quit",
    ]
    result = PromptUI(first_frame, title_lines=title).run(require_box=True)
    if result is None:
        print("[ERR] cancelled by user before any annotation.")
        return
    box, pts, labs = result
    session.set_annotation(0, box, pts, labs)
    print(f"[INFO] frame 0 annotation: box={box.tolist()}, points={pts.tolist()}, labels={labs.tolist()}")

    print("[INFO] running initial propagation...")
    session.propagate()
    print(f"[INFO] tracked {len(session.video_segments)} frames.")

    # ---- interactive review / refinement ----
    print()
    print("[INFO] entering review UI. Drag the scrub bar at the bottom of the video to seek;")
    print("[INFO] press 'a' on any failing frame to add a keyframe, 'p' to re-propagate, 's' to save.")
    review = ReviewUI(session, frame_count, frames_dir)
    save_requested = review.run()

    if not save_requested:
        print("[INFO] exited without saving final outputs.")
        return

    # ---- export ----
    out_video = os.path.join(OUTPUT_DIR, "tracked_overlay.mp4")
    write_outputs(session, frames_dir, masks_dir, vis_dir, out_video, frame_count, fps, width, height)
    save_annotations(session, os.path.join(OUTPUT_DIR, "keyframe_annotations.npz"))

    print("\n[INFO] Done.")
    print(f"[INFO] Output dir       : {OUTPUT_DIR}")
    print(f"[INFO] Overlay video    : {out_video}")
    print(f"[INFO] Masks dir        : {masks_dir}")
    print(f"[INFO] Keyframe dump    : {os.path.join(OUTPUT_DIR, 'keyframe_annotations.npz')}")
    print(f"[INFO] Final keyframes  : {sorted(session.annotations.keys())}")


if __name__ == "__main__":
    main()
