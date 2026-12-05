"""YOLO-seg foreground keep + background replace for Kai0 eval.

Uses Ultralytics YOLO11s-seg weights trained for ``clothes`` / ``robot_arm``.
At inference, pixels outside the (dilated, feathered) foreground mask are
replaced by either a Gaussian-blurred copy of the frame (``bg_mode='blur'``)
or solid black (``bg_mode='black'``); clothes and robot-arm pixels stay sharp.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np

DEFAULT_YOLO_WEIGHTS = Path("/media/lenovo/data/kian/kai0/yolo/best.pt")
FG_CLASS_NAMES = ("clothes", "robot_arm")
POLICY_IMAGE_KEYS = (
    "observation.images.top_head",
    "observation.images.hand_left",
    "observation.images.hand_right",
)
BgMode = Literal["blur", "black"]


class YoloBlackBgPreprocessor:
    """Segment clothes/robot_arm and composite over blur or solid-black BG."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_YOLO_WEIGHTS,
        *,
        device: str = "cuda:0",
        conf: float = 0.25,
        dilate: int = 3,
        feather_sigma: float = 1.2,
        bg_mode: BgMode = "blur",
        bg_blur_sigma: float = 7.0,
        imgsz: int = 640,
        warn_empty: bool = True,
    ) -> None:
        mode = str(bg_mode).lower().strip()
        if mode not in ("blur", "black"):
            raise ValueError(f"bg_mode must be 'blur' or 'black', got {bg_mode!r}")
        self.weights = Path(weights).expanduser().resolve()
        self.device = device
        self.conf = float(conf)
        self.dilate = int(dilate)
        self.feather_sigma = float(feather_sigma)
        self.bg_mode: BgMode = mode  # type: ignore[assignment]
        self.bg_blur_sigma = float(bg_blur_sigma)
        self.imgsz = int(imgsz)
        self.warn_empty = bool(warn_empty)
        self._model = None
        self._fg_class_ids: list[int] | None = None
        self._empty_warned = False
        self._debug_dir: Path | None = None
        self._debug_left = 0
        self._debug_index = 0

    def enable_debug(self, out_dir: str | Path, *, max_dumps: int = 3) -> None:
        self._debug_dir = Path(out_dir).expanduser().resolve()
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        self._debug_left = int(max_dumps)
        self._debug_index = 0

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        if not self.weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "ultralytics is required for YOLO bg preprocess. "
                "Install with: pip install ultralytics"
            ) from exc
        self._model = YOLO(str(self.weights))
        names = self._model.names
        if isinstance(names, dict):
            name_to_id = {str(v): int(k) for k, v in names.items()}
        else:
            name_to_id = {str(n): i for i, n in enumerate(names)}
        missing = [n for n in FG_CLASS_NAMES if n not in name_to_id]
        if missing:
            raise RuntimeError(
                f"YOLO model missing class(es) {missing}; have {sorted(name_to_id)}"
            )
        self._fg_class_ids = [name_to_id[n] for n in FG_CLASS_NAMES]
        # Fall back to CPU if the requested CUDA device is unavailable.
        if str(self.device).startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    warnings.warn(
                        f"YOLO bg ({self.bg_mode}): {self.device} unavailable; "
                        "falling back to cpu",
                        stacklevel=2,
                    )
                    self.device = "cpu"
            except Exception:  # noqa: BLE001
                self.device = "cpu"

    @staticmethod
    def _as_hwc_uint8(img: np.ndarray) -> np.ndarray:
        arr = np.asarray(img)
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB uint8, got shape={arr.shape} dtype={arr.dtype}")
        return np.ascontiguousarray(arr)

    def _make_bg(self, img: np.ndarray) -> np.ndarray:
        if self.bg_mode == "black":
            return np.zeros_like(img)
        sigma = max(0.1, float(self.bg_blur_sigma))
        return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

    def _alpha_from_mask(self, mask: np.ndarray) -> np.ndarray:
        m = mask.astype(np.uint8)
        if self.dilate > 0:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * self.dilate + 1, 2 * self.dilate + 1)
            )
            m = cv2.dilate(m, k)
        alpha = m.astype(np.float32)
        if self.feather_sigma > 0:
            alpha = cv2.GaussianBlur(alpha, (0, 0), self.feather_sigma)
        return np.clip(alpha, 0.0, 1.0)[..., None]

    def _masks_from_result(self, result, h: int, w: int) -> np.ndarray:
        keep = np.zeros((h, w), dtype=bool)
        if result.masks is None or result.boxes is None or len(result.boxes) == 0:
            return keep
        cls = result.boxes.cls.detach().cpu().numpy().astype(int)
        assert self._fg_class_ids is not None
        fg = np.isin(cls, np.asarray(self._fg_class_ids, dtype=int))
        if not np.any(fg):
            return keep
        # Ultralytics masks.data is (N, mh, mw); masks.xy are polygons.
        data = result.masks.data.detach().cpu().numpy()
        for i, use in enumerate(fg):
            if not use:
                continue
            m = data[i]
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            keep |= m > 0.5
        return keep

    def process_rgb(self, img: np.ndarray) -> np.ndarray:
        outs = self.process_batch([img])
        return outs[0]

    def process_batch(self, images: Sequence[np.ndarray]) -> list[np.ndarray]:
        self._lazy_load()
        assert self._model is not None
        rgb_list = [self._as_hwc_uint8(im) for im in images]
        if not rgb_list:
            return []
        # Ultralytics expects BGR ndarrays when given numpy.
        bgr_list = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in rgb_list]
        results = self._model.predict(
            source=bgr_list,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        dump_batch = self._debug_dir is not None and self._debug_left > 0
        dump_i = self._debug_index if dump_batch else 0
        outs: list[np.ndarray] = []
        for idx, (rgb, result) in enumerate(zip(rgb_list, results, strict=True)):
            h, w = rgb.shape[:2]
            keep = self._masks_from_result(result, h, w)
            bg = self._make_bg(rgb)
            if not keep.any():
                if self.warn_empty and not self._empty_warned:
                    empty_msg = (
                        "fully black frame"
                        if self.bg_mode == "black"
                        else "fully blurred frame"
                    )
                    warnings.warn(
                        f"YOLO {self.bg_mode}-bg: no clothes/robot_arm mask; "
                        f"outputting {empty_msg}",
                        stacklevel=2,
                    )
                    self._empty_warned = True
                out = bg
                alpha = np.zeros((h, w, 1), dtype=np.float32)
            else:
                alpha = self._alpha_from_mask(keep)
                out = np.clip(
                    alpha * rgb.astype(np.float32) + (1.0 - alpha) * bg.astype(np.float32),
                    0,
                    255,
                ).astype(np.uint8)
            outs.append(out)
            if dump_batch:
                assert self._debug_dir is not None
                stem = self._debug_dir / f"frame{dump_i:02d}_view{idx}"
                suffix = "blackbg" if self.bg_mode == "black" else "blurbg"
                cv2.imwrite(str(stem) + "_rgb.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(stem) + "_mask.png", (keep.astype(np.uint8) * 255))
                cv2.imwrite(
                    str(stem) + "_alpha.png",
                    (np.clip(alpha[..., 0], 0, 1) * 255).astype(np.uint8),
                )
                cv2.imwrite(
                    str(stem) + f"_{suffix}.jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                )
        if dump_batch:
            self._debug_left -= 1
            self._debug_index += 1
        return outs

    def apply_to_policy_payload(self, payload: dict) -> dict:
        """In-place replace policy image keys with bg-processed versions."""
        keys = [k for k in POLICY_IMAGE_KEYS if k in payload]
        if not keys:
            return payload
        processed = self.process_batch([payload[k] for k in keys])
        for k, img in zip(keys, processed, strict=True):
            payload[k] = img
        return payload
