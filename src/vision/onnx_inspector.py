from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEEPPCB_CLASSES = ("open", "short", "mousebite", "spur", "copper", "pinhole")


@dataclass(slots=True)
class BoundingBoxPrediction:
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


@dataclass(slots=True)
class VisionInspectionResult:
    model_name: str
    is_smoke_model: bool
    defect_detected: bool
    top_defect_class: str
    max_score: float
    defect_count: int
    inference_latency_ms: float
    boxes: list[BoundingBoxPrediction] = field(default_factory=list)
    overlay_bgr: np.ndarray | None = None


class OnnxVisionInspector:
    """CPU ONNX Runtime inspector supporting DeepPCB YOLOv8n and MVTec PatchCore."""

    def __init__(self, models_dir: Path = DEFAULT_MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        thresh_path = self.models_dir / "calibration_thresholds.json"
        if thresh_path.exists():
            self.thresholds = json.loads(thresh_path.read_text(encoding="utf-8"))
        else:
            self.thresholds = {
                "deeppcb_conf_threshold": 0.35,
                "deeppcb_iou_threshold": 0.45,
                "mvtec_transistor_score_threshold": 0.50,
                "mvtec_grid_score_threshold": 0.50,
            }

        self._sessions: dict[str, tuple[ort.InferenceSession, str, bool]] = {}

    def _get_session(self, key: str) -> tuple[ort.InferenceSession, str, bool]:
        if key in self._sessions:
            return self._sessions[key]

        candidates: dict[str, tuple[str, str]] = {
            "deeppcb": ("deeppcb_yolov8n.onnx", "deeppcb_yolov8n_smoke.onnx"),
            "mvtec_transistor": ("mvtec_patchcore_transistor.onnx", "mvtec_patchcore_smoke.onnx"),
            "mvtec_grid": ("mvtec_patchcore_grid.onnx", "mvtec_patchcore_smoke.onnx"),
        }
        prod_name, smoke_name = candidates[key]
        prod_path = self.models_dir / prod_name
        smoke_path = self.models_dir / smoke_name

        if prod_path.exists():
            chosen = prod_path
            is_smoke = False
        elif smoke_path.exists():
            chosen = smoke_path
            is_smoke = True
        else:
            raise FileNotFoundError(
                f"Neither {prod_path} nor {smoke_path} exists. Run scripts/export_smoke_onnx.py."
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(str(chosen), sess_options=opts, providers=["CPUExecutionProvider"])
        entry = (session, chosen.stem, is_smoke)
        self._sessions[key] = entry
        return entry

    def inspect(
        self,
        dataset_source: str,
        aligned_bgr: np.ndarray,
        template_bgr: np.ndarray | None = None,
    ) -> VisionInspectionResult:
        if dataset_source == "deeppcb":
            return self._inspect_deeppcb(aligned_bgr, template_bgr=template_bgr)
        if dataset_source in ("mvtec_transistor", "mvtec_grid"):
            return self._inspect_mvtec(dataset_source, aligned_bgr, template_bgr=template_bgr)
        raise ValueError(f"Unsupported dataset_source: {dataset_source}")

    def _inspect_deeppcb(
        self,
        aligned_bgr: np.ndarray,
        template_bgr: np.ndarray | None = None,
    ) -> VisionInspectionResult:
        session, model_name, is_smoke = self._get_session("deeppcb")
        orig_h, orig_w = aligned_bgr.shape[:2]

        rgb = cv2.cvtColor(cv2.resize(aligned_bgr, (640, 640)), cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        input_name = session.get_inputs()[0].name
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: tensor})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        preds = np.squeeze(outputs[0], axis=0)  # [10, 8400]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # [8400, 10]

        conf_thr = float(self.thresholds.get("deeppcb_conf_threshold", 0.35))
        iou_thr = float(self.thresholds.get("deeppcb_iou_threshold", 0.45))

        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        cls_ids: list[int] = []
        scale_x = orig_w / 640.0
        scale_y = orig_h / 640.0

        class_scores = preds[:, 4 : 4 + len(DEEPPCB_CLASSES)]
        best_cls = np.argmax(class_scores, axis=1)
        best_conf = class_scores[np.arange(len(preds)), best_cls]
        mask = best_conf >= conf_thr

        for row, c_id, conf in zip(preds[mask], best_cls[mask], best_conf[mask]):
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = (cx - bw / 2.0) * scale_x
            y1 = (cy - bh / 2.0) * scale_y
            boxes_xywh.append([x1, y1, bw * scale_x, bh * scale_y])
            scores.append(float(conf))
            cls_ids.append(int(c_id))

        decoded: list[BoundingBoxPrediction] = []
        if boxes_xywh:
            keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thr, iou_thr)
            for idx in np.array(keep).flatten().tolist():
                x, y, w, h = boxes_xywh[idx]
                decoded.append(
                    BoundingBoxPrediction(
                        class_name=DEEPPCB_CLASSES[cls_ids[idx]],
                        confidence=round(scores[idx], 4),
                        bbox_xyxy=(
                            max(0, int(round(x))),
                            max(0, int(round(y))),
                            min(orig_w - 1, int(round(x + w))),
                            min(orig_h - 1, int(round(y + h))),
                        ),
                    )
                )

        # In smoke-model mode (before Colab weights are dropped in), visualize deterministic diff blobs
        if is_smoke and not decoded and template_bgr is not None:
            decoded, smoke_score = self._smoke_template_diff_boxes(template_bgr, aligned_bgr)
        else:
            smoke_score = 0.0

        overlay = aligned_bgr.copy()
        for pred in decoded:
            x1, y1, x2, y2 = pred.bbox_xyxy
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                overlay,
                f"{pred.class_name} {pred.confidence:.2f}",
                (x1, max(14, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        max_score = max([p.confidence for p in decoded], default=max(float(np.max(best_conf)), smoke_score))
        return VisionInspectionResult(
            model_name=model_name,
            is_smoke_model=is_smoke,
            defect_detected=len(decoded) > 0,
            top_defect_class=decoded[0].class_name if decoded else "none",
            max_score=round(float(max_score), 4),
            defect_count=len(decoded),
            inference_latency_ms=round(latency_ms, 2),
            boxes=decoded,
            overlay_bgr=overlay,
        )

    def _inspect_mvtec(
        self,
        dataset_source: str,
        aligned_bgr: np.ndarray,
        template_bgr: np.ndarray | None = None,
    ) -> VisionInspectionResult:
        session, model_name, is_smoke = self._get_session(dataset_source)
        h, w = aligned_bgr.shape[:2]

        rgb = cv2.cvtColor(cv2.resize(aligned_bgr, (256, 256)), cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        input_name = session.get_inputs()[0].name
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: tensor})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_score = float(np.squeeze(outputs[0]))
        anomaly_map = np.squeeze(outputs[1]).astype(np.float32)

        thr_key = f"{dataset_source}_score_threshold"
        score_thr = float(self.thresholds.get(thr_key, 0.50))

        # In smoke-model mode, blend template-diff cue if reference is provided
        if is_smoke and template_bgr is not None:
            t_rs = cv2.resize(template_bgr, (256, 256))
            c_rs = cv2.resize(aligned_bgr, (256, 256))
            diff = cv2.absdiff(cv2.cvtColor(t_rs, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c_rs, cv2.COLOR_BGR2GRAY))
            # Ignore small registration borders
            diff[:14, :] = 0
            diff[-14:, :] = 0
            diff[:, :14] = 0
            diff[:, -14:] = 0
            p99 = float(np.percentile(diff, 99.5)) / 255.0
            pred_score = max(pred_score, min(1.0, p99 * 1.45))
            anomaly_map = np.maximum(anomaly_map, diff.astype(np.float32) / 255.0)

        # Normalize raw PatchCore L2 distance maps (>1.0) into [0, 1] for Jet heatmap visualization
        am_min, am_max = float(np.min(anomaly_map)), float(np.max(anomaly_map))
        if am_max > 1.0 and (am_max - am_min) > 1e-6:
            vis_map = (anomaly_map - am_min) / (am_max - am_min)
        else:
            vis_map = np.clip(anomaly_map, 0.0, 1.0)

        norm_map = np.clip(vis_map * 255.0, 0, 255).astype(np.uint8)
        heat_full = cv2.applyColorMap(cv2.resize(norm_map, (w, h)), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(aligned_bgr, 0.65, heat_full, 0.35, 0.0)

        defect_detected = pred_score >= score_thr
        return VisionInspectionResult(
            model_name=model_name,
            is_smoke_model=is_smoke,
            defect_detected=defect_detected,
            top_defect_class="surface_anomaly" if defect_detected else "none",
            max_score=round(pred_score, 4),
            defect_count=1 if defect_detected else 0,
            inference_latency_ms=round(latency_ms, 2),
            boxes=[],
            overlay_bgr=overlay,
        )

    @staticmethod
    def _smoke_template_diff_boxes(
        template_bgr: np.ndarray, aligned_bgr: np.ndarray
    ) -> tuple[list[BoundingBoxPrediction], float]:
        t_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        a_gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(t_gray, a_gray)
        # Mask border reflection margin
        h, w = diff.shape
        margin = max(12, int(0.05 * min(h, w)))
        diff[:margin, :] = 0
        diff[-margin:, :] = 0
        diff[:, :margin] = 0
        diff[:, -margin:] = 0

        _, mask = cv2.threshold(diff, 52, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        preds: list[BoundingBoxPrediction] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 24.0:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            conf = min(0.95, 0.55 + area / 600.0)
            preds.append(
                BoundingBoxPrediction(
                    class_name="smoke_diff_defect",
                    confidence=round(float(conf), 4),
                    bbox_xyxy=(x, y, x + bw, y + bh),
                )
            )
        return preds[:8], (max((p.confidence for p in preds), default=0.0))
