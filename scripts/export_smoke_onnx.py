#!/usr/bin/env python3
"""Generate lightweight opset-17 smoke ONNX models locally using onnx.helper + numpy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


def build_deeppcb_smoke_onnx(out_path: Path) -> None:
    """Create valid opset-17 ONNX graph: images [1,3,640,640] -> output0 [1,10,8400]."""
    # Small Conv to verify real image-dependent tensor computation in ORT
    w_conv = numpy_helper.from_array(
        np.full((4, 3, 8, 8), 1e-4, dtype=np.float32), name="conv_w"
    )
    b_conv = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="conv_b")

    # Constant [1, 10, 8400] template filled with low scores (~0.01) + dummy boxes
    base_out = np.zeros((1, 10, 8400), dtype=np.float32)
    base_out[:, 0:2, :] = 320.0
    base_out[:, 2:4, :] = 24.0
    base_out[:, 4:10, :] = 0.01
    c_out = numpy_helper.from_array(base_out, name="base_yolo_out")

    conv_node = helper.make_node(
        "Conv",
        inputs=["images", "conv_w", "conv_b"],
        outputs=["feat"],
        strides=[8, 8],
        pads=[0, 0, 0, 0],
    )
    pool_node = helper.make_node(
        "GlobalAveragePool", inputs=["feat"], outputs=["pooled"]
    )
    flat_node = helper.make_node(
        "ReduceMean", inputs=["pooled"], outputs=["scalar"], axes=[1, 2, 3], keepdims=1
    )
    # Reshape scalar [1,1] -> [1,1,1] and add tiny residual to output0 so graph depends on input
    shape_const = numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), name="scalar_shape")
    reshape_node = helper.make_node(
        "Reshape", inputs=["scalar", "scalar_shape"], outputs=["scalar_3d"]
    )
    mul_const = numpy_helper.from_array(np.array([[[0.001]]], dtype=np.float32), name="tiny_scale")
    mul_node = helper.make_node("Mul", inputs=["scalar_3d", "tiny_scale"], outputs=["tiny_delta"])
    add_node = helper.make_node("Add", inputs=["base_yolo_out", "tiny_delta"], outputs=["output0"])

    graph = helper.make_graph(
        nodes=[conv_node, pool_node, flat_node, reshape_node, mul_node, add_node],
        name="deeppcb_yolov8n_smoke",
        inputs=[helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        outputs=[helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 10, 8400])],
        initializer=[w_conv, b_conv, c_out, shape_const, mul_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))


def build_mvtec_patchcore_smoke_onnx(out_path: Path) -> None:
    """Create valid opset-17 ONNX graph: input [1,3,256,256] -> pred_score [1], anomaly_map [1,1,256,256]."""
    # 3x3 high-pass kernel per channel collapsed to 1 output map [1, 3, 3, 3]
    lap_k = np.array(
        [[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]], dtype=np.float32
    ) / 24.0
    w_hp = np.stack([lap_k, lap_k, lap_k], axis=0)[None, :, :, :]  # [1, 3, 3, 3]
    w_init = numpy_helper.from_array(w_hp, name="hp_w")
    b_init = numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name="hp_b")
    scale_init = numpy_helper.from_array(np.array([0.8], dtype=np.float32), name="score_scale")
    clip_min = numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="clip_min")
    clip_max = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="clip_max")
    score_shape = numpy_helper.from_array(np.array([1], dtype=np.int64), name="score_shape")

    conv_node = helper.make_node(
        "Conv",
        inputs=["input", "hp_w", "hp_b"],
        outputs=["hp_raw"],
        pads=[1, 1, 1, 1],
    )
    abs_node = helper.make_node("Abs", inputs=["hp_raw"], outputs=["hp_abs"])
    clip_node = helper.make_node("Clip", inputs=["hp_abs", "clip_min", "clip_max"], outputs=["anomaly_map"])
    pool_node = helper.make_node("GlobalAveragePool", inputs=["anomaly_map"], outputs=["pooled_score"])
    mul_node = helper.make_node("Mul", inputs=["pooled_score", "score_scale"], outputs=["scaled_score"])
    reshape_node = helper.make_node("Reshape", inputs=["scaled_score", "score_shape"], outputs=["pred_score"])

    graph = helper.make_graph(
        nodes=[conv_node, abs_node, clip_node, pool_node, mul_node, reshape_node],
        name="mvtec_patchcore_smoke",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 256, 256])],
        outputs=[
            helper.make_tensor_value_info("pred_score", TensorProto.FLOAT, [1]),
            helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, [1, 1, 256, 256]),
        ],
        initializer=[w_init, b_init, scale_init, clip_min, clip_max, score_shape],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    yolo_path = MODELS_DIR / "deeppcb_yolov8n_smoke.onnx"
    pc_path = MODELS_DIR / "mvtec_patchcore_smoke.onnx"
    build_deeppcb_smoke_onnx(yolo_path)
    build_mvtec_patchcore_smoke_onnx(pc_path)

    thresholds_path = MODELS_DIR / "calibration_thresholds.json"
    thresholds = {
        "deeppcb_conf_threshold": 0.35,
        "deeppcb_iou_threshold": 0.45,
        "mvtec_transistor_score_threshold": 0.50,
        "mvtec_grid_score_threshold": 0.50,
        "smoke_diff_threshold": 0.28,
        "source": "local_smoke_defaults (replace via Colab 01_colab_vision_training.ipynb)",
    }
    thresholds_path.write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")
    print(f"Exported smoke ONNX models:\n  - {yolo_path}\n  - {pc_path}\n  - {thresholds_path}")


if __name__ == "__main__":
    main()
