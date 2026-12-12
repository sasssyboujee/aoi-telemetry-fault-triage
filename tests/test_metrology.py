import ast
from pathlib import Path

import cv2
import numpy as np

from src.metrology.alignment import register_optical_pair
from src.metrology.image_quality import measure_image_quality
from src.metrology.signal_gates import evaluate_optical_gates


def _make_textured_pcb(size: int = 320) -> np.ndarray:
    rng = np.random.default_rng(7)
    img = np.full((size, size, 3), 175, dtype=np.uint8)
    for x in range(20, size - 20, 28):
        cv2.line(img, (x, 12), (x, size - 12), (45, 95, 50), 3)
    for y in range(24, size - 24, 36):
        cv2.line(img, (12, y), (size - 12, y), (70, 70, 70), 2)
    for _ in range(18):
        cx, cy = int(rng.integers(30, size - 30)), int(rng.integers(30, size - 30))
        cv2.circle(img, (cx, cy), 8, (35, 35, 130), -1)
    return img


def test_metrology_contains_zero_ml_imports() -> None:
    forbidden = {"torch", "torchvision", "ultralytics", "anomalib", "onnx", "onnxruntime", "google"}
    for py_file in Path("src/metrology").glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"ML import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"ML import {node.module} in {py_file}"


def test_subpixel_registration_recovers_synthetic_shifts() -> None:
    template = _make_textured_pcb()
    h, w = template.shape[:2]

    for dx, dy in [(4.5, -3.25), (-6.0, 2.0)]:
        mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        shifted = cv2.warpAffine(template, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        res = register_optical_pair(template, shifted, px_per_mm=48.0)
        assert abs(res.shift_x_px - dx) <= 0.25
        assert abs(res.shift_y_px - dy) <= 0.25
        assert res.ncc_alignment_score > 0.90


def test_optical_gates_detect_defocus_and_darkness() -> None:
    template = _make_textured_pcb()
    nom_align = register_optical_pair(template, template, px_per_mm=48.0)
    nom_qual = measure_image_quality(template)
    assert evaluate_optical_gates(nom_align, nom_qual).optical_gate_pass is True

    dark = (template.astype(np.float32) * 0.25).astype(np.uint8)
    dark_qual = measure_image_quality(dark)
    dark_gate = evaluate_optical_gates(nom_align, dark_qual)
    assert dark_gate.optical_gate_pass is False
    assert any("mean_luma" in f for f in dark_gate.gate_failures)

    blurred = cv2.GaussianBlur(template, (13, 13), sigmaX=3.2)
    blur_qual = measure_image_quality(blurred)
    blur_gate = evaluate_optical_gates(nom_align, blur_qual)
    assert blur_gate.optical_gate_pass is False
    assert any("laplacian_sharpness" in f for f in blur_gate.gate_failures)
