import json
from pathlib import Path

import cv2

from src.vision.onnx_inspector import OnnxVisionInspector


def test_onnx_inspector_deeppcb_and_mvtec_cpu_latency() -> None:
    inspector = OnnxVisionInspector(models_dir=Path("models"))

    pcb_temp = sorted(Path("data/raw/DeepPCB/PCBData").glob("*/*/*_temp.jpg"))[0]
    pcb_test = pcb_temp.with_name(pcb_temp.name.replace("_temp.jpg", "_test.jpg"))
    temp_img = cv2.imread(str(pcb_temp), cv2.IMREAD_COLOR)
    test_img = cv2.imread(str(pcb_test), cv2.IMREAD_COLOR)
    assert temp_img is not None and test_img is not None

    # Warmup once, then measure latency on tested PCB image
    _ = inspector.inspect("deeppcb", temp_img, template_bgr=temp_img)
    pcb_res = inspector.inspect("deeppcb", test_img, template_bgr=temp_img)
    assert pcb_res.inference_latency_ms < 350.0
    assert pcb_res.overlay_bgr is not None
    assert pcb_res.overlay_bgr.shape == test_img.shape
    assert pcb_res.defect_detected is True

    # MVTec transistor good vs defective sample
    mv_good = sorted(Path("data/raw/mvtec_ad/transistor/test/good").glob("*.png"))[0]
    mv_bad = sorted(Path("data/raw/mvtec_ad/transistor/test/damaged_case").glob("*.png"))[0]
    mv_good_img = cv2.imread(str(mv_good), cv2.IMREAD_COLOR)
    mv_bad_img = cv2.imread(str(mv_bad), cv2.IMREAD_COLOR)
    assert mv_good_img is not None and mv_bad_img is not None

    _ = inspector.inspect("mvtec_transistor", mv_good_img, template_bgr=mv_good_img)
    mv_good_res = inspector.inspect("mvtec_transistor", mv_good_img, template_bgr=mv_good_img)
    mv_res = inspector.inspect("mvtec_transistor", mv_bad_img, template_bgr=mv_good_img)
    assert mv_res.inference_latency_ms < 350.0
    assert mv_res.overlay_bgr is not None
    assert mv_res.overlay_bgr.shape == mv_bad_img.shape
    assert mv_good_res.defect_detected is False
    assert mv_res.defect_detected is True


def test_colab_notebook_is_valid_nbformat_v4() -> None:
    nb_path = Path("notebooks/01_colab_vision_training.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
