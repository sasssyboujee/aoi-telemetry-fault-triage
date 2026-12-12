from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class AlignmentResult:
    shift_x_px: float
    shift_y_px: float
    reg_dx_um: float
    reg_dy_um: float
    ncc_alignment_score: float
    aligned_captured: np.ndarray
    diff_overlay: np.ndarray


def register_optical_pair(
    template_bgr: np.ndarray,
    captured_bgr: np.ndarray,
    px_per_mm: float = 48.0,
) -> AlignmentResult:
    """Deterministically recover sub-pixel translation between template and captured frame."""
    if template_bgr.shape[:2] != captured_bgr.shape[:2]:
        captured_resized = cv2.resize(
            captured_bgr,
            (template_bgr.shape[1], template_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        captured_resized = captured_bgr

    ref_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cur_gray = cv2.cvtColor(captured_resized, cv2.COLOR_BGR2GRAY).astype(np.float32)

    h, w = ref_gray.shape
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (shift_x, shift_y), _ = cv2.phaseCorrelate(ref_gray, cur_gray, hann)

    # Sub-pixel ECC refinement for deterministic metrology (<0.05 px residual)
    try:
        warp = np.array([[1.0, 0.0, float(shift_x)], [0.0, 1.0, float(shift_y)]], dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 1e-4)
        _, warp = cv2.findTransformECC(ref_gray, cur_gray, warp, cv2.MOTION_TRANSLATION, criteria)
        shift_x = float(warp[0, 2])
        shift_y = float(warp[1, 2])
    except cv2.error:
        pass  # Fall back to phaseCorrelate estimate on severe defocus/jam/darkness

    # Translate captured image back onto template coordinate frame
    inv_mat = np.float32([[1.0, 0.0, -shift_x], [0.0, 1.0, -shift_y]])
    aligned = cv2.warpAffine(
        captured_resized,
        inv_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # Compute normalized cross-correlation on central ROI to avoid border reflection artifacts
    margin_y = max(4, int(0.08 * h))
    margin_x = max(4, int(0.08 * w))
    ref_roi = ref_gray[margin_y : h - margin_y, margin_x : w - margin_x]
    aln_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype(np.float32)
    aln_roi = aln_gray[margin_y : h - margin_y, margin_x : w - margin_x]

    ref_std = float(np.std(ref_roi))
    aln_std = float(np.std(aln_roi))
    if ref_std < 1e-6 or aln_std < 1e-6:
        ncc = 0.0
    else:
        ref_norm = (ref_roi - float(np.mean(ref_roi))) / ref_std
        aln_norm = (aln_roi - float(np.mean(aln_roi))) / aln_std
        ncc = float(np.clip(np.mean(ref_norm * aln_norm), -1.0, 1.0))

    # Build false-color differential inspection overlay
    abs_diff = cv2.absdiff(
        cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY),
    )
    heat = cv2.applyColorMap(cv2.normalize(abs_diff, None, 0, 255, cv2.NORM_MINMAX), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(aligned, 0.65, heat, 0.35, 0.0)

    um_per_px = 1000.0 / float(px_per_mm)
    return AlignmentResult(
        shift_x_px=round(float(shift_x), 4),
        shift_y_px=round(float(shift_y), 4),
        reg_dx_um=round(float(shift_x) * um_per_px, 2),
        reg_dy_um=round(float(shift_y) * um_per_px, 2),
        ncc_alignment_score=round(ncc, 4),
        aligned_captured=aligned,
        diff_overlay=overlay,
    )
