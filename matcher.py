from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

DEFAULT_CONTOUR = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

# 轻量 ASIFT：为单张参考图预生成倾斜视角模板 (sx, sy, shear_x)
# (1.0, 1.0, 0.0) 为正面原图，优先匹配并早退；其余仅在正面未命中时启用
TILT_VARIANTS: list[tuple[float, float, float]] = [
    (1.0, 1.0, 0.0),
    (0.72, 1.0, 0.0),   # 水平左右斜拍 ~44°
    (1.0, 0.72, 0.0),   # 上下仰俯拍 ~44°
    (0.78, 1.0, 0.28),  # 左侧斜拍带剪切
    (0.78, 1.0, -0.28), # 右侧斜拍带剪切
]


def _resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _to_gray_enhanced(bgr: np.ndarray, clahe: cv2.CLAHE) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return clahe.apply(gray)


def _to_rootsift(desc: np.ndarray | None) -> np.ndarray | None:
    """RootSIFT：L1 归一化后开方，配合 L2 距离显著提升反光/模糊/斜视角召回率。"""
    if desc is None or len(desc) == 0:
        return desc
    out = desc.astype(np.float32)
    out /= out.sum(axis=1, keepdims=True) + 1e-7
    return np.sqrt(out)


def _warp_tilt(gray: np.ndarray, sx: float, sy: float, shear_x: float) -> tuple[np.ndarray, np.ndarray]:
    """对灰度图施加模拟倾斜的仿射变换，返回 (变换后图像, 2x3 仿射矩阵 M: 原图 -> 变换图)。"""
    h, w = gray.shape[:2]
    if sx == 1.0 and sy == 1.0 and shear_x == 0.0:
        return gray, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    # 先按压缩轴做轻微高斯模糊，避免混叠伪影（ASIFT 标准步骤）
    sig_x = 0.8 * np.sqrt(max(0.0, (1.0 / (sx * sx)) - 1.0)) if sx < 1.0 else 0.0
    sig_y = 0.8 * np.sqrt(max(0.0, (1.0 / (sy * sy)) - 1.0)) if sy < 1.0 else 0.0
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(sig_x, 0.01), sigmaY=max(sig_y, 0.01))

    A = np.array([[sx, shear_x], [0.0, sy]], dtype=np.float64)
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    warped_c = corners @ A.T
    min_xy = warped_c.min(axis=0)
    max_xy = warped_c.max(axis=0)
    out_w = max(32, int(np.ceil(max_xy[0] - min_xy[0])))
    out_h = max(32, int(np.ceil(max_xy[1] - min_xy[1])))
    M = np.array(
        [
            [A[0, 0], A[0, 1], -min_xy[0]],
            [A[1, 0], A[1, 1], -min_xy[1]],
        ],
        dtype=np.float64,
    )
    warped = cv2.warpAffine(blurred, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return warped, M


@dataclass
class SpotTemplate:
    spot_id: str
    name: str
    min_inliers: int
    width: int
    height: int
    contour_px: np.ndarray  # shape (N, 1, 2), float32 in original resized template pixel coords
    keypoints_xy: np.ndarray  # shape (K, 2), float32 mapped back to original resized template pixel coords
    descriptors: np.ndarray  # RootSIFT float32
    is_primary: bool


class SpotMatcher:
    """基于 RootSIFT + 轻量 ASIFT 倾斜视图 + MAGSAC/RANSAC 的多景点识别与轮廓投影。"""

    def __init__(self, base_dir: str, ref_max_side: int = 1024, query_max_side: int = 800) -> None:
        self.base_dir = base_dir
        self.ref_max_side = ref_max_side
        self.query_max_side = query_max_side
        self.sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.03)
        self.sift_fast = cv2.SIFT_create(nfeatures=900, contrastThreshold=0.04)
        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self.homography_method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        self.templates: list[SpotTemplate] = []
        self.reload()

    def reload(self) -> int:
        config_path = os.path.join(self.base_dir, "spots.json")
        with open(config_path, "r", encoding="utf-8") as f:
            raw_spots = json.load(f)

        loaded: list[SpotTemplate] = []
        for item in raw_spots:
            spot_id = str(item["id"])
            name = str(item.get("name", spot_id))
            min_inliers = int(item.get("min_inliers", 10))
            contour_norm = item.get("contour") or DEFAULT_CONTOUR

            # 支持单个 image 或多角度 images 列表
            images = item.get("images") or [item["image"]]
            for rel_path in images:
                img_path = os.path.join(self.base_dir, rel_path)
                bgr = cv2.imread(img_path)
                if bgr is None:
                    raise FileNotFoundError(f"Marker image not found or unreadable: {img_path}")
                bgr = _resize_max(bgr, self.ref_max_side)
                h, w = bgr.shape[:2]
                gray = _to_gray_enhanced(bgr, self.clahe)
                contour_px = np.array(
                    [[[pt[0] * w, pt[1] * h]] for pt in contour_norm],
                    dtype=np.float32,
                )

                for idx, (sx, sy, shear_x) in enumerate(TILT_VARIANTS):
                    warped, M = _warp_tilt(gray, sx, sy, shear_x)
                    kps, desc = self.sift.detectAndCompute(warped, None)
                    desc = _to_rootsift(desc)
                    if desc is None or len(kps) < min_inliers:
                        if idx == 0:
                            raise ValueError(f"Not enough features in marker {rel_path} ({len(kps) if kps else 0})")
                        continue

                    # 将变换图的关键点坐标映射回原图坐标系，后续单应矩阵直接对齐原图 contour
                    M_inv = cv2.invertAffineTransform(M)
                    pts = np.array([kp.pt for kp in kps], dtype=np.float64)
                    ones = np.ones((len(pts), 1), dtype=np.float64)
                    orig_pts = (np.hstack([pts, ones]) @ M_inv.T).astype(np.float32)

                    loaded.append(
                        SpotTemplate(
                            spot_id=spot_id,
                            name=name,
                            min_inliers=min_inliers,
                            width=w,
                            height=h,
                            contour_px=contour_px,
                            keypoints_xy=orig_pts,
                            descriptors=desc,
                            is_primary=(idx == 0),
                        )
                    )

        # 正面原图模板排在前面，优先匹配早退
        loaded.sort(key=lambda t: (0 if t.is_primary else 1))
        self.templates = loaded
        return len(loaded)

    def list_spots(self) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for tpl in self.templates:
            if not tpl.is_primary:
                continue
            if tpl.spot_id not in seen:
                seen[tpl.spot_id] = {
                    "id": tpl.spot_id,
                    "name": tpl.name,
                    "views": 1,
                }
            else:
                seen[tpl.spot_id]["views"] += 1
        return list(seen.values())

    def recognize_bytes(self, image_bytes: bytes, fast: bool = False) -> dict[str, Any]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"matched": False, "reason": "invalid_image"}
        return self.recognize(bgr, fast=fast)

    def _match_template(
        self,
        tpl: SpotTemplate,
        q_kps_xy: np.ndarray,
        q_desc: np.ndarray,
        qw: int,
        qh: int,
        fast: bool = False,
    ) -> tuple[int, dict[str, Any] | None]:
        matches = self.bf.knnMatch(tpl.descriptors, q_desc, k=2)
        good: list[cv2.DMatch] = []
        ratio = 0.82 if fast else 0.8
        for pair in matches:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < ratio * n.distance:
                good.append(m)

        need = 4 if fast else max(4, tpl.min_inliers)
        if len(good) < need:
            return len(good), None

        src_pts = np.array([tpl.keypoints_xy[m.queryIdx] for m in good], dtype=np.float32).reshape(-1, 1, 2)
        dst_pts = np.array([q_kps_xy[m.trainIdx] for m in good], dtype=np.float32).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src_pts, dst_pts, self.homography_method, 6.5, maxIters=2000, confidence=0.995)
        if H is None or mask is None:
            return 0, None

        inliers = int(mask.ravel().sum())
        min_inliers = max(6, tpl.min_inliers - 3) if fast else max(8, tpl.min_inliers - 2)
        if inliers < min_inliers:
            return inliers, None

        # 校验投影后的外接四边形是否凸且面积合理，排除扭曲误匹配
        ref_corners = np.float32(
            [[[0, 0]], [[tpl.width, 0]], [[tpl.width, tpl.height]], [[0, tpl.height]]]
        )
        proj_corners = cv2.perspectiveTransform(ref_corners, H)
        if not np.all(np.isfinite(proj_corners)):
            return inliers, None
        if not cv2.isContourConvex(proj_corners.astype(np.float32)):
            return inliers, None

        q_area = float(qw * qh)
        area = abs(cv2.contourArea(proj_corners))
        if area < q_area * 0.01 or area > q_area * 25.0:
            return inliers, None

        proj_contour = cv2.perspectiveTransform(tpl.contour_px, H).reshape(-1, 2)
        norm_contour = [[round(float(x / qw), 4), round(float(y / qh), 4)] for x, y in proj_contour]
        norm_corners = [
            [round(float(x / qw), 4), round(float(y / qh), 4)]
            for x, y in proj_corners.reshape(-1, 2)
        ]

        return inliers, {
            "matched": True,
            "spotId": tpl.spot_id,
            "spotName": tpl.name,
            "score": inliers,
            "confidence": round(min(1.0, inliers / 45.0), 3),
            "contour": norm_contour,
            "corners": norm_corners,
        }

    def recognize(self, bgr: np.ndarray, fast: bool = False) -> dict[str, Any]:
        query = _resize_max(bgr, 480 if fast else self.query_max_side)
        qh, qw = query.shape[:2]
        gray = _to_gray_enhanced(query, self.clahe)
        detector = self.sift_fast if fast else self.sift
        q_kps, q_desc = detector.detectAndCompute(gray, None)
        q_desc = _to_rootsift(q_desc)
        min_kps = 6 if fast else 8
        if q_desc is None or len(q_kps) < min_kps:
            return {"matched": False, "reason": "low_texture", "score": 0}
        q_kps_xy = np.array([kp.pt for kp in q_kps], dtype=np.float32)

        best: dict[str, Any] | None = None
        best_inliers = 0
        primary_matched = False

        for tpl in self.templates:
            # 正面原图已可靠命中时跳过倾斜模板，保持低延迟
            if not tpl.is_primary and primary_matched:
                break
            # 追踪帧优先正面模板；正面没命中再试倾斜视角
            if fast and best is not None and not tpl.is_primary and best_inliers >= 10:
                break

            inliers, hit = self._match_template(tpl, q_kps_xy, q_desc, qw, qh, fast=fast)
            if inliers > best_inliers:
                best_inliers = inliers
            if hit is not None and (best is None or hit["score"] > best["score"]):
                best = hit
                primary_need = 8 if fast else max(tpl.min_inliers, 14)
                if tpl.is_primary and hit["score"] >= primary_need:
                    primary_matched = True
                elif not tpl.is_primary and hit["score"] >= tpl.min_inliers + (2 if fast else 6):
                    # 倾斜模板已高置信命中，提前结束
                    break

        if best is None:
            return {"matched": False, "score": best_inliers}
        return best
