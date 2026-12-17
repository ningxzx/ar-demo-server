from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


DEFAULT_CONTOUR = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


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


@dataclass
class SpotTemplate:
    spot_id: str
    name: str
    min_inliers: int
    width: int
    height: int
    contour_px: np.ndarray  # shape (N, 1, 2), float32 in template pixel coords
    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray


class SpotMatcher:
    """基于 SIFT + RANSAC 单应矩阵的多景点识别与轮廓投影。"""

    def __init__(self, base_dir: str, ref_max_side: int = 960, query_max_side: int = 640) -> None:
        self.base_dir = base_dir
        self.ref_max_side = ref_max_side
        self.query_max_side = query_max_side
        self.sift = cv2.SIFT_create(nfeatures=1500)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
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
            min_inliers = int(item.get("min_inliers", 18))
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
                kps, desc = self.sift.detectAndCompute(gray, None)
                if desc is None or len(kps) < min_inliers:
                    raise ValueError(f"Not enough features in marker {rel_path} ({len(kps) if kps else 0})")

                contour_px = np.array(
                    [[[pt[0] * w, pt[1] * h]] for pt in contour_norm],
                    dtype=np.float32,
                )
                loaded.append(
                    SpotTemplate(
                        spot_id=spot_id,
                        name=name,
                        min_inliers=min_inliers,
                        width=w,
                        height=h,
                        contour_px=contour_px,
                        keypoints=kps,
                        descriptors=desc,
                    )
                )
        self.templates = loaded
        return len(loaded)

    def list_spots(self) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for tpl in self.templates:
            if tpl.spot_id not in seen:
                seen[tpl.spot_id] = {
                    "id": tpl.spot_id,
                    "name": tpl.name,
                    "views": 1,
                }
            else:
                seen[tpl.spot_id]["views"] += 1
        return list(seen.values())

    def recognize_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"matched": False, "reason": "invalid_image"}
        return self.recognize(bgr)

    def recognize(self, bgr: np.ndarray) -> dict[str, Any]:
        query = _resize_max(bgr, self.query_max_side)
        qh, qw = query.shape[:2]
        q_area = float(qw * qh)
        gray = _to_gray_enhanced(query, self.clahe)
        q_kps, q_desc = self.sift.detectAndCompute(gray, None)
        if q_desc is None or len(q_kps) < 12:
            return {"matched": False, "reason": "low_texture"}

        best: dict[str, Any] | None = None
        best_inliers = 0

        for tpl in self.templates:
            matches = self.bf.knnMatch(tpl.descriptors, q_desc, k=2)
            good: list[cv2.DMatch] = []
            for pair in matches:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < 0.72 * n.distance:
                    good.append(m)

            if len(good) < tpl.min_inliers:
                continue

            src_pts = np.float32([tpl.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([q_kps[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if H is None or mask is None:
                continue

            inliers = int(mask.ravel().sum())
            if inliers < tpl.min_inliers or inliers <= best_inliers:
                continue

            # 校验投影后的外接四边形是否凸且面积合理，排除扭曲误匹配
            ref_corners = np.float32(
                [[[0, 0]], [[tpl.width, 0]], [[tpl.width, tpl.height]], [[0, tpl.height]]]
            )
            proj_corners = cv2.perspectiveTransform(ref_corners, H)
            if not cv2.isContourConvex(proj_corners.astype(np.float32)):
                continue
            area = abs(cv2.contourArea(proj_corners))
            if area < q_area * 0.015 or area > q_area * 12.0:
                continue

            proj_contour = cv2.perspectiveTransform(tpl.contour_px, H).reshape(-1, 2)
            norm_contour = [[round(float(x / qw), 4), round(float(y / qh), 4)] for x, y in proj_contour]
            norm_corners = [
                [round(float(x / qw), 4), round(float(y / qh), 4)]
                for x, y in proj_corners.reshape(-1, 2)
            ]

            best_inliers = inliers
            best = {
                "matched": True,
                "spotId": tpl.spot_id,
                "spotName": tpl.name,
                "score": inliers,
                "confidence": round(min(1.0, inliers / 60.0), 3),
                "contour": norm_contour,
                "corners": norm_corners,
            }

        if best is None:
            return {"matched": False, "score": best_inliers}
        return best
