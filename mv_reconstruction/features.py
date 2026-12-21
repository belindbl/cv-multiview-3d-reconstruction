from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Features:
    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray
    points: np.ndarray


def sift_extract(image: np.ndarray, max_features: int) -> Features:
    if image is None or image.size == 0:
        raise ValueError("SIFT input image is empty.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints, descriptors = sift.detectAndCompute(image, None)
    if descriptors is None or len(keypoints) == 0:
        raise ValueError("No SIFT descriptors found.")

    points = np.float32([kp.pt for kp in keypoints])
    return Features(tuple(keypoints), descriptors, points)


def _ratio_test_matches(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    ratio: float,
) -> list[cv2.DMatch]:
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    good: list[cv2.DMatch] = []

    for pair in knn:
        if len(pair) < 2:
            continue
        match, neighbor = pair
        if match.distance < ratio * neighbor.distance:
            good.append(match)

    return good


def match_features(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    ratio: float,
    mutual_check: bool = False,
) -> list[cv2.DMatch]:
    forward = _ratio_test_matches(descriptors_a, descriptors_b, ratio)
    if not mutual_check:
        return forward

    backward = _ratio_test_matches(descriptors_b, descriptors_a, ratio)
    reverse_pairs = {(match.trainIdx, match.queryIdx) for match in backward}
    return [match for match in forward if (match.queryIdx, match.trainIdx) in reverse_pairs]


def match_points(
    matches: list[cv2.DMatch],
    features_a: Features,
    features_b: Features,
) -> tuple[np.ndarray, np.ndarray]:
    points_a = np.float32([features_a.keypoints[m.queryIdx].pt for m in matches])
    points_b = np.float32([features_b.keypoints[m.trainIdx].pt for m in matches])
    return points_a, points_b
