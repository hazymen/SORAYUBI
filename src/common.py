"""プロジェクト共通ユーティリティ."""
import json
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | str | None = None) -> dict:
    """YAML設定ファイルを読み込む."""
    if path is None:
        path = ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: dict, path: Path | str):
    """辞書をJSONで保存 (numpy配列をリスト化)."""
    def _convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(v) for v in obj]
        return obj

    with open(path, "w", encoding="utf-8") as f:
        json.dump(_convert(data), f, indent=2, ensure_ascii=False)


def load_json(path: Path | str) -> dict:
    """JSONファイルを読み込む."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_physical_size(diagonal_inch: float, aspect_ratio: float) -> tuple[float, float]:
    """対角インチとアスペクト比から物理幅・高さ(m)を計算."""
    inch_to_m = 0.0254
    diag_m = diagonal_inch * inch_to_m
    ratio = aspect_ratio
    height = diag_m / np.sqrt(ratio**2 + 1)
    width = ratio * height
    return float(width), float(height)


def order_points(pts: np.ndarray) -> np.ndarray:
    """4点を左上、右上、右下、左下の順に整列.

    Args:
        pts: (4, 2) の座標配列.

    Returns:
        (4, 2) の整列済み配列.
    """
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect
