"""仮想平面モードの状態(キー調整済み距離)の保存と読込."""
from __future__ import annotations

import json
from pathlib import Path


def load_saved_distance_cm(path: Path | str, default_cm: float) -> float:
    """保存済みの仮想平面距離(cm)を読み込む.

    ファイルが存在しない・破損している・値が不正な場合はデフォルト値を返す.

    Args:
        path: 状態ファイルのパス.
        default_cm: 読込失敗時に返すデフォルト距離(cm).

    Returns:
        仮想平面までの距離(cm).
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        distance_cm = float(data["distance_cm"])
        if distance_cm > 0:
            return distance_cm
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return default_cm


def save_distance_cm(path: Path | str, distance_cm: float, touch: tuple[float, float] | None = None) -> None:
    """キーで調整した仮想平面距離(cm)を保存する.

    Args:
        path: 状態ファイルのパス.
        distance_cm: 保存する距離(cm). 正の値であること.
        touch: Zキー仮想平面較正のタッチ参照 (平面距離cm, 手幅px).
            None の場合はファイル内の既存の参照を保持する.
    """
    if distance_cm <= 0:
        raise ValueError("distance_cm must be positive")
    data = {"distance_cm": float(distance_cm)}
    ref = touch if touch is not None else load_touch_reference(path)
    if ref is not None:
        data["touch_distance_cm"] = float(ref[0])
        data["l_px_at_touch"] = float(ref[1])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_touch_reference(path: Path | str) -> tuple[float, float] | None:
    """Zキー仮想平面較正で記録したタッチ参照を読み込む.

    Returns:
        (タッチ較正時の平面距離cm, 手幅px). 未記録・破損・不正値の場合は None.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        touch_cm = float(data["touch_distance_cm"])
        l_px = float(data["l_px_at_touch"])
        if touch_cm > 0 and l_px > 0:
            return touch_cm, l_px
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def clear_touch_reference(path: Path | str) -> None:
    """状態ファイルからタッチ参照を削除する.

    カメラ切替時など、手幅ピクセル参照が新しい環境で無効になる場合に使用する.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return
    if not isinstance(data, dict) or ("touch_distance_cm" not in data and "l_px_at_touch" not in data):
        return
    data.pop("touch_distance_cm", None)
    data.pop("l_px_at_touch", None)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass
