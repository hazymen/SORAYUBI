"""環境構築の検証スクリプト."""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

results = []


def check(name, fn):
    try:
        msg = fn()
        results.append((name, "OK", msg))
    except Exception as e:
        results.append((name, "NG", f"{type(e).__name__}: {e}"))


def check_python():
    return f"{sys.version.split()[0]} ({sys.executable})"


def check_numpy():
    import numpy
    return f"numpy {numpy.__version__}"


def check_yaml():
    import yaml
    return f"PyYAML {yaml.__version__}"


def check_cv2():
    import cv2
    return f"opencv {cv2.__version__}"


def check_mediapipe():
    import mediapipe as mp
    return f"mediapipe {mp.__version__}"


def check_model():
    p = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
    if not p.exists():
        raise FileNotFoundError(str(p))
    kb = p.stat().st_size / 1024
    return f"{p.name} ({kb:.0f} KB)"


def check_handlandmarker():
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    with vision.HandLandmarker.create_from_options(opts) as lm:
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((480, 640, 3), np.uint8))
        r = lm.detect_for_video(img, 0)
        return f"初期化+推論OK (手検出数={len(r.hand_landmarks)}, 黒画像のため0が正常)"


def check_camera():
    import cv2
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("cv2.VideoCapture(0) を開けませんでした")
    ok, frame = cap.read()
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    n = 0
    import time
    t0 = time.perf_counter()
    while n < 30:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
    fps = n / (time.perf_counter() - t0) if n else 0.0
    cap.release()
    if not ok and n == 0:
        raise RuntimeError("フレームを取得できませんでした")
    return f"カメラOK {int(w)}x{int(h)}, 連続取得{n}枚, {fps:.1f}fps"


def check_geometry():
    import cv2
    import numpy as np
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float32)
    op = np.array([[0, 0, 0], [0.2, 0, 0], [0.2, 0.15, 0], [0, 0.15, 0]], np.float32)
    rvec_true = np.array([0.1, -0.2, 0.05], np.float32)
    tvec_true = np.array([0.0, -0.1, 0.5], np.float32)
    proj, _ = cv2.projectPoints(op, rvec_true, tvec_true, K, None)
    ip = proj.reshape(-1, 2).astype(np.float32)
    ok, rvec, tvec = cv2.solvePnP(op, ip, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP 失敗")
    proj2, _ = cv2.projectPoints(op, rvec, tvec, K, None)
    err = float(np.linalg.norm(proj2.reshape(-1, 2) - ip, axis=1).max())
    if err > 0.05:
        raise RuntimeError(f"PnP再投影誤差が大きすぎます: {err:.3f}px")
    return f"投影→PnP復元のラウンドトリップ誤差 {err:.4f}px (<0.05pxで合格)"


check("Python (venv)", check_python)
check("numpy", check_numpy)
check("PyYAML", check_yaml)
check("OpenCV", check_cv2)
check("MediaPipe", check_mediapipe)
check("モデルファイル", check_model)
check("HandLandmarker", check_handlandmarker)
check("幾何API (solvePnP/projectPoints)", check_geometry)
check("Webカメラ (ID=0)", check_camera)

print()
print("=" * 64)
for name, status, msg in results:
    print(f"[{status}] {name}: {msg}")
print("=" * 64)
n_ok = sum(1 for _, s, _ in results if s == "OK")
print(f"結果: {n_ok}/{len(results)} 項目 OK")
