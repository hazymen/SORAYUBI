"""手動4隅指定UI(フォールバック)."""
from __future__ import annotations

import cv2
import numpy as np

from src.common import order_points


class ManualCalibrator:
    """マウスクリックで4隅を指定し、Enterで確定する."""

    WINDOW = "Manual Calibration - click 4 corners (TL, TR, BR, BL)"

    def __init__(self):
        self.corners: list[tuple[int, int]] = []
        self._done = False

    def _mouse_callback(self, event: int, x: int, y: int, flags: int, param):
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN and len(self.corners) < 4:
            self.corners.append((x, y))

    def run(self, frame: np.ndarray) -> np.ndarray | None:
        """UIを表示し、4隅を取得.

        Returns:
            (4, 2) の整列済み4隅。キャンセル時は None.
        """
        self.corners = []
        self._done = False
        cv2.namedWindow(self.WINDOW)
        cv2.setMouseCallback(self.WINDOW, self._mouse_callback)
        temp = frame.copy()
        while True:
            disp = temp.copy()
            for i, (x, y) in enumerate(self.corners):
                cv2.circle(disp, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(disp, str(i + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if len(self.corners) == 4:
                pts = np.array(self.corners, np.int32).reshape((-1, 1, 2))
                cv2.polylines(disp, [pts], True, (0, 255, 0), 2)
                cv2.putText(disp, "Press ENTER to confirm, 'c' to clear, ESC to cancel",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            else:
                cv2.putText(disp, f"Click corner {len(self.corners)+1}/4",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow(self.WINDOW, disp)
            key = cv2.waitKey(30) & 0xFF
            if key == 13 and len(self.corners) == 4:  # Enter
                break
            if key == 27:  # ESC
                self.corners = []
                break
            if key == ord("c"):
                self.corners = []
                temp = frame.copy()

        cv2.destroyWindow(self.WINDOW)
        if len(self.corners) == 4:
            return order_points(np.array(self.corners, dtype=np.float32))
        return None
