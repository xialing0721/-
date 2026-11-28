"""Screen capture of the VRChat window (or a monitor) with mss."""
from __future__ import annotations


class ScreenCapture:
    def __init__(self, monitor: int = 1, region: dict | None = None, max_width: int = 1280):
        """region: {"left","top","width","height"} in screen pixels, e.g. the VRChat window."""
        import mss
        self._sct = mss.mss()
        self.region = region or self._sct.monitors[monitor]
        self.max_width = max_width

    def grab(self):
        """Return an RGB numpy array, downscaled to max_width (OCR speed)."""
        import cv2
        import numpy as np
        img = np.asarray(self._sct.grab(self.region))[:, :, :3][:, :, ::-1]   # BGRA -> RGB
        h, w = img.shape[:2]
        if w > self.max_width:
            s = self.max_width / w
            img = cv2.resize(img, (self.max_width, int(h * s)), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img)
