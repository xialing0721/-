"""Screen capture of the VRChat window (or a monitor).

On Windows the VRChat window itself is captured with PrintWindow, so it works even when other windows
(a terminal, a browser) are on top of it; it only fails while VRChat is minimised. Elsewhere, or when
the window is not found, a monitor is captured with mss.
"""
from __future__ import annotations

import os
import sys

DEFAULT_WINDOW = os.environ.get("VRC_CAPTURE_WINDOW", "VRChat" if sys.platform == "win32" else "")


class WindowCapture:
    """PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT) of a top-level window, by exact title."""

    def __init__(self, title: str = "VRChat"):
        import ctypes
        from ctypes import wintypes
        self._c, self._w = ctypes, wintypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)     # real pixels, not 125%/150% scaled ones
        except Exception:
            pass
        self.u, self.g = ctypes.windll.user32, ctypes.windll.gdi32
        self.title = title
        self.hwnd = self.u.FindWindowW("UnityWndClass", title) or self.u.FindWindowW(None, title)
        if not self.hwnd:
            raise OSError(f"window {title!r} not found")

    def size(self) -> tuple[int, int]:
        r = self._w.RECT()
        self.u.GetClientRect(self.hwnd, self._c.byref(r))
        return r.right, r.bottom

    def is_foreground(self) -> bool:
        return self.u.GetForegroundWindow() == self.hwnd

    def grab_full(self):
        import numpy as np
        c, w_ = self._c, self._w
        if self.u.IsIconic(self.hwnd):
            raise OSError(f"window {self.title!r} is minimised")
        w, h = self.size()

        class BIH(c.Structure):
            _fields_ = [("biSize", w_.DWORD), ("biWidth", w_.LONG), ("biHeight", w_.LONG), ("biPlanes", w_.WORD),
                        ("biBitCount", w_.WORD), ("biCompression", w_.DWORD), ("biSizeImage", w_.DWORD),
                        ("biXPelsPerMeter", w_.LONG), ("biYPelsPerMeter", w_.LONG), ("biClrUsed", w_.DWORD),
                        ("biClrImportant", w_.DWORD)]

        hdc = self.u.GetDC(self.hwnd)
        mdc = self.g.CreateCompatibleDC(hdc)
        bmp = self.g.CreateCompatibleBitmap(hdc, w, h)
        old = self.g.SelectObject(mdc, bmp)
        try:
            self.u.PrintWindow(self.hwnd, mdc, 3)
            bi = BIH(c.sizeof(BIH), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
            buf = c.create_string_buffer(w * h * 4)
            self.g.GetDIBits(mdc, bmp, 0, h, buf, c.byref(bi), 0)
        finally:
            self.g.SelectObject(mdc, old)
            self.g.DeleteObject(bmp)
            self.g.DeleteDC(mdc)
            self.u.ReleaseDC(self.hwnd, hdc)
        return np.frombuffer(buf, np.uint8).reshape(h, w, 4)[:, :, 2::-1]   # BGRA -> RGB


class ScreenCapture:
    def __init__(self, monitor: int = 1, region: dict | None = None, max_width: int = 1280,
                 window: str | None = None):
        """window: capture this window title (default VRC_CAPTURE_WINDOW, "VRChat" on Windows; "" = monitor).
        region: {"left","top","width","height"} in screen pixels, used with mss when no window is captured."""
        self.max_width = max_width
        self.window = None
        self.source = ""
        title = DEFAULT_WINDOW if window is None else window
        if title and region is None:
            try:
                self.window = WindowCapture(title)
                self.source = f"窗口 {title}"
            except OSError:
                self.window = None
        if self.window is None:
            import mss
            self._sct = mss.mss()
            self.region = region or self._sct.monitors[monitor]
            self.source = f"屏幕 {monitor}"

    def grab(self):
        """Return an RGB numpy array, downscaled to max_width (OCR speed)."""
        import cv2
        import numpy as np
        if self.window is not None:
            img = self.window.grab_full()
        else:
            img = np.asarray(self._sct.grab(self.region))[:, :, :3][:, :, ::-1]   # BGRA -> RGB
        h, w = img.shape[:2]
        if w > self.max_width:
            s = self.max_width / w
            img = cv2.resize(img, (self.max_width, int(h * s)), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img)
