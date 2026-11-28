"""Calibration helper — run on the PC with VRChat open:

    python -m vrc_ai.vision.calibrate                 # grab the screen once
    python -m vrc_ai.vision.calibrate --image shot.png

Prints every detected nameplate with bearing / distance and writes calibrate_out.png with boxes drawn.
Stand exactly 1 m from a friend and read off the plate height -> set VRC_NAMEPLATE_PX_1M.
"""
from __future__ import annotations

import argparse

from ..config import Config
from .nameplates import NameplateConfig, nameplates_to_entities


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="use a saved screenshot instead of grabbing the screen")
    ap.add_argument("--out", default="calibrate_out.png")
    args = ap.parse_args()

    import cv2
    import numpy as np

    from .ocr import RapidOcrBackend
    if args.image:
        img = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    else:
        from .screen import ScreenCapture
        img = ScreenCapture(monitor=Config().capture_monitor).grab()
    cfg_env = Config()
    cfg = NameplateConfig(hfov_deg=cfg_env.hfov_deg, ref_height_px_at_1m=cfg_env.nameplate_px_at_1m,
                          self_name=cfg_env.self_name, min_score=0.5)
    h, w = img.shape[:2]
    boxes = RapidOcrBackend().read(img)
    ents = {e["name"]: e for e in nameplates_to_entities(boxes, w, h, cfg)}
    out = np.ascontiguousarray(img[:, :, ::-1])
    print(f"image {w}x{h}, {len(boxes)} text boxes")
    for b in boxes:
        from .nameplates import clean_name
        e = ents.get(clean_name(b.text))
        color = (0, 255, 0) if e else (0, 0, 255)
        cv2.rectangle(out, (int(b.x0), int(b.y0)), (int(b.x1), int(b.y1)), color, 2)
        tag = f"{e['bearing']:+.0f}deg {e['distance']:.1f}m" if e else "ignored"
        print(f"  {b.text!r:30} h={b.h:5.1f}px score={b.score:.2f}  -> {tag}")
        cv2.putText(out, tag, (int(b.x0), int(b.y1) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.imwrite(args.out, out)
    print(f"wrote {args.out}  (green = treated as player, red = ignored)")


if __name__ == "__main__":
    main()
