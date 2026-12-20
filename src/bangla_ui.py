"""Unicode-capable Bangla HUD renderer using native macOS CoreText (with Pillow fallback)."""

from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import BANGLA_FONT_CANDIDATES

try:
    from AppKit import (
        NSAttributedString,
        NSBitmapImageRep,
        NSColor,
        NSDeviceRGBColorSpace,
        NSFont,
        NSFontAttributeName,
        NSForegroundColorAttributeName,
        NSGraphicsContext,
        NSMakeRect,
    )
    _HAS_APPKIT = True
except Exception:
    _HAS_APPKIT = False


def find_bangla_font() -> Optional[str]:
    """Return path to the first available Bangla-supporting TrueType/TTC font."""
    for candidate in BANGLA_FONT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


class BanglaHUD:
    """Renders properly shaped Bangla Unicode overlays, confidence meters, and sentence bars."""

    def __init__(self) -> None:
        self._text_cache: OrderedDict[tuple[str, int, tuple[int, int, int]], tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._max_cache = 128

        if _HAS_APPKIT:
            self._ns_fonts = {
                "lg": NSFont.fontWithName_size_("KohinoorBangla-Semibold", 36)
                or NSFont.fontWithName_size_("KohinoorBangla-Regular", 36)
                or NSFont.systemFontOfSize_(36),
                "md": NSFont.fontWithName_size_("KohinoorBangla-Medium", 24)
                or NSFont.fontWithName_size_("KohinoorBangla-Regular", 24)
                or NSFont.systemFontOfSize_(24),
                "sm": NSFont.fontWithName_size_("KohinoorBangla-Regular", 18)
                or NSFont.systemFontOfSize_(18),
            }
        else:
            font_path = find_bangla_font()
            if font_path:
                self._pil_fonts = {
                    "lg": ImageFont.truetype(font_path, 36),
                    "md": ImageFont.truetype(font_path, 24),
                    "sm": ImageFont.truetype(font_path, 18),
                }
            else:
                default = ImageFont.load_default()
                self._pil_fonts = {"lg": default, "md": default, "sm": default}

    @staticmethod
    def _blend_rect(
        frame: np.ndarray,
        pt1: tuple[int, int],
        pt2: tuple[int, int],
        color: tuple[int, int, int] = (18, 24, 38),
        alpha: float = 0.72,
    ) -> None:
        x1, y1 = max(0, pt1[0]), max(0, pt1[1])
        x2, y2 = min(frame.shape[1], pt2[0]), min(frame.shape[0], pt2[1])
        if x2 <= x1 or y2 <= y1:
            return
        roi = frame[y1:y2, x1:x2]
        overlay = np.full_like(roi, color, dtype=np.uint8)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)

    def _rasterize_text(
        self,
        text: str,
        size_key: str,
        rgb_color: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rasterize shaped Unicode text to (bgr_uint8, alpha_float_3ch) with LRU caching."""
        size_id = {"lg": 36, "md": 24, "sm": 18}[size_key]
        cache_key = (text, size_id, rgb_color)
        if cache_key in self._text_cache:
            self._text_cache.move_to_end(cache_key)
            return self._text_cache[cache_key]

        if _HAS_APPKIT:
            r, g, b = rgb_color
            ns_color = NSColor.colorWithRed_green_blue_alpha_(r / 255.0, g / 255.0, b / 255.0, 1.0)
            attrs = {
                NSFontAttributeName: self._ns_fonts[size_key],
                NSForegroundColorAttributeName: ns_color,
            }
            attr_str = NSAttributedString.alloc().initWithString_attributes_(text, attrs)
            sz = attr_str.size()
            w = max(2, int(math.ceil(sz.width)) + 6)
            h = max(2, int(math.ceil(sz.height)) + 6)

            rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
                None, w, h, 8, 4, True, False, NSDeviceRGBColorSpace, w * 4, 32
            )
            ctx = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.setCurrentContext_(ctx)
            attr_str.drawInRect_(NSMakeRect(2, 2, w - 4, h - 4))
            ctx.flushGraphics()
            NSGraphicsContext.restoreGraphicsState()

            rgba = np.frombuffer(rep.bitmapData(), dtype=np.uint8).reshape((h, w, 4)).copy()
        else:
            font = self._pil_fonts[size_key]
            dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
            bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
            w = max(2, bbox[2] - bbox[0] + 8)
            h = max(2, bbox[3] - bbox[1] + 8)
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(img).text((2 - bbox[0], 2 - bbox[1]), text, font=font, fill=(*rgb_color, 255))
            rgba = np.array(img, dtype=np.uint8)

        bgr = rgba[:, :, :3][:, :, ::-1].astype(np.float32)
        alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0

        if len(self._text_cache) >= self._max_cache:
            self._text_cache.popitem(last=False)
        self._text_cache[cache_key] = (bgr, alpha)
        return bgr, alpha

    def _draw_text(
        self,
        frame: np.ndarray,
        pos: tuple[int, int],
        text: str,
        size_key: str = "md",
        color: tuple[int, int, int] = (248, 250, 252),
    ) -> None:
        """Alpha-composite shaped text onto a BGR OpenCV frame in-place."""
        if not text:
            return
        bgr, alpha = self._rasterize_text(text, size_key, color)
        fh, fw = frame.shape[:2]
        x, y = pos
        th, tw = bgr.shape[:2]

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + tw), min(fh, y + th)
        if x2 <= x1 or y2 <= y1:
            return

        sx1, sy1 = x1 - x, y1 - y
        sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)

        roi = frame[y1:y2, x1:x2].astype(np.float32)
        a_crop = alpha[sy1:sy2, sx1:sx2]
        t_crop = bgr[sy1:sy2, sx1:sx2]
        blended = t_crop * a_crop + roi * (1.0 - a_crop)
        frame[y1:y2, x1:x2] = blended.astype(np.uint8)

    def _draw_text_right(
        self,
        frame: np.ndarray,
        right_x: int,
        y: int,
        text: str,
        size_key: str = "sm",
        color: tuple[int, int, int] = (248, 250, 252),
    ) -> int:
        """Right-align shaped text ending at right_x and return left x position."""
        if not text:
            return right_x
        bgr, _ = self._rasterize_text(text, size_key, color)
        tw = bgr.shape[1]
        x = max(8, right_x - tw)
        self._draw_text(frame, (x, y), text, size_key, color)
        return x

    def draw_hand_badge(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
        label_text: str,
        confident: bool = True,
    ) -> None:
        """Draw a compact Bangla label badge above a tracked hand bounding box."""
        if not label_text:
            return
        x1, y1, _, _ = bbox
        text_color = (74, 222, 128) if confident else (251, 191, 36)
        bgr, _ = self._rasterize_text(label_text, "sm", text_color)
        th, tw = bgr.shape[:2]
        by1 = max(116, y1 - th - 10)
        bx1 = max(8, x1)
        self._blend_rect(frame, (bx1, by1), (bx1 + tw + 14, by1 + th + 6), (15, 23, 42), 0.82)
        self._draw_text(frame, (bx1 + 7, by1 + 3), label_text, "sm", text_color)

    def draw_prediction_hud(
        self,
        frame: np.ndarray,
        predicted_bangla: str,
        confidence: float,
        top3: list[tuple[str, float]],
        sentence_tokens: list[str],
        hold_progress: float,
        fps: float,
        hand_detected: bool,
        status_note: str = "",
        camera_blank: bool = False,
        camera_index: int = 0,
        auto_speak: bool = False,
        toast_message: str = "",
    ) -> np.ndarray:
        """Overlay clean Bangla prediction HUD, confidence bar, and sentence builder."""
        h, w = frame.shape[:2]

        self._blend_rect(frame, (0, 0), (w, 112), (15, 23, 42), 0.78)
        self._blend_rect(frame, (w - 320, 122), (w - 16, 294), (15, 23, 42), 0.72)
        self._blend_rect(frame, (0, h - 108), (w, h), (15, 23, 42), 0.82)

        # Confidence meter
        bar_x, bar_y, bar_w, bar_h = 24, 84, 320, 12
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (51, 65, 85), -1)
        fill_w = int(bar_w * max(0.0, min(1.0, confidence)))
        bar_color = (74, 222, 128) if confidence >= 0.70 else (56, 189, 248)
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)

        if hold_progress > 0.02:
            hp_w = int(280 * min(1.0, hold_progress))
            cv2.rectangle(frame, (24, h - 118), (304, h - 112), (51, 65, 85), -1)
            cv2.rectangle(frame, (24, h - 118), (24 + hp_w, h - 112), (250, 204, 21), -1)

        if camera_blank:
            self._blend_rect(frame, (120, h // 2 - 48), (w - 120, h // 2 + 48), (30, 41, 59), 0.88)
            self._draw_text(
                frame,
                (148, h // 2 - 30),
                f"Camera #{camera_index} blank/black! Press [V] to switch camera",
                "md",
                (251, 191, 36),
            )
            self._draw_text(
                frame,
                (148, h // 2 + 6),
                "(MAC: Check System Settings -> Privacy -> Camera if all cameras stay black)",
                "sm",
                (203, 213, 225),
            )

        if hand_detected and predicted_bangla:
            self._draw_text(frame, (24, 14), f"শনাক্ত (Sign): {predicted_bangla}", "lg", (248, 250, 252))
            self._draw_text(frame, (360, 74), f"Confidence: {confidence * 100:.1f}%", "sm", (148, 163, 184))
        else:
            self._draw_text(
                frame,
                (24, 18),
                "হাত ক্যামেরার সামনে আনুন (Show hand to camera)",
                "md",
                (251, 191, 36),
            )

        fps_x = self._draw_text_right(frame, w - 20, 14, f"FPS: {fps:.1f}", "md", (74, 222, 128))
        speak_color = (74, 222, 128) if auto_speak else (148, 163, 184)
        self._draw_text_right(
            frame,
            fps_x - 20,
            18,
            f"Voice: {'AUTO' if auto_speak else 'MANUAL'}",
            "sm",
            speak_color,
        )
        if status_note:
            self._draw_text_right(frame, w - 20, 56, status_note, "sm", (148, 163, 184))

        if toast_message:
            self._blend_rect(frame, (w - 340, h - 152), (w - 16, h - 114), (15, 23, 42), 0.86)
            self._draw_text(frame, (w - 324, h - 146), toast_message, "sm", (74, 222, 128))

        self._draw_text(frame, (w - 304, 130), "Top-3 Predictions", "sm", (56, 189, 248))
        for i, (lbl, prob) in enumerate(top3[:3]):
            self._draw_text(
                frame,
                (w - 304, 164 + i * 38),
                f"{i + 1}. {lbl}  ({prob * 100:.0f}%)",
                "sm",
                (241, 245, 249) if i == 0 else (148, 163, 184),
            )

        if sentence_tokens:
            visible_tokens = sentence_tokens[-14:]
            prefix = "… " if len(sentence_tokens) > 14 else ""
            sentence_str = prefix + " ".join(visible_tokens)
        else:
            sentence_str = "(হাত স্থির রাখুন বা SPACE চাপুন — Hold sign or press SPACE)"
        self._draw_text(frame, (24, h - 96), f"বাক্য / শব্দ (Output):  {sentence_str}", "md", (248, 250, 252))
        self._draw_text(
            frame,
            (24, h - 42),
            f"[SPACE] Add  [S] Speak  [A] Auto  [P] Snap  [B] Undo  [C] Clear  [G] Guide  [V] Cam(#{camera_index})  [Q] Quit",
            "sm",
            (148, 163, 184),
        )
        return frame

    def draw_collector_hud(
        self,
        frame: np.ndarray,
        class_bangla: str,
        class_guide: str,
        sample_count: int,
        target_count: int,
        is_recording: bool,
        hand_detected: bool,
        camera_index: int = 0,
    ) -> np.ndarray:
        """Render HUD for interactive webcam data collection."""
        h, w = frame.shape[:2]
        self._blend_rect(frame, (0, 0), (w, 128), (15, 23, 42), 0.80)
        self._blend_rect(frame, (0, h - 64), (w, h), (15, 23, 42), 0.80)

        status_txt = "RECORDING..." if is_recording else "PAUSED (Press R to Record)"
        status_color = (74, 222, 128) if is_recording else (250, 204, 21)

        self._draw_text(frame, (24, 12), f"Class: {class_bangla}", "lg", (248, 250, 252))
        self._draw_text(frame, (24, 62), f"Pose: {class_guide}", "sm", (203, 213, 225))
        self._draw_text(
            frame,
            (24, 92),
            f"Samples Collected: {sample_count} / {target_count}",
            "sm",
            (56, 189, 248),
        )
        self._draw_text(frame, (w - 350, 20), status_txt, "md", status_color)
        if not hand_detected:
            self._draw_text(frame, (w - 350, 62), "No hand detected", "sm", (248, 113, 113))

        self._draw_text(
            frame,
            (24, h - 44),
            f"[R] Record/Pause   [N] Next   [P] Prev   [V] Switch Cam (#{camera_index})   [Q] Save & Exit",
            "sm",
            (148, 163, 184),
        )
        return frame
