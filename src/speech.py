"""Non-blocking Bangla Text-to-Speech (Sign-to-Speech) using macOS native Piya voice."""

from __future__ import annotations

import platform
import shutil
import subprocess
from typing import Iterable, Optional

from src.config import SPOKEN_BANGLA_MAP


class BanglaSpeaker:
    """Speaks recognized Bangla sign tokens asynchronously without blocking video FPS."""

    def __init__(self, voice: str = "Piya") -> None:
        self._is_macos = platform.system() == "Darwin"
        self._say_bin = shutil.which("say") if self._is_macos else None
        self._voice = voice
        self._proc: Optional[subprocess.Popen] = None

    @property
    def available(self) -> bool:
        """Return True if native speech synthesis binary is available."""
        return self._say_bin is not None

    @staticmethod
    def format_spoken_text(tokens: Iterable[str]) -> str:
        """Convert recognized Bangla digit/word tokens to natural spoken Bengali text."""
        words = [SPOKEN_BANGLA_MAP.get(tok, tok) for tok in tokens if tok]
        return " ".join(words).strip()

    def speak(self, tokens: Iterable[str], interrupt: bool = True) -> bool:
        """Speak tokens asynchronously; returns True if playback started."""
        if not self._say_bin:
            return False
        text = self.format_spoken_text(tokens)
        if not text:
            return False

        if self._proc is not None and self._proc.poll() is None:
            if not interrupt:
                return False
            self._proc.terminate()

        try:
            self._proc = subprocess.Popen(
                [self._say_bin, "-v", self._voice, text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except OSError:
            return False

    def stop(self) -> None:
        """Terminate any active speech subprocess on exit."""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
