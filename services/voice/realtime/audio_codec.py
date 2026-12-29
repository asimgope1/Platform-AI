"""Streaming PCM16 (mono, little-endian) resampler for telephony ↔ realtime audio.

Preserves fractional sample phase and the last sample across frame boundaries
so there are no clicks or discontinuities between consecutive 20 ms frames.
"""

from __future__ import annotations

import array
from dataclasses import dataclass


@dataclass
class PCM16Resampler:
    """Stateful linear-interpolation resampler for signed 16-bit mono PCM."""

    src_rate: int
    dst_rate: int
    _prev_sample: int = 0
    _has_prev: bool = False
    _phase: float = 0.0

    def reset(self) -> None:
        self._prev_sample = 0
        self._has_prev = False
        self._phase = 0.0

    def resample(self, pcm_bytes: bytes) -> bytes:
        if not pcm_bytes:
            return b""
        if len(pcm_bytes) % 2 != 0:
            raise ValueError("PCM16 frame byte length must be even")
        if self.src_rate == self.dst_rate:
            return pcm_bytes

        samples = array.array("h")
        samples.frombytes(pcm_bytes)
        if not samples:
            return b""

        step = self.src_rate / self.dst_rate
        out = array.array("h")
        n = len(samples)

        if self._has_prev:
            pos = self._phase
        else:
            pos = 0.0

        while pos < n - 1e-9:
            idx = int(pos)
            frac = pos - idx
            if idx == 0 and self._has_prev:
                s0 = self._prev_sample
                s1 = samples[0]
            else:
                s0 = samples[idx]
                s1 = samples[idx + 1] if (idx + 1) < n else samples[idx]
            val = int(round(s0 + (s1 - s0) * frac))
            if val > 32767:
                val = 32767
            elif val < -32768:
                val = -32768
            out.append(val)
            pos += step

        self._phase = pos - n
        self._prev_sample = samples[-1]
        self._has_prev = True
        return out.tobytes()
