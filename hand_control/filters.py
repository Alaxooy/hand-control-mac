"""Smoothing filters for low-latency, jitter-free hand tracking."""

from __future__ import annotations

import math
from typing import Optional, Tuple


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


def _exp_smooth(alpha: float, value: float, prev: float) -> float:
    return alpha * value + (1.0 - alpha) * prev


class OneEuroFilter:
    """Adaptive One-Euro low-pass filter (Casiez et al., CHI 2012).

    Reduces jitter during slow/stationary hand poses while keeping lag
    minimal during fast cursor movements.
    """

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, timestamp: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = value
            self._t_prev = timestamp
            self._dx_prev = 0.0
            return value

        dt = timestamp - self._t_prev
        if dt <= 1e-6:
            return self._x_prev

        dx = (value - self._x_prev) / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = _exp_smooth(a_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = _exp_smooth(a, value, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp
        return x_hat


class PointFilter2D:
    """2D cursor smoother combining One-Euro filtering and a deadzone."""

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
        deadzone_px: float = 2.0,
    ) -> None:
        self.fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.deadzone_px = float(deadzone_px)
        self._last_output: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()
        self._last_output = None

    def filter(self, x: float, y: float, timestamp: float) -> Tuple[float, float]:
        sx = self.fx.filter(x, timestamp)
        sy = self.fy.filter(y, timestamp)
        if self._last_output is not None and self.deadzone_px > 0:
            dx = sx - self._last_output[0]
            dy = sy - self._last_output[1]
            if math.hypot(dx, dy) < self.deadzone_px:
                return self._last_output
        self._last_output = (sx, sy)
        return self._last_output
