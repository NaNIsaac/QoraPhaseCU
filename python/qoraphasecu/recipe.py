"""Recipe stages with the names and defaults of QoraPhase.

A recipe flattens to a list of operation tuples for the C++ engine; ``repeat``,
``detwin`` and ``window`` expand in place there, as in the C++ API.
"""

from dataclasses import dataclass
from typing import Literal


def _op(kind, n=0, beta=0.0, threshold=0.0, sigma=0.0, method="max", axis=0):
    return (kind, n, beta, threshold, sigma, method, axis)


@dataclass(frozen=True)
class ER:
    """``x <- P_S P_M x``."""

    n: int

    def ops(self):
        return [_op("er", self.n)]


@dataclass(frozen=True)
class HIO:
    """``x <- P_M x`` inside the support, ``x - beta P_M x`` outside."""

    n: int
    beta: float = 0.9

    def ops(self):
        return [_op("hio", self.n, self.beta)]


@dataclass(frozen=True)
class RAAR:
    """``x <- (beta/2)(R_S R_M x + x) + (1 - beta) P_M x``."""

    n: int
    beta: float = 0.9

    def ops(self):
        return [_op("raar", self.n, self.beta)]


@dataclass(frozen=True)
class Shrinkwrap:
    """Threshold the Gaussian-blurred magnitude; ``method`` is ``"max"`` or ``"rms"``."""

    threshold: float = 0.3
    sigma: float = 1.0
    method: Literal["max", "rms"] = "max"

    def __post_init__(self):
        if self.method not in ("max", "rms"):
            raise ValueError(f"method must be 'max' or 'rms', got {self.method!r}")

    def ops(self):
        return [_op("shrinkwrap", threshold=self.threshold, sigma=self.sigma, method=self.method)]


class Recipe:
    """Ordered sequence of stages. Code order is execution order."""

    def __init__(self, *stages):
        self.stages = tuple(stages)

    def __len__(self):
        return len(self.stages)

    def ops(self):
        return [op for stage in self.stages for op in stage.ops()]


@dataclass(frozen=True)
class _Repeat:
    n: int
    body: Recipe

    def ops(self):
        return self.body.ops() * self.n


@dataclass(frozen=True)
class _Detwin:
    body: Recipe
    axis: int
    cut: Literal["half", "quadrant"] = "half"

    def __post_init__(self):
        if self.cut not in ("half", "quadrant"):
            raise ValueError(f"cut must be 'half' or 'quadrant', got {self.cut!r}")

    def ops(self):
        begin = _op("detwin_begin", axis=self.axis, method=self.cut)
        return [begin, *self.body.ops(), _op("detwin_end")]


@dataclass(frozen=True)
class _Window:
    body: Recipe
    width: float

    def ops(self):
        return [_op("window_begin", sigma=self.width), *self.body.ops(), _op("window_end")]


def repeat(n: int, *stages) -> _Repeat:
    """``repeat(10, RAAR(50), Shrinkwrap())``"""
    return _Repeat(n, Recipe(*stages))


def detwin(*stages, axis: int = 0, cut: Literal["half", "quadrant"] = "half") -> _Detwin:
    """Run *stages* against a cut support, then restore it.

    ``"half"`` cuts at the centre of mass along *axis*; ``"quadrant"`` keeps the first half of
    the array along the first two axes and ignores *axis*.
    """
    return _Detwin(Recipe(*stages), axis, cut)


def window(*stages, width: float) -> _Window:
    """Run *stages* against the measured amplitude times a Gaussian centred on q = 0.

    Its standard deviation along each axis is *width* times the extent. The errors of these
    iterations are relative to the windowed amplitude.
    """
    return _Window(Recipe(*stages), width)


def default_recipe() -> Recipe:
    """RAAR, a detwin pass, then shrinkwrapped RAAR and ER: QoraPhase's default."""
    return Recipe(
        RAAR(50),
        detwin(HIO(20)),
        RAAR(50),
        repeat(8, RAAR(50), Shrinkwrap()),
        ER(200),
    )
