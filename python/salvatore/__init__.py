"""salvatore: fast tensor network contraction path optimizer, written in Rust.

A network is given in the ``opt_einsum`` / ``cotengra`` form: ``inputs`` (one sequence of index
labels per tensor), ``output`` (open indices) and ``size_dict`` (label -> dimension). Labels may be
any hashable objects. An index may appear in more than two tensors (hyperedge).

>>> import salvatore
>>> res = salvatore.optimize([("a", "b"), ("b", "c"), ("c", "d")], ("a", "d"),
...                          {"a": 2, "b": 64, "c": 64, "d": 8}, time_budget=0.1)
>>> res.path  # opt_einsum format, usable as ``optimize=res.path``
[(0, 1), (0, 1)]
>>> res.flops  # 2*64*64 + 2*64*8
9216.0
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Hashable, Mapping, Optional, Sequence, Tuple, Union

from ._core import __version__, _optimize, _path_cost

__all__ = [
    "ContractionResult",
    "Optimizer",
    "optimize",
    "contraction_cost",
    "ssa_to_linear",
    "ssa_to_tree",
    "__version__",
]

Tree = Union[int, Tuple["Tree", "Tree"]]


def _encode(inputs, output, size_dict):
    """Number the labels 0..n in order of first appearance and check them against size_dict."""
    ids = {}
    dims = []

    def get(label):
        i = ids.get(label)
        if i is None:
            if label not in size_dict:
                raise ValueError(f"index {label!r} is missing from size_dict")
            d = size_dict[label]
            if isinstance(d, bool) or int(d) != d or d < 1:
                raise ValueError(f"dimension of index {label!r} must be a positive integer, got {d!r}")
            i = ids[label] = len(dims)
            dims.append(int(d))
        return i

    enc_inputs = [[get(x) for x in term] for term in inputs]
    enc_output = [get(x) for x in output]
    return enc_inputs, enc_output, dims


def ssa_to_linear(ssa_path: Sequence[Tuple[int, int]], n: int) -> list:
    """Convert an SSA path (cotengra) on ``n`` tensors to the linear format of opt_einsum.

    In SSA format the inputs are 0..n-1 and each contraction creates the next id. In the linear
    format each pair refers to positions in the current list, and the result is appended to the end.
    """
    alive = list(range(n))  # stays sorted: new ids are always larger
    out = []
    for step, (a, b) in enumerate(ssa_path):
        i, j = sorted((alive.index(a), alive.index(b)))
        out.append((i, j))
        del alive[j]
        del alive[i]
        alive.append(n + step)
    return out


def ssa_to_tree(ssa_path: Sequence[Tuple[int, int]], n: int) -> Tree:
    """Contraction tree as nested pairs whose leaves are input positions, e.g. ``((0, 1), 2)``."""
    nodes: list = list(range(n))
    for a, b in ssa_path:
        nodes.append((nodes[a], nodes[b]))
    return nodes[-1]


@dataclass(frozen=True)
class ContractionResult:
    """Best contraction tree found by :func:`optimize`, with its cost recomputed on the tree."""

    ssa_path: Tuple[Tuple[int, int], ...]
    """Path in SSA format (cotengra): inputs are 0..n-1, contraction k creates id n+k."""
    num_inputs: int
    flops: float
    """Sum over contractions of the product of the dimensions of all indices involved (no factor 2)."""
    log10_flops: float
    log2_width: float
    """log2 of the size (number of elements) of the largest intermediate, output included, inputs excluded."""
    elapsed: float
    """Wall-clock seconds spent in the optimizer."""
    max_width: Optional[float]

    @property
    def path(self) -> list:
        """Path in opt_einsum's linear format: pass it as ``optimize=`` to ``opt_einsum.contract``."""
        return ssa_to_linear(self.ssa_path, self.num_inputs)

    @property
    def tree(self) -> Tree:
        """Contraction tree as nested pairs of input positions."""
        return ssa_to_tree(self.ssa_path, self.num_inputs)

    @property
    def width_cap_respected(self) -> bool:
        """False if ``max_width`` was given and no tree found under it (the returned tree exceeds it)."""
        return self.max_width is None or self.log2_width <= self.max_width + 1e-9


def optimize(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    *,
    time_budget: float = 1.0,
    seed: int = 0,
    max_width: Optional[float] = None,
) -> ContractionResult:
    """Search a contraction tree that minimizes flops within ``time_budget`` seconds of wall-clock time.

    Parameters
    ----------
    inputs, output, size_dict
        The network, in opt_einsum / cotengra form.
    time_budget
        Wall-clock budget in seconds. The search uses all cores and releases the GIL.
    seed
        Random seed. Results depend on timing, so a fixed seed is not bit-for-bit reproducible.
    max_width
        Optional cap on log2 of the number of elements of any intermediate tensor. It is a hard
        constraint during the search, but if no tree is found under it the best tree found is
        returned anyway: check :attr:`ContractionResult.width_cap_respected`.
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    inputs = list(inputs)
    if not inputs:
        raise ValueError("the network has no tensor")
    enc_inputs, enc_output, dims = _encode(inputs, output, size_dict)
    path, flops, l10, w, elapsed = _optimize(
        enc_inputs, enc_output, dims, float(time_budget), seed,
        None if max_width is None else float(max_width),
    )
    return ContractionResult(
        ssa_path=tuple(tuple(p) for p in path),
        num_inputs=len(inputs),
        flops=flops,
        log10_flops=l10,
        log2_width=w,
        elapsed=elapsed,
        max_width=max_width,
    )


def contraction_cost(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    ssa_path: Sequence[Tuple[int, int]],
) -> Tuple[float, float]:
    """Check a complete SSA path and return ``(flops, log2_width)`` with the same convention as
    :func:`optimize` (and as cotengra's ``ContractionTree.contraction_cost`` / ``contraction_width``)."""
    enc_inputs, enc_output, dims = _encode(list(inputs), output, size_dict)
    flops, _, w = _path_cost(enc_inputs, enc_output, dims, [tuple(p) for p in ssa_path])
    return flops, w


try:  # opt_einsum only accepts subclasses of its PathOptimizer
    from opt_einsum.paths import PathOptimizer as _PathOptimizerBase
except ImportError:  # pragma: no cover
    _PathOptimizerBase = object


class Optimizer(_PathOptimizerBase):
    """Drop-in path optimizer for opt_einsum, cotengra and quimb.

    >>> import opt_einsum as oe                                    # doctest: +SKIP
    >>> oe.contract(eq, *arrays, optimize=salvatore.Optimizer())    # doctest: +SKIP
    >>> cotengra.einsum(eq, *arrays, optimize=salvatore.Optimizer())  # doctest: +SKIP

    The result of the last search is kept in :attr:`last_result`. A ``memory_limit`` passed by
    opt_einsum (in elements) becomes a width cap of ``log2(memory_limit)``.
    """

    def __init__(self, time_budget: float = 1.0, seed: int = 0, max_width: Optional[float] = None):
        self.time_budget = time_budget
        self.seed = seed
        self.max_width = max_width
        self.last_result: Optional[ContractionResult] = None

    def __call__(self, inputs, output, size_dict, memory_limit=None, **kwargs):
        inputs = [tuple(t) for t in inputs]
        if len(inputs) == 1:
            return [(0,)]
        cap = self.max_width
        if memory_limit is not None and memory_limit > 0:
            cap = math.log2(memory_limit) if cap is None else min(cap, math.log2(memory_limit))
        res = optimize(inputs, tuple(output), size_dict,
                       time_budget=self.time_budget, seed=self.seed, max_width=cap)
        self.last_result = res
        return res.path

    def __repr__(self):
        return f"salvatore.Optimizer(time_budget={self.time_budget!r}, seed={self.seed!r}, max_width={self.max_width!r})"
