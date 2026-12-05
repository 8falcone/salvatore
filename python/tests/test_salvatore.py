"""Tests of the Python bindings: validity of the returned tree, time and width constraints,
consistency with the Rust side (CLI binary and paths exported by the Rust benchmark)."""

import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path

import pytest

import salvatore

ROOT = Path(__file__).resolve().parents[2]
GRAPHS = ROOT / "bench" / "graphs"
needs_graphs = pytest.mark.skipif(not GRAPHS.is_dir(), reason="bench/graphs not available")


def load(name):
    g = json.loads((GRAPHS / f"{name}.json").read_text())
    return g["inputs"], g["output"], g["size_dict"]


def random_network(rng, n_tensors, n_indices, max_dim=3, n_out=2):
    """Random network with hyperedges: each index touches 1 to 4 tensors."""
    labels = [f"i{k}" for k in range(n_indices)]
    inputs = [set() for _ in range(n_tensors)]
    for lab in labels:
        for t in rng.sample(range(n_tensors), rng.randint(1, min(4, n_tensors))):
            inputs[t].add(lab)
    for t in inputs:  # no scalar input
        if not t:
            t.add(rng.choice(labels))
    inputs = [sorted(t) for t in inputs]
    output = rng.sample(labels, n_out)
    size_dict = {lab: rng.randint(2, max_dim) for lab in labels}
    return inputs, output, size_dict


def reference_cost(inputs, output, size_dict, ssa_path):
    """Independent pure-Python cost: flops = sum of prod(dims of union of the two children),
    width = log2 of the largest intermediate (inputs excluded). As in cotengra, an index carried by
    a single tensor and not in the output is summed inside that tensor first, at no cost."""
    count = {}
    for t in inputs:
        for i in t:
            count[i] = count.get(i, 0) + 1
    terms = [{i for i in t if count[i] > 1 or i in output} for t in inputs]
    alive = set(range(len(terms)))
    flops, width = 0, 0
    for a, b in ssa_path:
        alive -= {a, b}
        union = terms[a] | terms[b]
        keep = set(output).union(*(terms[k] for k in alive)) if alive else set(output)
        new = union & keep
        flops += math.prod(size_dict[i] for i in union)
        width = max(width, math.prod(size_dict[i] for i in new))
        terms.append(new)
        alive.add(len(terms) - 1)
    return flops, math.log2(width)


def check_ssa(path, n):
    """A complete SSA path: n-1 steps, each id consumed exactly once, ids created in order."""
    assert len(path) == n - 1
    used = set()
    for k, (a, b) in enumerate(path):
        assert a != b
        for x in (a, b):
            assert 0 <= x < n + k, "id used before it exists"
            assert x not in used, "id consumed twice"
            used.add(x)
    assert used == set(range(2 * n - 2))


# --- validity of the tree -------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_tree_is_valid_and_contracts_to_einsum(seed):
    np = pytest.importorskip("numpy")
    oe = pytest.importorskip("opt_einsum")
    rng = random.Random(seed)
    inputs, output, size_dict = random_network(rng, n_tensors=8, n_indices=10)
    res = salvatore.optimize(inputs, output, size_dict, time_budget=0.2, seed=seed)
    check_ssa(res.ssa_path, len(inputs))

    # cost recomputed independently in Python
    flops, width = reference_cost(inputs, output, size_dict, res.ssa_path)
    assert res.flops == pytest.approx(flops, rel=1e-9)
    assert res.log10_flops == pytest.approx(math.log10(flops), abs=1e-9)
    assert res.log2_width == pytest.approx(width, abs=1e-9)

    # numerical contraction along the returned path equals a plain einsum
    letters = {lab: oe.get_symbol(k) for k, lab in enumerate(size_dict)}
    eq = ",".join("".join(letters[i] for i in t) for t in inputs) + "->" + "".join(letters[i] for i in output)
    nprng = np.random.default_rng(seed)
    arrays = [nprng.standard_normal([size_dict[i] for i in t]) for t in inputs]
    expected = np.einsum(eq, *arrays)
    got = oe.contract(eq, *arrays, optimize=res.path)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)


def canonical(tree):
    return tree if isinstance(tree, int) else frozenset(canonical(t) for t in tree)


def test_tree_and_linear_path_formats():
    # unique optimum: the two matrices sharing the 64 x 64 index pair go together first
    res = salvatore.optimize([("a", "b"), ("b", "c"), ("c", "d")], ("a", "d"),
                             {"a": 2, "b": 64, "c": 64, "d": 8}, time_budget=0.1)
    assert [frozenset(p) for p in res.ssa_path] == [{0, 1}, {2, 3}]
    assert res.path == [(0, 1), (0, 1)]
    assert canonical(res.tree) == canonical((2, (0, 1)))
    assert res.flops == 2 * 64 * 64 + 2 * 64 * 8


def test_arbitrary_hashable_labels():
    res = salvatore.optimize([(0, "x"), ("x", (1, 2))], [0, (1, 2)], {0: 3, "x": 5, (1, 2): 7}, time_budget=0.1)
    assert res.flops == 3 * 5 * 7


def test_single_tensor_and_disconnected_network():
    res = salvatore.optimize([("a",)], (), {"a": 3})
    assert res.ssa_path == () and res.flops == 0
    res = salvatore.optimize([("a",), ("b",), ("a", "c")], ("b", "c"), {"a": 2, "b": 3, "c": 4}, time_budget=0.1)
    check_ssa(res.ssa_path, 3)


@pytest.mark.parametrize("bad", [
    dict(inputs=[("a", "b")], output=(), size_dict={"a": 2}),            # missing size
    dict(inputs=[("a", "a")], output=(), size_dict={"a": 2}),            # repeated index
    dict(inputs=[("a",)], output=("a", "a"), size_dict={"a": 2}),        # repeated output
    dict(inputs=[("a",)], output=(), size_dict={"a": 0}),                # zero dimension
    dict(inputs=[], output=(), size_dict={}),                            # empty network
    dict(inputs=[("a",), ("a",)], output=("z",), size_dict={"a": 2, "z": 2}),  # output not in inputs
])
def test_invalid_networks_raise_value_error(bad):
    with pytest.raises(ValueError):
        salvatore.optimize(**bad, time_budget=0.1)


@pytest.mark.parametrize("kw", [dict(time_budget=0), dict(time_budget=-1), dict(time_budget=float("nan")),
                                dict(seed=-1), dict(max_width=float("inf"))])
def test_invalid_parameters_raise_value_error(kw):
    with pytest.raises(ValueError):
        salvatore.optimize([("a", "b"), ("b",)], ("a",), {"a": 2, "b": 2}, **{"time_budget": 0.1, **kw})


def test_contraction_cost_rejects_incomplete_path():
    with pytest.raises(ValueError):
        salvatore.contraction_cost([("a",), ("a",), ("a",)], (), {"a": 2}, [(0, 1)])


# --- time and width constraints -------------------------------------------------------------

@needs_graphs
@pytest.mark.parametrize("budget", [0.2, 0.5])
def test_time_budget_is_respected(budget):
    inputs, output, size_dict = load("syc5x5_d12")
    t0 = time.perf_counter()
    res = salvatore.optimize(inputs, output, size_dict, time_budget=budget, seed=1)
    wall = time.perf_counter() - t0
    # REPORT.md measured at most +10 ms over budget; allow 100 ms for conversions and load
    assert res.elapsed <= budget + 0.1
    assert wall <= budget + 0.1


@needs_graphs
def test_width_cap_is_respected_when_feasible():
    # cap = median log2 width of cotengra at full power on this graph (REPORT.md)
    inputs, output, size_dict = load("qaoa40_p2")
    res = salvatore.optimize(inputs, output, size_dict, time_budget=1.0, seed=0, max_width=19)
    assert res.width_cap_respected
    assert res.log2_width <= 19 + 1e-9
    flops, width = reference_cost(inputs, output, size_dict, res.ssa_path)
    assert width <= 19 + 1e-9


def test_infeasible_width_cap_is_reported():
    # the output alone has 2**8 elements: a cap of 4 bits cannot be met
    inputs = [("a", "b", "c", "d"), ("e", "f", "g", "h")]
    output = list("abcdefgh")
    res = salvatore.optimize(inputs, output, dict.fromkeys(output, 2), time_budget=0.1, max_width=4)
    check_ssa(res.ssa_path, 2)
    assert not res.width_cap_respected
    assert res.log2_width == pytest.approx(8)


def test_tighter_cap_never_gives_wider_tree():
    rng = random.Random(42)
    inputs, output, size_dict = random_network(rng, n_tensors=14, n_indices=20, max_dim=4)
    free = salvatore.optimize(inputs, output, size_dict, time_budget=0.3, seed=0)
    cap = free.log2_width - 1
    capped = salvatore.optimize(inputs, output, size_dict, time_budget=0.3, seed=0, max_width=cap)
    assert capped.log2_width <= cap + 1e-9 or not capped.width_cap_respected


def test_cost_convention_matches_cotengra():
    ctg = pytest.importorskip("cotengra")
    rng = random.Random(7)
    for _ in range(20):
        inputs, output, size_dict = random_network(rng, n_tensors=7, n_indices=9, max_dim=4)
        res = salvatore.optimize(inputs, output, size_dict, time_budget=0.05)
        tree = ctg.ContractionTree.from_path(inputs, output, size_dict, ssa_path=res.ssa_path)
        assert res.flops == pytest.approx(float(tree.contraction_cost()), rel=1e-9)
        assert res.log2_width == pytest.approx(float(tree.contraction_width()), abs=1e-9)


# --- consistency with the Rust side ---------------------------------------------------------

@needs_graphs
@pytest.mark.parametrize("name", ["chem1", "chem2", "qaoa40_p2", "syc5x5_d12"])
def test_cost_matches_paths_exported_by_rust(name):
    """bench/rust_paths/<graph>.json holds a greedy path and its cost computed by the Rust binary."""
    exported = json.loads((ROOT / "bench" / "rust_paths" / f"{name}.json").read_text())
    inputs, output, size_dict = load(name)
    flops, width = salvatore.contraction_cost(inputs, output, size_dict, exported["ssa_path"])
    assert math.log10(flops) == pytest.approx(exported["log10_flops"], abs=1e-9)
    assert width == pytest.approx(exported["log2_width"], abs=1e-9)
    assert (flops, width) == pytest.approx(reference_cost(inputs, output, size_dict, exported["ssa_path"]), rel=1e-12)


@needs_graphs
def test_same_result_as_rust_binary():
    """chem1 sits at cotengra's optimum (REPORT.md): CLI and Python must both reach 9.060 in 1 s."""
    binary = ROOT / "target" / "release" / "salvatore"
    if not binary.exists():
        binary = shutil.which("salvatore")
    if binary is None:
        pytest.skip("salvatore binary not built (cargo build --release)")
    out = subprocess.run([str(binary), "solve", str(GRAPHS / "chem1.json"), "--budget", "1", "--seed", "0"],
                         capture_output=True, text=True, check=True).stdout
    cli = json.loads(out)
    inputs, output, size_dict = load("chem1")
    res = salvatore.optimize(inputs, output, size_dict, time_budget=1.0, seed=0)
    assert res.log10_flops == pytest.approx(cli["log10_flops"], abs=1e-6)
    assert res.log10_flops == pytest.approx(9.060, abs=5e-4)
    # the CLI path recosted from Python gives the CLI's own numbers
    flops, width = salvatore.contraction_cost(inputs, output, size_dict, cli["ssa_path"])
    assert math.log10(flops) == pytest.approx(cli["log10_flops"], abs=1e-9)
    assert width == pytest.approx(cli["log2_width"], abs=1e-9)


# --- drop-in optimizer -----------------------------------------------------------------------

def _random_einsum(seed):
    np = pytest.importorskip("numpy")
    oe = pytest.importorskip("opt_einsum")
    inputs, output, size_dict = random_network(random.Random(seed), n_tensors=9, n_indices=12)
    letters = {lab: oe.get_symbol(k) for k, lab in enumerate(size_dict)}
    eq = ",".join("".join(letters[i] for i in t) for t in inputs) + "->" + "".join(letters[i] for i in output)
    rng = np.random.default_rng(seed)
    arrays = [rng.standard_normal([size_dict[i] for i in t]) for t in inputs]
    return eq, arrays, np.einsum(eq, *arrays)


def test_optimizer_with_opt_einsum():
    np = pytest.importorskip("numpy")
    oe = pytest.importorskip("opt_einsum")
    eq, arrays, expected = _random_einsum(3)
    opt = salvatore.Optimizer(time_budget=0.1)
    np.testing.assert_allclose(oe.contract(eq, *arrays, optimize=opt), expected, rtol=1e-9, atol=1e-9)
    assert opt.last_result is not None
    path, info = oe.contract_path(eq, *arrays, optimize=opt)
    assert len(path) == len(arrays) - 1
    # single operand
    a = arrays[0]
    single = eq.split(",")[0] + "->"
    np.testing.assert_allclose(oe.contract(single, a, optimize=opt), np.einsum(single, a))


def test_optimizer_memory_limit_becomes_width_cap():
    oe = pytest.importorskip("opt_einsum")
    eq, arrays, _ = _random_einsum(4)
    opt = salvatore.Optimizer(time_budget=0.1)
    oe.contract_path(eq, *arrays, optimize=opt, memory_limit=2**5)
    assert opt.last_result.max_width == pytest.approx(5)


def test_optimizer_with_cotengra():
    np = pytest.importorskip("numpy")
    ctg = pytest.importorskip("cotengra")
    eq, arrays, expected = _random_einsum(5)
    np.testing.assert_allclose(ctg.einsum(eq, *arrays, optimize=salvatore.Optimizer(time_budget=0.1)),
                               expected, rtol=1e-9, atol=1e-9)
