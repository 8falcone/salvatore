# salvatore

A tensor network contraction path optimizer written in Rust, usable from Python, as a Rust library, or as a command line tool.

Given a tensor network (input index lists, output indices, index sizes), `salvatore` searches for a contraction tree that minimizes the total number of floating point operations under a fixed wall-clock budget, optionally under a cap on the largest intermediate tensor (log2 width). The search combines a randomized greedy, hypergraph partitioning, subtree reconfiguration by dynamic programming, and simulated annealing, run in parallel on all cores.

Every tree is checked by an internal verifier before it is counted, and the best trees are reloaded and recosted by `cotengra` (agreement to 1e-9 on flops and width, 18 trees out of 18 in the last cycle).

## Results

Nine synthetic networks: six training graphs used for tuning and three holdout graphs whose parameters were fixed before any computation. Families: QAOA, Sycamore-like random circuits, and chemistry-style hypergraphs. Cost convention is the one of `cotengra`'s `ContractionTree.contraction_cost()` (no factor 2).

Values are log10(flops), lower is better. `salvatore` column: median over 11 seeds. Reference: `cotengra` `HyperOptimizer` at full power (`max_repeats=128`, `minimize='flops'`, `parallel=8`, kahypar installed, default settings otherwise), median over 5 seeds. Gap = salvatore minus cotengra, negative means salvatore is better; the goal set in advance was gap <= +0.05. Circuits are run with the 10 s budget, chemistry graphs with the 1 s budget. Width cap = median log2 width of `cotengra` at full power (3 seeds).

| graph | set | salvatore budget | salvatore (median, 11 seeds) | cotengra full power (median, 5 seeds) | gap |
|---|---|---|---|---|---|
| qaoa40_p2 | train | 10 s | 7.613 | 7.618 | -0.005 |
| qaoa60_p2 | train | 10 s | 9.217 | 9.314 | -0.097 |
| syc5x5_d12 | train | 10 s | 9.053 | 9.064 | -0.011 |
| syc6x6_d12 | train | 10 s | 11.278 | 11.385 | -0.107 |
| chem1 | train | 1 s | 9.060 | 9.060 | 0.000 |
| chem2 | train | 1 s | 12.103 | 12.103 | 0.000 |
| qaoa50_hold | holdout | 10 s | 8.822 | 8.778 | +0.043 |
| syc5x6_hold | holdout | 10 s | 9.788 | 9.917 | -0.129 |
| chem_hold | holdout | 1 s | 9.694 | 9.694 | 0.000 |

Goal reached on 6 of 6 training graphs and 3 of 3 holdout graphs (also with 3 seeds for the reference, see `REPORT.md`). In plain terms: within 10 s on circuits and 1 s on chemistry, `salvatore` matches or beats the median of a full-power `cotengra` run on eight graphs, and is 0.043 decades (about 10 % in flops) behind on qaoa50_hold. This holds on these nine graphs only.

Wall-clock time for that reference: one full-power `cotengra` run took 63 to 170 s per circuit graph and 2.4 to 4.4 s per chemistry graph on the same 8-core machine. `salvatore` stays within its budget: median 1000.3 to 1001.0 ms at 1 s, 10000.3 to 10000.8 ms at 10 s, worst case 10009.2 ms.

Average of the per-graph medians (log10 flops):

| method | train | holdout |
|---|---|---|
| cotengra, `max_time=1` | 11.582 | 11.750 |
| cotengra, `max_time=10` | 10.836 | 10.316 |
| cotengra full power (3 seeds) | 9.781 | 9.429 |
| salvatore, 1 s / 10 s (11 seeds) | 9.756 / 9.721 | 9.464 / 9.434 |

Full details, per-seed spread, and every caveat are in [`REPORT.md`](REPORT.md). The dated log of every cycle, including the failed one and the thresholds changed after the fact, is in [`RESEARCH_LOG.md`](RESEARCH_LOG.md). Both are in French.

## Build

Requires Rust 1.85 or later (edition 2024).

```sh
cargo build --release
cargo test --release
```

The published numbers were obtained with `RUSTFLAGS="-C target-cpu=native"`.

## Command line

Input format (same as `opt_einsum` / `cotengra` inputs):

```json
{"inputs": [["a", "b"], ["b", "c"]], "output": ["a", "c"], "size_dict": {"a": 2, "b": 8, "c": 4}}
```

Find a path:

```sh
./target/release/salvatore solve bench/graphs/chem1.json --budget 1 --seed 0 [--max-width 23]
```

Output is JSON on stdout: `ssa_path`, `log10_flops`, `log2_width`, `elapsed_ms`.

## Python

```sh
pip install salvatore
```

Prebuilt wheels: Linux (x86_64, aarch64, musl), macOS (Intel, Apple Silicon), Windows (x64), Python 3.10 or later. Elsewhere pip builds from source, which needs Rust 1.85 or later. From a clone: `pip install maturin && maturin develop --release` inside a virtual environment.

Drop-in optimizer for `opt_einsum`, `cotengra` and libraries built on them such as `quimb`:

```python
import opt_einsum as oe, salvatore

oe.contract("ab,bc,cd->ad", *arrays, optimize=salvatore.Optimizer(time_budget=1.0))
```

An opt_einsum `memory_limit` (elements) becomes a width cap of `log2(memory_limit)`.

Direct call:

```python
import salvatore

inputs = [("a", "b"), ("b", "c"), ("c", "d")]   # one tuple of index labels per tensor
output = ("a", "d")                              # open indices
size_dict = {"a": 2, "b": 64, "c": 64, "d": 8}   # label -> dimension

res = salvatore.optimize(inputs, output, size_dict, time_budget=1.0, seed=0, max_width=None)

res.path           # [(0, 1), (0, 1)], opt_einsum linear format
res.ssa_path       # ((0, 1), (2, 3)), cotengra SSA format
res.tree           # (2, (0, 1)), nested pairs of input positions
res.flops          # 9216.0
res.log2_width     # log2 of the largest intermediate (elements)
res.width_cap_respected
```

The input is the `opt_einsum` / `cotengra` form, labels may be any hashable, and an index may touch more than two tensors (hyperedge). `time_budget` is wall-clock seconds; the search runs on all cores and releases the GIL. `max_width` caps log2 of the size of every intermediate; if no tree is found under the cap, the best tree is still returned and `width_cap_respected` is `False`. The path can be passed directly to `opt_einsum.contract(eq, *arrays, optimize=res.path)`. `salvatore.contraction_cost(inputs, output, size_dict, ssa_path)` recosts any path with the same convention as `cotengra` (an index carried by a single tensor and absent from the output is summed inside that tensor first, at no cost).

Tests: `pip install pytest numpy opt_einsum && pytest` (from a clone, after `maturin develop`).

## Rust

```rust
let g = salvatore::Hypergraph::from_json_str(&std::fs::read_to_string("net.json")?)?;
let sol = salvatore::optimize(&g, std::time::Duration::from_secs(1), 0, None)?;
println!("{:?} {}", sol.path, sol.log10_flops);
```

## Reproducing the benchmarks

The benchmark refuses to start if another process uses the CPU (pass `--force` to override).

```sh
# 1. Write the nine benchmark graphs (already committed in bench/graphs/)
./target/release/salvatore export bench/graphs

# 2. salvatore: 11 seeds, 1 s and 10 s budgets, width cap from bench/cotengra_full_seeds.json
./target/release/salvatore bench --write-seeds bench/cycle5_seeds.json --write-paths

# 3. cotengra reference (Python 3.13, cotengra 0.8.4, kahypar 1.3.7, opt_einsum 3.4.0)
pip install --target pyref/lib cotengra==0.8.4 kahypar==1.3.7 opt_einsum==3.4.0
PYTHONPATH=pyref/lib python3 pyref/cotengra_ref.py all             # 1 s / 10 s budgets, full power seed 0
PYTHONPATH=pyref/lib python3 pyref/cotengra_full_seeds.py          # full power, seeds 1 and 2
PYTHONPATH=pyref/lib python3 pyref/cotengra_full_seeds.py --cinq   # full power, seeds 3 and 4

# 4. Cross-check: cotengra recosts the trees found by salvatore
PYTHONPATH=pyref/lib python3 pyref/crosscheck.py

# 5. Final table
python3 pyref/objectif.py
```

Raw outputs of the published run are committed under `bench/` (`bench_output_cycle5.txt`, `cycle5_seeds.json`, `cotengra_full_seeds5.json`, `objectif_cycle5.txt`). Scripts and console output are in French.

## Limitations

- Nine synthetic graphs, three families. No claim beyond them.
- `cotengra` is used with its default settings (sbplx tuner, no optuna or cmaes). A better tuned `cotengra` may do better. Its full-power targets rest on 5 seeds, with a spread of 0.07 to 0.3 decades depending on the graph.
- Only flops are optimized, under a width cap taken from `cotengra`. No memory-write cost model.
- No slicing, and in particular no dynamic slicing.
- No numerical contraction of the large networks: only the combinatorial cost is checked there. Small test networks are contracted and compared to `einsum`.
- Index traces (an index repeated inside one tensor) are not supported.
- Not bit-for-bit reproducible: multi-start and waves depend on wall-clock time.
- One 8-core machine. `cotengra`'s `max_time=1` mode actually runs 3 to 8.5 s on circuits, so the 1 s comparison is not at equal wall-clock time.
- Margins are small: qaoa40_p2 is ahead by only 0.005, qaoa50_hold is 0.043 behind the reference median, and the chemistry graphs sit exactly at the `cotengra` optimum, so the benchmark no longer separates methods there.

## License

MIT, see [`LICENSE`](LICENSE).
