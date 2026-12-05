"""Juge externe : cotengra HyperOptimizer + opt_einsum greedy sur bench/graphs/*.json.
Écrit bench/cotengra_ref.json. Aucun code Python dans le binaire Rust."""
import json, glob, os, time, math, collections, warnings
import cotengra as ctg
import opt_einsum as oe
from cotengra.hyperoptimizers import hyper

MAX_REPEATS = 128
WORKERS = 8
SEED = 0

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
res = []
for gp in sorted(glob.glob(f"{root}/bench/graphs/*.json")):
    name = os.path.basename(gp)[:-5]
    g = json.load(open(gp))
    inputs, output, sd = g["inputs"], g["output"], g["size_dict"]

    t0 = time.perf_counter()
    opt = ctg.HyperOptimizer(max_repeats=MAX_REPEATS, parallel=WORKERS, seed=SEED, minimize="flops", progbar=False)
    tree = opt.search(inputs, output, sd)
    ms = (time.perf_counter() - t0) * 1e3
    winner = opt.best["params"]["method"]
    counts = dict(collections.Counter(opt.method_choices))
    res.append(dict(
        graph=name, label=f"cotengra hyper ({winner})", method=winner, method_counts=counts,
        n_trials=len(opt.scores), log10_flops=math.log10(tree.contraction_cost()),
        log2_size=float(tree.contraction_width()), time_ms=ms,
        ssa_path=[list(map(int, p)) for p in tree.get_ssa_path()]))
    print(f"{name:<12} hyper  log10={res[-1]['log10_flops']:.3f} log2={res[-1]['log2_size']:.2f} {ms:.0f} ms gagnant={winner} essais={counts}", flush=True)

    t0 = time.perf_counter()
    path = oe.paths.greedy(inputs, set(output), sd)
    ms = (time.perf_counter() - t0) * 1e3
    tr = ctg.ContractionTree.from_path(inputs, output, sd, path=path)
    res.append(dict(
        graph=name, label="opt_einsum greedy", method="oe_greedy", method_counts={}, n_trials=1,
        log10_flops=math.log10(tr.contraction_cost()), log2_size=float(tr.contraction_width()), time_ms=ms,
        ssa_path=[list(map(int, p)) for p in tr.get_ssa_path()]))
    print(f"{name:<12} oe-greedy log10={res[-1]['log10_flops']:.3f} log2={res[-1]['log2_size']:.2f} {ms:.1f} ms", flush=True)

meta = dict(cotengra_version=ctg.__version__, opt_einsum_version=oe.__version__, max_repeats=MAX_REPEATS,
            parallel_workers=WORKERS, seed=SEED, default_methods=list(hyper.get_default_hq_methods()),
            default_optlib=str(hyper.get_default_optlib()), minimize="flops", cpu_count=os.cpu_count())
try:
    import kahypar; meta["kahypar"] = "present"
except ImportError:
    meta["kahypar"] = "absent"
json.dump(dict(meta=meta, results=res), open(f"{root}/bench/cotengra_ref.json", "w"))
