"""Juge externe : cotengra HyperOptimizer + opt_einsum greedy sur bench/graphs/*.json.
Écrit bench/cotengra_ref.json. Aucun code Python dans le binaire Rust.

Trois jeux de résultats :
 - `results`  : « pleine puissance » de la phase 1 (max_repeats=128, 1 graine), tel quel ;
                 conservé depuis le fichier existant pour les 6 graphes d'entraînement,
                 recalculé pour les graphes holdout (1 graine suffit, règle de la mission).
 - `budget`   : modes bridés Rapide (max_time=1.0) et Lourd (max_time=10.0), max_repeats très
                 grand, parallel=8, 5 graines. Temps réel mesuré, démarrage du pool compris.
Usage : python3 pyref/cotengra_ref.py [full|budget|all]
"""
import json, glob, os, sys, time, math, collections, statistics
import cotengra as ctg
import opt_einsum as oe
from cotengra.hyperoptimizers import hyper

MAX_REPEATS = 128
WORKERS = 8
SEED = 0
BUDGETS = {"rapide": 1.0, "lourd": 10.0}
SEEDS = [0, 1, 2, 3, 4]
HUGE = 10**9
HOLD = ["qaoa50_hold", "syc5x6_hold", "chem_hold"]

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out_path = f"{root}/bench/cotengra_ref.json"
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
prev = json.load(open(out_path)) if os.path.exists(out_path) else {}


def load(gp):
    g = json.load(open(gp))
    return g["inputs"], g["output"], g["size_dict"]


def tree_row(tree):
    return dict(log10_flops=math.log10(tree.contraction_cost()), log2_size=float(tree.contraction_width()),
                ssa_path=[list(map(int, p)) for p in tree.get_ssa_path()])


graphs = [(os.path.basename(gp)[:-5], gp) for gp in sorted(glob.glob(f"{root}/bench/graphs/*.json"))]

res = list(prev.get("results", []))
if mode in ("full", "all"):
    done = {(r["graph"], r["label"].split(" (")[0]) for r in res}
    for name, gp in graphs:
        if (name, "cotengra hyper") in done:
            continue
        inputs, output, sd = load(gp)
        t0 = time.perf_counter()
        opt = ctg.HyperOptimizer(max_repeats=MAX_REPEATS, parallel=WORKERS, seed=SEED, minimize="flops", progbar=False)
        tree = opt.search(inputs, output, sd)
        ms = (time.perf_counter() - t0) * 1e3
        winner = opt.best["params"]["method"]
        counts = dict(collections.Counter(opt.method_choices))
        res.append(dict(graph=name, label=f"cotengra hyper ({winner})", method=winner, method_counts=counts,
                        n_trials=len(opt.scores), time_ms=ms, holdout=name in HOLD, **tree_row(tree)))
        print(f"{name:<12} pleine puissance log10={res[-1]['log10_flops']:.3f} log2={res[-1]['log2_size']:.2f} {ms:.0f} ms", flush=True)
        t0 = time.perf_counter()
        path = oe.paths.greedy(inputs, set(output), sd)
        ms = (time.perf_counter() - t0) * 1e3
        tr = ctg.ContractionTree.from_path(inputs, output, sd, path=path)
        res.append(dict(graph=name, label="opt_einsum greedy", method="oe_greedy", method_counts={}, n_trials=1,
                        time_ms=ms, holdout=name in HOLD, **tree_row(tr)))

budget = list(prev.get("budget", []))
if mode in ("budget", "all"):
    done = {(b["graph"], b["mode"], b["seed"]) for b in budget}
    for name, gp in graphs:
        inputs, output, sd = load(gp)
        for m, mt in BUDGETS.items():
            for s in SEEDS:
                if (name, m, s) in done:
                    continue
                t0 = time.perf_counter()
                opt = ctg.HyperOptimizer(max_time=mt, max_repeats=HUGE, parallel=WORKERS, seed=s,
                                         minimize="flops", progbar=False)
                tree = opt.search(inputs, output, sd)
                ms = (time.perf_counter() - t0) * 1e3
                budget.append(dict(graph=name, mode=m, max_time=mt, seed=s, time_ms=ms, n_trials=len(opt.scores),
                                   holdout=name in HOLD, **tree_row(tree)))
                print(f"{name:<12} {m:<6} seed {s} log10={budget[-1]['log10_flops']:.3f} log2={budget[-1]['log2_size']:.1f} {ms:.0f} ms essais={len(opt.scores)}", flush=True)
                json.dump(dict(meta=prev.get("meta", {}), results=res, budget=budget), open(out_path, "w"))

meta = dict(cotengra_version=ctg.__version__, opt_einsum_version=oe.__version__, max_repeats_full=MAX_REPEATS,
            parallel_workers=WORKERS, seed_full=SEED, budget_max_repeats=HUGE, budget_seeds=SEEDS, budgets=BUDGETS,
            default_methods=list(hyper.get_default_hq_methods()),
            default_optlib=str(hyper.get_default_optlib()), minimize="flops", cpu_count=os.cpu_count())
try:
    import kahypar; meta["kahypar"] = "present"
except ImportError:
    meta["kahypar"] = "absent"
json.dump(dict(meta=meta, results=res, budget=budget), open(out_path, "w"))

# résumé médiane / meilleur / temps réel médian
print("\nRésumé budgets (médiane, meilleur) :")
for name, _ in graphs:
    for m in BUDGETS:
        b = [x for x in budget if x["graph"] == name and x["mode"] == m]
        if b:
            print(f"{name:<12} {m:<6} log10 med {statistics.median(x['log10_flops'] for x in b):.3f} best {min(x['log10_flops'] for x in b):.3f} | log2 med {statistics.median(x['log2_size'] for x in b):.2f} best {min(x['log2_size'] for x in b):.2f} | temps med {statistics.median(x['time_ms'] for x in b):.0f} ms")
