"""cotengra pleine puissance (max_repeats=128, parallel=8, minimize='flops') sur plusieurs graines.
La graine 0 est reprise de bench/cotengra_ref.json (phase 1, mêmes réglages) ; on calcule les graines 1 et 2 (cycle 4).
Cycle 5 : `--cinq` ajoute les graines 3 et 4 dans bench/cotengra_full_seeds5.json (copie de la précédente,
les graines 0, 1, 2 ne sont PAS refaites) ; bench/cotengra_full_seeds.json (3 graines, source du plafond de RAM du banc) n'est pas modifié.
Sortie : bench/cotengra_full_seeds.json (par graphe : liste des graines, médianes log10 flops et log2 largeur).
Usage : PYTHONPATH=pyref/lib python3 pyref/cotengra_full_seeds.py
"""
import json, glob, os, sys, time, math, statistics
import cotengra as ctg

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = json.load(open(f"{root}/bench/cotengra_ref.json"))
cinq = "--cinq" in sys.argv
SEEDS = (1, 2, 3, 4) if cinq else (1, 2)
src_path = f"{root}/bench/cotengra_full_seeds.json"
out_path = f"{root}/bench/cotengra_full_seeds5.json" if cinq else src_path
if cinq and not os.path.exists(out_path):
    import shutil
    shutil.copy(src_path, out_path)
out = json.load(open(out_path)) if os.path.exists(out_path) else {"meta": dict(max_repeats=128, parallel=8, minimize="flops", cotengra_version=ctg.__version__), "graphs": {}}
for r in ref["results"]:
    if r["label"].startswith("cotengra hyper"):
        g = out["graphs"].setdefault(r["graph"], {"runs": {}})
        g["runs"].setdefault("0", dict(log10_flops=r["log10_flops"], log2_size=r["log2_size"], time_ms=r["time_ms"], source="cotengra_ref.json"))
for gp in sorted(glob.glob(f"{root}/bench/graphs/*.json")):
    name = os.path.basename(gp)[:-5]
    gj = json.load(open(gp))
    for seed in SEEDS:
        g = out["graphs"].setdefault(name, {"runs": {}})
        if str(seed) in g["runs"]:
            continue
        t0 = time.perf_counter()
        opt = ctg.HyperOptimizer(max_repeats=128, parallel=8, seed=seed, minimize="flops", progbar=False)
        tree = opt.search(gj["inputs"], gj["output"], gj["size_dict"])
        ms = (time.perf_counter() - t0) * 1e3
        g["runs"][str(seed)] = dict(log10_flops=math.log10(tree.contraction_cost()), log2_size=float(tree.contraction_width()),
                                    time_ms=ms, method=opt.best["params"]["method"],
                                    ssa_path=[list(map(int, p)) for p in tree.get_ssa_path()])
        runs = g["runs"].values()
        g["median_log10_flops"] = statistics.median(x["log10_flops"] for x in runs)
        g["median_log2_size"] = statistics.median(x["log2_size"] for x in runs)
        json.dump(out, open(out_path, "w"), indent=1)
        print(f"{name:<12} graine {seed} log10={g['runs'][str(seed)]['log10_flops']:.3f} log2={g['runs'][str(seed)]['log2_size']:.2f} {ms/1e3:.0f} s", flush=True)
print("FIN")
