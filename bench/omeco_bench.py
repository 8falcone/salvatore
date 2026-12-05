"""Banc salvatore contre OMECO, protocole OMECO-PROTOCOLE.md. Usage : omeco_bench.py {salvatore|omeco|omeco_defaut}
Reprend ce qui est déjà dans bench/omeco_runs.json (série entière sautée si présente)."""
import sys, os, json, time, math, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy  # noqa
import salvatore, omeco
from omeco_conv import relabel, tree_to_ssa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench", "omeco_runs.json")
GRAPHS = ["qaoa40_p2", "qaoa60_p2", "syc5x5_d12", "syc6x6_d12", "chem1", "chem2", "qaoa50_hold", "syc5x6_hold", "chem_hold"]
BUDGETS = [1.0, 10.0]
NSEEDS = 11
NTHREADS = 8


def load(name):
    g = json.load(open(f"{ROOT}/bench/graphs/{name}.json"))
    return g["inputs"], g["output"], g["size_dict"]


def cap_of(name):
    # comme src/profile.rs graph_cap : v["graphs"][name]["median_log2_size"]
    return json.load(open(f"{ROOT}/bench/cotengra_full_seeds.json"))["graphs"][name]["median_log2_size"]


def wait_idle():
    for _ in range(60):
        out = subprocess.run(["ps", "-eo", "pcpu,comm,pid,args", "--no-headers"], capture_output=True, text=True).stdout
        busy = []
        for l in out.splitlines():
            p = l.split(None, 2)
            if float(p[0]) > 5 and p[1] != "claude" and p[1] != "ps" and l.split(None, 3)[2] != str(os.getpid()):
                busy.append(l.strip())
        if not busy:
            return True
        time.sleep(5)
    raise SystemExit("CPU non propre : " + "; ".join(busy))


def cost(inputs, output, sd, path):
    fl, w = salvatore.contraction_cost(inputs, output, sd, [list(p) for p in path])
    return math.log10(fl), w


def run_salvatore(name, budget, seed, cap):
    inputs, output, sd = load(name)
    t0 = time.perf_counter()
    r = salvatore.optimize(inputs, output, sd, time_budget=budget, seed=seed, max_width=cap)
    wall = time.perf_counter() - t0
    path = [list(p) for p in r.ssa_path]
    l10, w = cost(inputs, output, sd, path)
    return dict(log10_flops=l10, log2_width=w, wall=wall, ssa_path=path, ncalls=1)


def run_omeco(name, budget, seed, cap):
    """Boucle à tout moment : appels successifs de TreeSA par défaut (ntrials=8), meilleur arbre gardé."""
    inputs, output, sd = load(name)
    ixs, o, sz = relabel(inputs, output, sd)
    n = len(inputs)
    score = omeco.ScoreFunction(sc_target=float(cap))
    t0 = time.perf_counter()
    best = None
    last = 0.0
    ncalls = 0
    while True:
        el = time.perf_counter() - t0
        if ncalls > 0 and el + last > budget:
            break
        c0 = time.perf_counter()
        tree = omeco.optimize_code(ixs, o, sz, omeco.TreeSA(ntrials=NTHREADS, score=score))
        cx = tree.complexity(ixs, sz)
        key = (cx.sc > cap + 1e-9, cx.tc)  # sc d'OMECO inclut les entrées ; plafond > toute entrée ici
        if best is None or key < best[0]:
            best = (key, tree)
        ncalls += 1
        last = time.perf_counter() - c0
    path = tree_to_ssa(best[1], n)
    wall = time.perf_counter() - t0
    l10, w = cost(inputs, output, sd, path)
    return dict(log10_flops=l10, log2_width=w, wall=wall, ssa_path=path, ncalls=ncalls)


def run_omeco_defaut(name, budget, seed, cap):
    inputs, output, sd = load(name)
    ixs, o, sz = relabel(inputs, output, sd)
    t0 = time.perf_counter()
    tree = omeco.optimize_code(ixs, o, sz, omeco.TreeSA())
    path = tree_to_ssa(tree, len(inputs))
    wall = time.perf_counter() - t0
    l10, w = cost(inputs, output, sd, path)
    return dict(log10_flops=l10, log2_width=w, wall=wall, ssa_path=path, ncalls=1)


def main():
    tool = sys.argv[1]
    data = json.load(open(OUT)) if os.path.exists(OUT) else {"versions": {}, "runs": {}}
    data["versions"].update(salvatore=salvatore.__version__ if hasattr(salvatore, "__version__") else "0.2.0", omeco=omeco.__version__)
    if tool == "omeco_defaut":
        fn, budgets, nseeds = run_omeco_defaut, [0.0], 1
    else:
        fn, budgets, nseeds = {"salvatore": run_salvatore, "omeco": run_omeco}[tool], BUDGETS, NSEEDS
    for b in budgets:
        for name in GRAPHS:
            key = f"{tool}|{name}|{b}"
            if key in data["runs"]:
                continue
            wait_idle()
            cap = cap_of(name)
            runs = []
            for s in range(nseeds):
                r = fn(name, b, s, cap)
                r["seed"] = s
                r["over_cap"] = r["log2_width"] > cap + 1e-9
                runs.append(r)
            data["runs"][key] = dict(tool=tool, graph=name, budget=b, cap=cap, runs=runs)
            json.dump(data, open(OUT + ".tmp", "w"))
            os.replace(OUT + ".tmp", OUT)
            print(key, "med l10 %.3f" % sorted(r["log10_flops"] for r in runs)[len(runs) // 2],
                  "wall med %.2f" % sorted(r["wall"] for r in runs)[len(runs) // 2], flush=True)


main()
