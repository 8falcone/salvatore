"""Contrôle croisé cotengra : meilleur arbre de chaque (outil, graphe, budget). PYTHONPATH=pyref/lib requis."""
import json, math, sys, os
import cotengra as ct
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data = json.load(open(f"{ROOT}/bench/omeco_runs.json"))
res = []; best_paths = {}
for key, s in data["runs"].items():
    b = min(s["runs"], key=lambda r: (r["over_cap"], r["log10_flops"]))
    best_paths[key] = b["ssa_path"]
    g = json.load(open(f"{ROOT}/bench/graphs/{s['graph']}.json"))
    tree = ct.ContractionTree.from_path(g["inputs"], g["output"], g["size_dict"], ssa_path=[tuple(p) for p in b["ssa_path"]])
    c = tree.contraction_cost()
    w = tree.contraction_width()
    dl = abs(math.log10(c) - b["log10_flops"]); dw = abs(w - b["log2_width"])
    res.append(dict(key=key, ct_log10=math.log10(c), ours_log10=b["log10_flops"], ct_width=w, ours_width=b["log2_width"], dlog10=dl, dwidth=dw, ok=dl < 1e-9 and dw < 1e-9))
json.dump(dict(cotengra=ct.__version__ if hasattr(ct, "__version__") else "0.8.4", results=res, all_ok=all(r["ok"] for r in res)), open(f"{ROOT}/bench/omeco_crosscheck.json", "w"), indent=1)
json.dump(best_paths, open(f"{ROOT}/bench/omeco_best_paths.json", "w"))
print(len(res), "arbres, tous concordants :", all(r["ok"] for r in res), "ecart max log10 %.2e largeur %.2e" % (max(r["dlog10"] for r in res), max(r["dwidth"] for r in res)))
