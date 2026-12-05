"""Contrôle croisé : recalcule par cotengra le coût de l'arbre greedy exporté par Rust."""
import json, glob, os, sys
import cotengra as ctg

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = []
ok_all = True
for gp in sorted(glob.glob(f"{root}/bench/graphs/*.json")):
    name = os.path.basename(gp)[:-5]
    g = json.load(open(gp))
    r = json.load(open(f"{root}/bench/rust_paths/{name}.json"))
    ssa = [tuple(p) for p in r["ssa_path"]]
    tree = ctg.ContractionTree.from_path(g["inputs"], g["output"], g["size_dict"], ssa_path=ssa)
    c_log10 = float(__import__("math").log10(tree.contraction_cost()))
    c_w = float(tree.contraction_width())
    ok = abs(c_log10 - r["log10_flops"]) < 1e-9 and abs(c_w - r["log2_width"]) < 1e-9
    ok_all &= ok
    out.append(dict(graph=name, rust_log10_flops=r["log10_flops"], cotengra_log10_flops=c_log10,
                    rust_log2_width=r["log2_width"], rust_log2_width_with_inputs=r["log2_width_with_inputs"],
                    cotengra_log2_width=c_w, concordent=bool(ok)))
    print(f"{name:<12} log10: rust {r['log10_flops']:.9f} cotengra {c_log10:.9f} | log2 width: rust {r['log2_width']:.6f} (avec entrées {r['log2_width_with_inputs']:.6f}) cotengra {c_w:.6f} | {'OK' if ok else 'DIFFERENT'}")
json.dump(dict(cotengra_version=ctg.__version__, results=out), open(f"{root}/bench/crosscheck.json", "w"), indent=1)
if not os.path.exists(f"{root}/bench/rust_paths/cycle3_rapide.json"): sys.exit(0 if ok_all else 1)

# Cycle 3 : meilleur arbre Rapide du pipeline (glouton + reconfiguration), par graphe, recalculé par cotengra.
import math
p = f"{root}/bench/rust_paths/cycle3_rapide.json"
if os.path.exists(p):
    rg = json.load(open(p))
    ok2 = True
    for name, r in sorted(rg.items()):
        g = json.load(open(f"{root}/bench/graphs/{name}.json"))
        tree = ctg.ContractionTree.from_path(g["inputs"], g["output"], g["size_dict"], ssa_path=[tuple(x) for x in r["ssa_path"]])
        l10, w = math.log10(tree.contraction_cost()), float(tree.contraction_width())
        ok = abs(l10 - r["log10_flops"]) < 1e-9 and abs(w - r["log2_width"]) < 1e-9
        ok2 &= ok
        print(f"cycle3 Rapide {name:<12} log10: rust {r['log10_flops']:.9f} cotengra {l10:.9f} | log2: rust {r['log2_width']:.6f} cotengra {w:.6f} | {'OK' if ok else 'DIFFERENT'}")
    sys.exit(0 if (ok_all and ok2) else 1)
