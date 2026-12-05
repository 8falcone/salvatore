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
sys.exit(0 if ok_all else 1)
