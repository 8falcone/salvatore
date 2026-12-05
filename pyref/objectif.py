"""Tableau d'objectif du cycle 5, recalculé SANS relancer Rust : médianes Rust de bench/cycle5_seeds.json (11 graines)
contre les cibles cotengra pleine puissance à 3 graines (bench/cotengra_full_seeds.json) puis à 5 graines
(bench/cotengra_full_seeds5.json). Règle : médiane Rust <= cible + 0,05 ; circuits au Lourd, chimie au Rapide.
Le plafond de RAM du banc reste celui des 3 graines ; on signale tout graphe dont la largeur médiane change à 5 graines.
Usage : python3 pyref/objectif.py
"""
import json, os, statistics
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rust = json.load(open(f"{root}/bench/cycle5_seeds.json"))
c3 = json.load(open(f"{root}/bench/cotengra_full_seeds.json"))["graphs"]
c5p = f"{root}/bench/cotengra_full_seeds5.json"
c5 = json.load(open(c5p))["graphs"] if os.path.exists(c5p) else None
train = ["qaoa40_p2", "qaoa60_p2", "syc5x5_d12", "syc6x6_d12", "chem1", "chem2"]
hold = ["qaoa50_hold", "syc5x6_hold", "chem_hold"]
def med(g, bn, key="l10"):
    return statistics.median(rust[f"{g}|rust cycle5 {bn}"][key])
def table(c, nom):
    print(f"CIBLES cotengra pleine puissance, {nom}")
    for titre, gs in (("ENTRAINEMENT", train), ("HOLDOUT", hold)):
        ok = 0
        print(" ", titre)
        for g in gs:
            bn = "Rapide" if g.startswith("chem") else "Lourd"
            cible = statistics.median(r["log10_flops"] for r in c[g]["runs"].values())
            n = len(c[g]["runs"])
            gap = med(g, bn) - cible
            a = gap <= 0.05 + 1e-12
            ok += a
            print(f"    {g:<13} {bn:<7} médiane Rust {med(g, bn):.3f} cible {cible:.3f} (n={n}) écart {gap:+.3f} : {'ATTEINT' if a else 'NON ATTEINT'}")
        print(f"    => {ok} atteints sur {len(gs)}")
table(c3, "3 graines (source du plafond de RAM)")
if c5:
    table(c5, "5 graines")
    print("CHANGEMENT DE LA MEDIANE A 5 GRAINES (log10 flops, log2 largeur) :")
    for g in train + hold:
        a3 = (statistics.median(r["log10_flops"] for r in c3[g]["runs"].values()), statistics.median(r["log2_size"] for r in c3[g]["runs"].values()))
        a5 = (statistics.median(r["log10_flops"] for r in c5[g]["runs"].values()), statistics.median(r["log2_size"] for r in c5[g]["runs"].values()))
        flag = "  <- LARGEUR CHANGE" if abs(a5[1] - a3[1]) > 1e-9 else ""
        print(f"    {g:<13} flops {a3[0]:.3f} -> {a5[0]:.3f} ({a5[0]-a3[0]:+.3f})  largeur {a3[1]:.2f} -> {a5[1]:.2f}{flag}")
        print(f"        graines 5 : " + ", ".join(f"{s}:{r['log10_flops']:.3f}/{r['log2_size']:.0f}" for s, r in sorted(c5[g]["runs"].items())))
