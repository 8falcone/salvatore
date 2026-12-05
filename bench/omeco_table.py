"""Tableaux, critère et verdict, calculés depuis bench/omeco_runs.json. Écrit OMECO-RESULTATS.md (+ en-tête de bench/omeco_entete.md)."""
import json, os, statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(f"{ROOT}/bench/omeco_runs.json"))
GR = ["qaoa40_p2", "qaoa60_p2", "syc5x5_d12", "syc6x6_d12", "chem1", "chem2", "qaoa50_hold", "syc5x6_hold", "chem_hold"]
k = lambda r: (r["over_cap"], r["log10_flops"])
def stats(tool, g, b):
    s = D["runs"].get(f"{tool}|{g}|{b}")
    if not s: return None
    rs = sorted(s["runs"], key=k)
    med = rs[len(rs) // 2]  # médiane au sens du classement (arbres hors plafond derrière)
    return dict(med=med["log10_flops"], best=rs[0]["log10_flops"], medw=statistics.median(r["log2_width"] for r in rs),
                viol=sum(r["over_cap"] for r in rs), n=len(rs), wall=statistics.median(r["wall"] for r in rs),
                wallmax=max(r["wall"] for r in rs), over=sum(r["wall"] > b * 1.05 for r in rs), cap=s["cap"],
                calls=statistics.median(r.get("ncalls", 1) for r in rs), medviol=med["over_cap"])
L = []
verd = []
for b in (1.0, 10.0):
    L.append(f"### Budget {b:g} s (médianes sur 11 exécutions, log10 flops)\n")
    L.append("| graphe | salv méd | OMECO méd | écart (salv moins OMECO) | salv meilleur | OMECO meilleur | larg. méd salv | larg. méd OMECO | plafond | viol. salv | viol. OMECO | temps méd salv (s) | temps méd OMECO (s) | appels OMECO méd | exéc. OMECO > 1,05 x budget |")
    L.append("|" + "---|" * 15)
    gaps = []
    for g in GR:
        s, o = stats("salvatore", g, b), stats("omeco", g, b)
        if not s or not o: continue
        gap = s["med"] - o["med"]; gaps.append(gap)
        L.append(f"| {g} | {s['med']:.3f}{'*' if s['medviol'] else ''} | {o['med']:.3f}{'*' if o['medviol'] else ''} | {gap:+.3f} | {s['best']:.3f} | {o['best']:.3f} | {s['medw']:.2f} | {o['medw']:.2f} | {s['cap']:.2f} | {s['viol']}/{s['n']} | {o['viol']}/{o['n']} | {s['wall']:.2f} | {o['wall']:.2f} | {o['calls']:.0f} | {o['over']}/{o['n']} |")
    L.append("\n(* : la médiane est un arbre au-dessus du plafond.)\n")
    if len(gaps) == 9:
        nle = sum(x <= 0 for x in gaps); mean = sum(gaps) / 9
        if nle >= 7 and mean <= -0.05: v = "salvatore plus rapide qu'OMECO à ce budget : AUTORISÉ"
        elif -0.05 <= mean <= 0.05: v = "comparable : aucune phrase de supériorité"
        else: v = "OMECO est meilleur (ou la condition des 7 sur 9 n'est pas tenue)" if mean > 0.05 or nle < 7 else "indéterminé"
        verd.append(f"VERDICT budget {b:g} s : écart <= 0 sur {nle}/9 graphes, écart moyen {mean:+.4f} -> {v}")
    else:
        verd.append(f"VERDICT budget {b:g} s : données incomplètes ({len(gaps)}/9)")
L.append("### Référence OMECO par défaut (un appel, TreeSA() et ScoreFunction() par défaut, sans budget)\n")
L.append("| graphe | log10 flops | largeur log2 | plafond | au-dessus du plafond | temps (s) |"); L.append("|---|---|---|---|---|---|")
for g in GR:
    s = D["runs"].get(f"omeco_defaut|{g}|0.0")
    if s:
        r = s["runs"][0]; L.append(f"| {g} | {r['log10_flops']:.3f} | {r['log2_width']:.2f} | {s['cap']:.2f} | {'OUI' if r['over_cap'] else 'non'} | {r['wall']:.2f} |")
L.append("\n### Verdict (calculé par bench/omeco_table.py)\n")
L += ["    " + v for v in verd]
cc = f"{ROOT}/bench/omeco_crosscheck.json"
L.append("\n### Contrôle croisé cotengra\n")
if os.path.exists(cc):
    c = json.load(open(cc))
    L.append(f"{len(c['results'])} meilleurs arbres recontrôlés par ContractionTree.from_path (cotengra {c['cotengra']}) : concordance à 1e-9 sur contraction_cost (log10) et contraction_width : {'OUI, tous' if c['all_ok'] else 'NON'}. Écart max log10 {max(r['dlog10'] for r in c['results']):.2e}, largeur {max(r['dwidth'] for r in c['results']):.2e}.")
    if not c["all_ok"]:
        for r in c["results"]:
            if not r["ok"]: L.append(f"- ÉCART : {r['key']} {r}")
else:
    L.append("(non exécuté)")
head = open(f"{ROOT}/bench/omeco_entete.md").read() if os.path.exists(f"{ROOT}/bench/omeco_entete.md") else ""
open(f"{ROOT}/OMECO-RESULTATS.md", "w").write(head + "\n## Résultats (générés)\n\n" + "\n".join(L) + "\n")
print("\n".join(verd))
