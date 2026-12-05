# Résultats du banc salvatore contre OMECO (05/12/2026)

Protocole : `OMECO-PROTOCOLE.md`, non modifié. Tableaux, verdict et contrôle croisé sont générés par `bench/omeco_table.py` depuis `bench/omeco_runs.json`. Script du banc : `bench/omeco_bench.py` (lancé par `bench/omeco_session.sh`), convertisseur : `bench/omeco_conv.py`, contrôle croisé : `bench/omeco_crosscheck.py` (meilleurs chemins : `bench/omeco_best_paths.json`).

## Versions
- salvatore 0.2.0 (module Python installé en éditable dans `.venv`, état du dépôt au commit e5b2f3e), rejoué dans la même session.
- OMECO 0.2.6, construit depuis le sdist PyPI (`pip install --no-binary omeco omeco==0.2.6`, sans incident, compilé avec zigcc).
- cotengra 0.8.4 (`pyref/lib`) pour le contrôle croisé.

## Méthode d'OMECO (mesurée)
- Aucun paramètre de temps limite, aucun paramètre de graine. Boucle « à tout moment » du protocole : appels successifs de `TreeSA(ntrials=8, score=ScoreFunction(sc_target=plafond))`, autres réglages par défaut (niters=50, betas par défaut), meilleur arbre gardé (classé d'abord sous le plafond, puis tc d'OMECO). Conversion arbre vers chemin SSA et recalcul du coût par `salvatore.contraction_cost` dans le chronomètre.
- Les essais de TreeSA sont parallèles (rayon) : mesuré, 6,9 à 7,4 cœurs occupés avec ntrials=8 (temps CPU / temps réel), 8 fils utiles ; avec ntrials=10 (défaut) l'occupation tombe à 5 cœurs (10 essais sur 8 cœurs).
- Convention : `tc` d'OMECO = log2 des flops, identique à la nôtre (écart < 1e-9 sur 494 arbres aléatoires) ; son `sc` = log2 de la plus grande taille parmi les entrées ET les intermédiaires, le nôtre ne compte que les intermédiaires. Ici le plafond dépasse toute entrée (4 pour les réseaux de qubits, 20,75 au plus pour chem), donc les deux conventions coïncident sur les arbres comparés. Convertisseur validé sur réseaux aléatoires (chemins acceptés par `contraction_cost`, tc et sc égaux à OMECO) ; il ne gère que les réseaux sans indice pendant (OMECO traite autrement les indices apparaissant dans un seul tenseur et hors sortie), propriété vérifiée vraie pour les 9 graphes.

## Écarts au protocole (05/12/2026)
1. **Pas de graine pour OMECO** : l'API n'en offre pas. « Graine différente à chaque appel » est impossible ; chaque appel est aléatoire par défaut (les résultats varient d'un appel à l'autre, constaté). Les 11 exécutions d'OMECO sont 11 répétitions indépendantes, non des graines 0 à 10.
2. **Dépassement du budget à 1 s** : le premier appel de TreeSA est indispensable et ne peut pas être borné (pas de temps limite, et la règle du protocole suppose une durée précédente). Sur 6 graphes (qaoa40_p2, qaoa60_p2, syc5x5_d12, syc6x6_d12, qaoa50_hold, syc5x6_hold) un seul appel dure 2,9 à 7,9 s en médiane, soit jusqu'à 8 fois le budget de 1 s. Le temps réel est rapporté (colonne dédiée). Cela AVANTAGE OMECO au budget de 1 s : la comparaison à 1 s n'est pas à temps égal.
3. **ntrials = 8** (nombre de fils, comme le protocole le prescrit) et non 10 (défaut de `TreeSA()`) pour la boucle ; la référence « par défaut complet » utilise `TreeSA()` et `ScoreFunction()` tels quels (ntrials=10, sc_target=20 : donc sans plafond de largeur propre au graphe).
4. Le plafond d'OMECO est une pénalité douce (`sc_target`), non une contrainte dure ; le contrôle de plafond est fait après coup sur nos largeurs recalculées (aucune violation observée, ni côté salvatore).
5. Contrôle de CPU propre : `ps` avant chaque série ; premier jet du banc interrompu et relancé de zéro (le garde comptait son propre processus), aucune donnée du premier jet conservée.
6. Médiane et classement : exécutions classées par (hors plafond, log10 flops) puis élément médian (rang 6 sur 11), jamais le seul meilleur.

## Résultats (générés)

### Budget 1 s (médianes sur 11 exécutions, log10 flops)

| graphe | salv méd | OMECO méd | écart (salv moins OMECO) | salv meilleur | OMECO meilleur | larg. méd salv | larg. méd OMECO | plafond | viol. salv | viol. OMECO | temps méd salv (s) | temps méd OMECO (s) | appels OMECO méd | exéc. OMECO > 1,05 x budget |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qaoa40_p2 | 7.615 | 7.613 | +0.002 | 7.612 | 7.612 | 19.00 | 19.00 | 19.00 | 0/11 | 0/11 | 1.00 | 2.88 | 1 | 11/11 |
| qaoa60_p2 | 9.277 | 9.176 | +0.101 | 9.222 | 9.166 | 24.00 | 24.00 | 24.00 | 0/11 | 0/11 | 1.00 | 4.67 | 1 | 11/11 |
| syc5x5_d12 | 9.055 | 9.053 | +0.002 | 9.053 | 9.053 | 23.00 | 23.00 | 23.00 | 0/11 | 0/11 | 1.00 | 5.02 | 1 | 11/11 |
| syc6x6_d12 | 11.407 | 11.203 | +0.204 | 11.290 | 11.196 | 30.00 | 30.00 | 30.00 | 0/11 | 0/11 | 1.01 | 7.92 | 1 | 11/11 |
| chem1 | 9.060 | 9.060 | -0.000 | 9.060 | 9.060 | 23.17 | 23.17 | 23.17 | 0/11 | 0/11 | 1.00 | 0.95 | 4 | 0/11 |
| chem2 | 12.103 | 12.103 | +0.000 | 12.103 | 12.103 | 33.92 | 33.92 | 33.92 | 0/11 | 0/11 | 1.00 | 0.94 | 2 | 0/11 |
| qaoa50_hold | 8.846 | 8.529 | +0.317 | 8.830 | 8.529 | 22.00 | 23.00 | 23.00 | 0/11 | 0/11 | 1.00 | 4.39 | 1 | 11/11 |
| syc5x6_hold | 9.832 | 9.654 | +0.179 | 9.694 | 9.649 | 25.00 | 25.00 | 26.00 | 0/11 | 0/11 | 1.00 | 6.12 | 1 | 11/11 |
| chem_hold | 9.694 | 9.694 | +0.000 | 9.694 | 9.694 | 23.75 | 23.75 | 23.75 | 0/11 | 0/11 | 1.00 | 0.89 | 3 | 0/11 |

(* : la médiane est un arbre au-dessus du plafond.)

### Budget 10 s (médianes sur 11 exécutions, log10 flops)

| graphe | salv méd | OMECO méd | écart (salv moins OMECO) | salv meilleur | OMECO meilleur | larg. méd salv | larg. méd OMECO | plafond | viol. salv | viol. OMECO | temps méd salv (s) | temps méd OMECO (s) | appels OMECO méd | exéc. OMECO > 1,05 x budget |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qaoa40_p2 | 7.613 | 7.613 | +0.000 | 7.612 | 7.612 | 19.00 | 19.00 | 19.00 | 0/11 | 0/11 | 10.00 | 8.27 | 3 | 0/11 |
| qaoa60_p2 | 9.212 | 9.166 | +0.046 | 9.169 | 9.166 | 24.00 | 24.00 | 24.00 | 0/11 | 0/11 | 10.00 | 8.37 | 2 | 0/11 |
| syc5x5_d12 | 9.053 | 9.053 | -0.000 | 9.053 | 9.053 | 23.00 | 23.00 | 23.00 | 0/11 | 0/11 | 10.00 | 8.05 | 2 | 0/11 |
| syc6x6_d12 | 11.330 | 11.234 | +0.096 | 11.268 | 11.202 | 30.00 | 30.00 | 30.00 | 0/11 | 0/11 | 10.01 | 7.17 | 1 | 0/11 |
| chem1 | 9.060 | 9.060 | -0.000 | 9.060 | 9.060 | 23.17 | 23.17 | 23.17 | 0/11 | 0/11 | 10.00 | 9.91 | 44 | 0/11 |
| chem2 | 12.103 | 12.103 | +0.000 | 12.103 | 12.103 | 33.92 | 33.92 | 33.92 | 0/11 | 0/11 | 10.00 | 9.73 | 21 | 0/11 |
| qaoa50_hold | 8.822 | 8.529 | +0.293 | 8.585 | 8.529 | 22.00 | 23.00 | 23.00 | 0/11 | 0/11 | 10.00 | 7.50 | 2 | 0/11 |
| syc5x6_hold | 9.788 | 9.660 | +0.128 | 9.754 | 9.649 | 25.00 | 25.00 | 26.00 | 0/11 | 0/11 | 10.01 | 5.83 | 1 | 0/11 |
| chem_hold | 9.694 | 9.694 | +0.000 | 9.694 | 9.694 | 23.75 | 23.75 | 23.75 | 0/11 | 0/11 | 10.00 | 9.82 | 34 | 0/11 |

(* : la médiane est un arbre au-dessus du plafond.)

### Référence OMECO par défaut (un appel, TreeSA() et ScoreFunction() par défaut, sans budget)

| graphe | log10 flops | largeur log2 | plafond | au-dessus du plafond | temps (s) |
|---|---|---|---|---|---|
| qaoa40_p2 | 7.612 | 19.00 | 19.00 | non | 5.47 |
| qaoa60_p2 | 9.655 | 23.00 | 24.00 | non | 8.77 |
| syc5x5_d12 | 9.053 | 23.00 | 23.00 | non | 7.85 |
| syc6x6_d12 | 12.409 | 30.00 | 30.00 | non | 11.65 |
| chem1 | 9.146 | 22.17 | 23.17 | non | 0.29 |
| chem2 | 12.815 | 31.17 | 33.92 | non | 0.61 |
| qaoa50_hold | 9.053 | 20.00 | 23.00 | non | 6.89 |
| syc5x6_hold | 9.946 | 25.00 | 26.00 | non | 10.91 |
| chem_hold | 9.761 | 23.75 | 23.75 | non | 0.44 |

### Verdict (calculé par bench/omeco_table.py)

    VERDICT budget 1 s : écart <= 0 sur 3/9 graphes, écart moyen +0.0894 -> OMECO est meilleur (ou la condition des 7 sur 9 n'est pas tenue)
    VERDICT budget 10 s : écart <= 0 sur 4/9 graphes, écart moyen +0.0624 -> OMECO est meilleur (ou la condition des 7 sur 9 n'est pas tenue)

### Contrôle croisé cotengra

45 meilleurs arbres recontrôlés par ContractionTree.from_path (cotengra 0.8.4) : concordance à 1e-9 sur contraction_cost (log10) et contraction_width : OUI, tous. Écart max log10 0.00e+00, largeur 7.11e-15.
