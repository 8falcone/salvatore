# RESEARCH_LOG tensor-opt

## Phase 1, 2026-12-05 : socle, vérificateur, baseline greedy, juge cotengra

Tout chiffre de cette entrée sort d'une exécution réelle (fichiers `bench/bench_output.txt`, `bench/cotengra_ref.json`, `bench/crosscheck.json`). Ce qui est supposé est signalé comme tel.

### Environnement (mesuré)
- Rust : cargo 1.100.1, édition de liens par `/home/jules/bin/zigcc` (pas de gcc), `target-cpu=native`. Crates pur Rust : rand 0.8, rand_chacha 0.3, serde, serde_json.
- Python 3.13, installation par `pip --target pyref/lib` : cotengra 0.8.4, opt_einsum 3.4.0, numpy 2.5.5, kahypar 1.3.7.
- Machine : 8 cœurs. Aucune ligne de Python dans le binaire Rust.

### Conventions de coût
- Coût : somme, sur chaque contraction, du produit des dimensions de l'union des indices des deux enfants (convention de `ContractionTree.contraction_cost()` de cotengra, sans facteur 2). Calculé en f64, affiché en log10.
- Pic mémoire : log2 de la plus grande taille parmi les intermédiaires, racine comprise, tenseurs d'entrée exclus. C'est `contraction_width()` de cotengra : vérifié sur le cas A(2x3) B(3x4) C(4x5), où cotengra rend log2(10) = 3,3219 et non log2(20) pour l'entrée C. Le code Rust expose aussi `log2_width_with_inputs`, non utilisé dans les tableaux.
- Règle des indices d'un nœud : indices des feuilles du sous-arbre qui sont ouverts ou présents dans un tenseur hors du sous-arbre (gère les hyperarêtes).
- Temps d'optimisation : `Instant` autour de `greedy_ssa` seul côté Rust ; côté cotengra, temps mural de `HyperOptimizer.search` (inclut sa reconfiguration locale par défaut) ou de `oe.paths.greedy`.

### Contrôle croisé Rust / cotengra (mesuré, `pyref/crosscheck.py`)
L'arbre greedy exporté par Rust (chemin SSA) est rechargé par `ContractionTree.from_path(..., ssa_path=...)`. Les deux concordent à 1e-9 sur les six graphes, du premier coup, aucune différence de convention à corriger :

| graphe | log10(flops) Rust | log10(flops) cotengra | log2(taille) Rust | log2(taille) cotengra |
|---|---|---|---|---|
| chem1 | 10.717157507 | 10.717157507 | 25.169925 | 25.169925 |
| chem2 | 15.238592607 | 15.238592607 | 36.339850 | 36.339850 |
| qaoa40_p2 | 11.479142861 | 11.479142861 | 26.000000 | 26.000000 |
| qaoa60_p2 | 16.051698901 | 16.051698901 | 38.000000 | 38.000000 |
| syc5x5_d12 | 14.175580462 | 14.175580462 | 34.000000 | 34.000000 |
| syc6x6_d12 | 21.072527330 | 21.072527330 | 49.000000 | 49.000000 |

Contrôles de ce contrôle : (1) le chemin inverse, le vérificateur Rust recalculant le coût des arbres rendus par cotengra (hyper et opt_einsum), concorde sur les 12 arbres (fin du tableau de `bench`) ; (2) contrôle négatif : en altérant d'une unité une dimension du `size_dict`, cotengra rend 10.718114528 au lieu de 10.717157507 sur chem1, donc le contrôle sait dire non.

### Les six graphes (générés par le code, `src/generators.rs`, aucune constante propre à un graphe)
Chaque circuit : un tenseur rang 1 par état initial et par projection finale, une porte = un tenseur, pas d'absorption de rangs 1 ou 2, dimension 2, amplitude fermée (aucun indice ouvert).
- `qaoa40_p2` : graphe 3-régulier aléatoire sur 40 sommets (appariement avec reprise, seed 4001), p = 2, 320 tenseurs, 400 indices. Structure : H, puis p fois (RZZ rang 4 par arête, RX par qubit), projection. Choix p = 2 (supposé raisonnable, non optimisé) : coût non trivial mais calculable.
- `qaoa60_p2` : idem sur 60 sommets, seed 6001, p = 2, 480 tenseurs, 600 indices.
- `syc5x5_d12` : grille 5x5, profondeur 12, 495 tenseurs, 590 indices. Par cycle : porte 1 qubit sur chaque qubit, puis portes 2 qubits sur un des motifs A, B (arêtes horizontales, colonnes paires ou impaires) et C, D (verticales, lignes paires ou impaires), séquence ABCDCDAB répétée ; une dernière couche 1 qubit avant la projection. Les tenseurs 1 qubit ne sont pas aléatoires en valeur : seule la structure est modélisée, les valeurs n'influent pas sur le coût.
- `syc6x6_d12` : grille 6x6, même construction, 720 tenseurs, 864 indices.
- `chem1` : synthétique « chimie quantique », seed 7001, 20 tenseurs, 46 indices, degré moyen 4 sur les liaisons (arbre couvrant aléatoire puis paires ajoutées), 3 hyperarêtes (indice partagé par 3 tenseurs), 3 indices ouverts, dimensions tirées dans {2,2,3,4,4,8,16}.
- `chem2` : idem, seed 7002, 30 tenseurs, 67 indices, 4 hyperarêtes, 3 ouverts.
Les paramètres chimie ont été réglés (essais avec une commande d'exploration temporaire, supprimée) pour que le greedy tombe vers log10(flops) 11 à 15. Un premier essai (24 et 36 tenseurs, degré 6) donnait log10 28 et 70 bits de mémoire : rejeté. Ce réglage a regardé le greedy Rust, pas cotengra.

### Tableau de référence (`cargo run --release -- bench`, mesuré)
```
graphe       tenseurs  indices  méthode                    log10(flops)  log2(RAM)   temps (ms)
qaoa40_p2        320      400  rust greedy min-flops            11.479      26.00         0.77
qaoa40_p2        320      400  cotengra hyper (kahypar)          7.688      19.00     63471.90
qaoa40_p2        320      400  opt_einsum greedy                10.201      27.00        15.01
qaoa60_p2        480      600  rust greedy min-flops            16.052      38.00         1.04
qaoa60_p2        480      600  cotengra hyper (kahypar)          9.314      24.00    139337.22
qaoa60_p2        480      600  opt_einsum greedy                12.365      28.00        31.11
syc5x5_d12       495      590  rust greedy min-flops            14.176      34.00         0.92
syc5x5_d12       495      590  cotengra hyper (kahypar)          9.064      23.00    103803.48
syc5x5_d12       495      590  opt_einsum greedy                11.747      27.00        24.63
syc6x6_d12       720      864  rust greedy min-flops            21.073      49.00         1.38
syc6x6_d12       720      864  cotengra hyper (kahypar)         11.385      30.00    169900.04
syc6x6_d12       720      864  opt_einsum greedy                18.677      45.00        41.02
chem1             20       46  rust greedy min-flops            10.717      25.17         0.10
chem1             20       46  cotengra hyper (kahypar)          9.060      23.17      2393.04
chem1             20       46  opt_einsum greedy                 9.969      25.58         1.94
chem2             30       67  rust greedy min-flops            15.239      36.34         0.16
chem2             30       67  cotengra hyper (kahypar)         12.103      33.92      4350.20
chem2             30       67  opt_einsum greedy                15.757      37.17         3.56
```
Lecture mesurée : sur les six graphes, le greedy min-flops Rust est en retard de 1,7 à 9,7 ordres de grandeur en flops sur cotengra hyper (écarts : qaoa40 3,8 ; qaoa60 6,7 ; syc5x5 5,1 ; syc6x6 9,7 ; chem1 1,7 ; chem2 3,1) et est aussi en retard sur opt_einsum greedy en flops sur cinq graphes (écarts 1,3 ; 3,7 ; 2,4 ; 2,4 ; 0,7) ; il ne le bat en flops que sur chem2 (15,239 contre 15,757). En RAM il fait mieux qu'opt_einsum greedy sur qaoa40 (26 contre 27), chem1 et chem2, moins bien sur qaoa60, syc5x5 et syc6x6. Les temps greedy sont de l'ordre de la milliseconde.

### Configuration cotengra (mesurée, `bench/cotengra_ref.json`, méta)
- `HyperOptimizer(max_repeats=128, parallel=8, seed=0, minimize="flops", progbar=False)`, réglages par défaut pour le reste.
- Méthodes réellement utilisées : `greedy` et `kahypar` (liste par défaut de cotengra 0.8.4). kahypar 1.3.7 s'est bien installé et a servi : répartition des 128 essais par graphe, par exemple qaoa40 52 greedy et 76 kahypar. Dans chaque cas le meilleur arbre vient d'un essai kahypar. Optimiseur d'hyperparamètres par défaut : `sbplx` (ni cmaes ni optuna installés).
- Par défaut cotengra applique aussi sa reconfiguration locale de sous-arbres (`reconf_opts='auto'`) : le temps et la qualité cotengra incluent cette étape, que le greedy Rust n'a pas.
- Second repère : `opt_einsum.paths.greedy`.

### Vérité terrain numérique et tests (mesurés, 12 tests verts, `cargo test --release`)
- Contraction dense f64, tenseurs seedés, 5 petits réseaux dont 3 à hyperarête et 2 à indices ouverts (et 1 sans). Greedy, arbre aléatoire et einsum naïf par sommation directe concordent à moins de 1e-6 en relatif.
- Contrôles positifs : règle de contraction fausse (somme des indices partagés par la paire, hyperarêtes et ouverts ignorés) et tenseur altéré d'une valeur sont tous deux détectés par la comparaison ; la comparaison ne se plaint pas sur le cas identique.
- Le vérificateur rejette : feuille dupliquée, nœud partagé (feuille manquante), nœud orphelin, indice de nœud faux, racine portant un indice non ouvert, racine ayant perdu un indice ouvert, cycle, feuille avec enfant, nœud unaire, racine hors plage ; le constructeur SSA rejette chemins trop courts, ids réutilisés, paire (a,a).
- `cargo clippy --release --all-targets` sans avertissement du code (il reste un avertissement de l'éditeur de liens zigcc sur l'option d'optimisation, sans rapport).

### Limites et points supposés
- Les arbres cotengra sont issus d'un seul run parallèle sans garantie de reproductibilité bit à bit malgré `seed=0` : les temps et peut-être les arbres varient d'une exécution à l'autre (non mesuré, une seule exécution).
- Les temps cotengra et Rust ne sont pas comparables à budget égal : le greedy Rust fait un seul passage, cotengra 128 essais plus reconfiguration sur 8 processus.
- La vérité numérique porte sur de petits réseaux ; les six graphes du banc ne sont pas contractés (trop gros), leur coût vient de la formule, validée par cotengra.
- Le greedy utilise le critère du coût de la paire (produit des dimensions de l'union), non le critère de réduction de taille de cotengra et opt_einsum.
- Le choix p = 2 et les paramètres chimie sont des choix de taille, pas des cas issus de la littérature.
- Phase 2 non commencée (voir TODO.md).

## Phase 2, 2026-12-05 : graines holdout (écrites AVANT toute mesure)

Choix fait sans calculer le coût d'aucun optimiseur, par une règle mécanique : graines neuves jamais utilisées (les graines déjà employées sont 4001, 6001, 7001, 7002), prises dans la suite de l'entraînement.
- `qaoa50_hold` : QAOA p=2, graphe 3-régulier sur 50 sommets, seed 5001 (suite 4001, 6001).
- `chem_hold` : générateur chimie, seed 7003 (suite 7001, 7002), 25 tenseurs (entre 20 et 30), degré moyen 4, 3 hyperarêtes (entre 3 et 4, valeur basse retenue), 3 indices ouverts, mêmes dimensions {2,2,3,4,4,8,16}.
- `syc5x6_hold` : grille 5 lignes x 6 colonnes, profondeur 12. Le générateur Sycamore du projet est déterministe (aucune graine, seule la structure compte) : la nouveauté du holdout est la forme de grille 5x6, absente de l'entraînement.
Aucun de ces paramètres n'a été ajusté après coup.

## Phase 2, 2026-12-05 : garde-fous du banc (commit A)

Tout chiffre ci-dessous sort de `cargo run --release -- bench` (fichier `bench/bench_output.txt`) et de `python3 pyref/cotengra_ref.py all` (fichier `bench/cotengra_ref.json`).

### Ce qui a été ajouté
- Holdout `qaoa50_hold`, `syc5x6_hold`, `chem_hold` (graines ci-dessus), exportés avec les six autres (`generators::all_graphs`), marqués `*` dans le tableau. 400, 597 et 25 tenseurs.
- `pyref/cotengra_ref.py` : modes Rapide (`max_time=1.0`) et Lourd (`max_time=10.0`), `max_repeats=10**9`, `parallel=8`, graines 0 à 4, sur les neuf graphes. Le mode pleine puissance de la phase 1 (128 essais, graine 0) est inchangé : les six résultats de la phase 1 sont conservés tels quels dans le JSON, il a été lancé en plus sur les trois holdouts, une graine.
- Banc Rust : méthode à budget (graphe, budget, graine), 5 graines (0 à 4), médiane et meilleur de log10(flops) et de log2(taille) calculés séparément, temps réel médian, moyennes entraînement et holdout séparées, recalcul par le vérificateur Rust des 108 arbres cotengra (0 divergent). Dans ce commit la seule méthode Rust est le greedy de la phase 1 (déterministe, insensible au budget) ; les lignes « sans budget » du banc sont donc identiques entre graines et ne comptent pas.

### Mesures cotengra bridé : le budget n'est pas tenu
`max_time` de cotengra n'interrompt pas un essai en cours : le temps réel mesuré (démarrage du pool compris) dépasse le budget dès que les essais sont longs. Médianes du temps réel : Rapide 1,0 s sur chem1, chem2, chem_hold ; 3,1 s qaoa40 ; 4,2 s qaoa50_hold ; 5,8 s syc5x5 ; 7,3 s qaoa60 ; 8,4 s syc5x6_hold ; 8,5 s syc6x6. Lourd : 10,0 à 11,3 s. Pour qaoa50_hold au budget Lourd, certaines graines ne font que 2 ou 3 essais. Conséquence pour la comparaison à « budget égal » : cotengra Rapide dépense en réalité jusqu'à 8,5 s sur les grands graphes ; on le garde tel quel (règle : on note le dépassement) et on le dit à chaque comparaison.

### Tableau (greedy phase 1 et cotengra seulement)
```
(* = holdout ; l10 = log10(flops), l2 = log2(taille du plus grand intermédiaire) ; 5 graines, médiane et meilleur)
graphe       méthode                          l10 méd  l10 best   l2 méd  l2 best   temps ms   tirages/s
qaoa40_p2    rust greedy min-flops (ph.1)      11.479    11.479    26.00    26.00        1.1           -
qaoa40_p2    cotengra Rapide                    9.687     8.796    24.00    23.00     3132.1           -
qaoa40_p2    cotengra Lourd                     8.548     7.895    23.00    20.00    10275.0           -
qaoa40_p2    cotengra pleine puissance          7.688     7.688    19.00    19.00    63471.9           -
qaoa40_p2    opt_einsum greedy                 10.201    10.201    27.00    27.00       15.0           -

qaoa60_p2    rust greedy min-flops (ph.1)      16.052    16.052    38.00    38.00        1.1           -
qaoa60_p2    cotengra Rapide                   13.076    10.301    37.00    28.00     7322.2           -
qaoa60_p2    cotengra Lourd                    10.561    10.014    27.00    25.00    10567.7           -
qaoa60_p2    cotengra pleine puissance          9.314     9.314    24.00    24.00   139337.2           -
qaoa60_p2    opt_einsum greedy                 12.365    12.365    28.00    28.00       31.1           -

syc5x5_d12   rust greedy min-flops (ph.1)      14.176    14.176    34.00    34.00        1.2           -
syc5x5_d12   cotengra Rapide                   11.943     9.612    33.00    25.00     5793.7           -
syc5x5_d12   cotengra Lourd                     9.479     9.064    25.00    23.00    10634.1           -
syc5x5_d12   cotengra pleine puissance          9.064     9.064    23.00    23.00   103803.5           -
syc5x5_d12   opt_einsum greedy                 11.747    11.747    27.00    27.00       24.6           -

syc6x6_d12   rust greedy min-flops (ph.1)      21.073    21.073    49.00    49.00        2.1           -
syc6x6_d12   cotengra Rapide                   13.620    12.119    34.00    34.00     8469.8           -
syc6x6_d12   cotengra Lourd                    15.263    12.711    45.00    35.00    11325.5           -
syc6x6_d12   cotengra pleine puissance         11.385    11.385    30.00    30.00   169900.0           -
syc6x6_d12   opt_einsum greedy                 18.677    18.677    45.00    45.00       41.0           -

chem1        rust greedy min-flops (ph.1)      10.717    10.717    25.17    25.17        0.1           -
chem1        cotengra Rapide                    9.060     9.060    23.17    23.17     1024.6           -
chem1        cotengra Lourd                     9.060     9.060    23.17    23.17    10016.7           -
chem1        cotengra pleine puissance          9.060     9.060    23.17    23.17     2393.0           -
chem1        opt_einsum greedy                  9.969     9.969    25.58    25.58        1.9           -

chem2        rust greedy min-flops (ph.1)      15.239    15.239    36.34    36.34        0.1           -
chem2        cotengra Rapide                   12.110    12.103    33.92    33.92     1017.5           -
chem2        cotengra Lourd                    12.103    12.103    33.92    33.92    10028.8           -
chem2        cotengra pleine puissance         12.103    12.103    33.92    33.92     4350.2           -
chem2        opt_einsum greedy                 15.757    15.757    37.17    37.17        3.6           -

qaoa50_hold* rust greedy min-flops (ph.1)      17.763    17.763    42.00    42.00        0.9           -
qaoa50_hold* cotengra Rapide                   11.234     8.812    31.00    23.00     4229.0           -
qaoa50_hold* cotengra Lourd                    10.293     9.076    26.00    21.00    10301.9           -
qaoa50_hold* cotengra pleine puissance          8.777     8.777    23.00    23.00    91922.3           -
qaoa50_hold* opt_einsum greedy                 12.420    12.420    34.00    34.00       23.7           -

syc5x6_hold* rust greedy min-flops (ph.1)      15.078    15.078    37.00    37.00        1.1           -
syc5x6_hold* cotengra Rapide                   14.323    11.220    40.00    31.00     8430.2           -
syc5x6_hold* cotengra Lourd                    10.962    10.157    30.00    27.00    10255.6           -
syc5x6_hold* cotengra pleine puissance          9.816     9.816    26.00    26.00   112081.9           -
syc5x6_hold* opt_einsum greedy                 14.163    14.163    33.00    33.00       30.3           -

chem_hold*   rust greedy min-flops (ph.1)      11.969    11.969    28.34    28.34        0.2           -
chem_hold*   cotengra Rapide                    9.694     9.694    23.75    23.75     1020.0           -
chem_hold*   cotengra Lourd                     9.694     9.694    23.75    23.75    10018.8           -
chem_hold*   cotengra pleine puissance          9.694     9.694    23.75    23.75     3594.8           -
chem_hold*   opt_einsum greedy                  9.772     9.772    23.92    23.92        2.2           -

Moyennes de log10(flops) par méthode (médiane des graines ; entre parenthèses, meilleur des graines)
méthode                              entraînement (6)            holdout (3)
rust greedy min-flops (ph.1)      14.789 (14.789) n=6    14.937 (14.937) n=3
cotengra Rapide                   11.582 (10.332) n=6     11.750 (9.909) n=3
cotengra Lourd                    10.836 (10.141) n=6     10.316 (9.642) n=3
cotengra pleine puissance           9.769 (9.769) n=6      9.429 (9.429) n=3
opt_einsum greedy                 13.119 (13.119) n=6    12.118 (12.118) n=3
```

## Cycle 1, 2026-12-05 : glouton aléatoire à critère de réduction de taille (hypothèse écrite avant mesure)

**Hypothèse.** Le greedy min-flops de la phase 1 choisit mal : il minimise la taille de l'union des indices de la paire, donc ignore ce que la contraction libère. Le critère de cotengra et opt_einsum, `size(AB) - alpha*(size(A)+size(B))`, tiré avec bruit de Boltzmann (Gumbel) de température T et répété des milliers de fois en parallèle avec rayon, doit réduire fortement l'écart à cotengra. Attendu, énoncé avant mesure : baisse moyenne de log10(flops) supérieure à 0,05 sur l'entraînement au budget Rapide (seuil du record), sans doute de plusieurs ordres de grandeur sur les graphes de circuits ; objectif de débit : 1 000 à 10 000 tirages en moins de 500 ms.
**Réalisation.** `src/randgreedy.rs` (paramètres (alpha, T, graine), file de priorité de paires voisines, mise à jour incrémentale, compteur de porteurs par indice pour la taille du résultat avec hyperarêtes, abandon d'un tirage dont le coût cumulé dépasse le meilleur courant, bruit `-T*ln(-ln u)` ajouté à `signe(x)*ln(1+|x|)` du critère, documenté en tête du fichier), multi-start rayon à budget de temps ; `src/dp.rs` (optimum exhaustif par sous-ensembles, resservira au cycle 2). Plages initiales fixes : alpha uniforme dans [0,5 ; 2], T log-uniforme dans [0,02 ; 1].
**Verdict** : calculé par `bench`, voir plus bas.

### Cycle 1 : résultats (mesurés, `cargo run --release -- bench`, fichier `bench/bench_output.txt`)
Plages (alpha dans [0,5 ; 2], T dans [0,02 ; 1] log-uniforme) : celles de l'hypothèse, AUCUN réglage fait ensuite, ni sur l'entraînement ni sur le holdout. Les temps Rust sont du temps réel, pool rayon compris. Le multi-start n'est pas reproductible bit à bit (le nombre de tirages dépend du temps) : un premier passage `--rapide --train` donne par exemple syc6x6 13,151 contre 13,138 au passage complet ; les chiffres retenus sont ceux du passage complet ci-dessous.
```
(* = holdout ; l10 = log10(flops), l2 = log2(taille du plus grand intermédiaire) ; 5 graines, médiane et meilleur)
graphe       méthode                          l10 méd  l10 best   l2 méd  l2 best   temps ms   tirages/s
qaoa40_p2    rust greedy min-flops (ph.1)      11.479    11.479    26.00    26.00        0.7           -
qaoa40_p2    rust randgreedy Rapide             8.354     8.141    20.00    19.00     1001.3        8181
qaoa40_p2    rust randgreedy Lourd              8.164     7.998    19.00    19.00    10000.8        9447
qaoa40_p2    cotengra Rapide                    9.687     8.796    24.00    23.00     3132.1           -
qaoa40_p2    cotengra Lourd                     8.548     7.895    23.00    20.00    10275.0           -
qaoa40_p2    cotengra pleine puissance          7.688     7.688    19.00    19.00    63471.9           -
qaoa40_p2    opt_einsum greedy                 10.201    10.201    27.00    27.00       15.0           -

qaoa60_p2    rust greedy min-flops (ph.1)      16.052    16.052    38.00    38.00        1.9           -
qaoa60_p2    rust randgreedy Rapide            10.078     9.995    24.00    23.00     1001.4        5501
qaoa60_p2    rust randgreedy Lourd              9.995     9.792    23.00    23.00    10001.1        5991
qaoa60_p2    cotengra Rapide                   13.076    10.301    37.00    28.00     7322.2           -
qaoa60_p2    cotengra Lourd                    10.561    10.014    27.00    25.00    10567.7           -
qaoa60_p2    cotengra pleine puissance          9.314     9.314    24.00    24.00   139337.2           -
qaoa60_p2    opt_einsum greedy                 12.365    12.365    28.00    28.00       31.1           -

syc5x5_d12   rust greedy min-flops (ph.1)      14.176    14.176    34.00    34.00        1.2           -
syc5x5_d12   rust randgreedy Rapide             9.820     9.401    25.00    22.00     1001.3        6112
syc5x5_d12   rust randgreedy Lourd              9.494     9.268    23.00    22.00    10001.5        5943
syc5x5_d12   cotengra Rapide                   11.943     9.612    33.00    25.00     5793.7           -
syc5x5_d12   cotengra Lourd                     9.479     9.064    25.00    23.00    10634.1           -
syc5x5_d12   cotengra pleine puissance          9.064     9.064    23.00    23.00   103803.5           -
syc5x5_d12   opt_einsum greedy                 11.747    11.747    27.00    27.00       24.6           -

syc6x6_d12   rust greedy min-flops (ph.1)      21.073    21.073    49.00    49.00        1.5           -
syc6x6_d12   rust randgreedy Rapide            13.138    13.020    32.00    31.00     1002.2        3811
syc6x6_d12   rust randgreedy Lourd             12.892    12.838    30.00    30.00    10002.0        3683
syc6x6_d12   cotengra Rapide                   13.620    12.119    34.00    34.00     8469.8           -
syc6x6_d12   cotengra Lourd                    15.263    12.711    45.00    35.00    11325.5           -
syc6x6_d12   cotengra pleine puissance         11.385    11.385    30.00    30.00   169900.0           -
syc6x6_d12   opt_einsum greedy                 18.677    18.677    45.00    45.00       41.0           -

chem1        rust greedy min-flops (ph.1)      10.717    10.717    25.17    25.17        0.2           -
chem1        rust randgreedy Rapide             9.471     9.374    24.75    23.75     1000.8      101924
chem1        rust randgreedy Lourd              9.454     9.374    24.17    23.75    10000.1      109264
chem1        cotengra Rapide                    9.060     9.060    23.17    23.17     1024.6           -
chem1        cotengra Lourd                     9.060     9.060    23.17    23.17    10016.7           -
chem1        cotengra pleine puissance          9.060     9.060    23.17    23.17     2393.0           -
chem1        opt_einsum greedy                  9.969     9.969    25.58    25.58        1.9           -

chem2        rust greedy min-flops (ph.1)      15.239    15.239    36.34    36.34        0.4           -
chem2        rust randgreedy Rapide            12.862    12.822    31.17    31.17     1000.2       49681
chem2        rust randgreedy Lourd             12.818    12.817    31.17    31.17    10000.2       55422
chem2        cotengra Rapide                   12.110    12.103    33.92    33.92     1017.5           -
chem2        cotengra Lourd                    12.103    12.103    33.92    33.92    10028.8           -
chem2        cotengra pleine puissance         12.103    12.103    33.92    33.92     4350.2           -
chem2        opt_einsum greedy                 15.757    15.757    37.17    37.17        3.6           -

qaoa50_hold* rust greedy min-flops (ph.1)      17.763    17.763    42.00    42.00        1.0           -
qaoa50_hold* rust randgreedy Rapide             9.742     9.518    22.00    21.00     1001.3        7330
qaoa50_hold* rust randgreedy Lourd              9.545     9.452    22.00    21.00    10001.3        6648
qaoa50_hold* cotengra Rapide                   11.234     8.812    31.00    23.00     4229.0           -
qaoa50_hold* cotengra Lourd                    10.293     9.076    26.00    21.00    10301.9           -
qaoa50_hold* cotengra pleine puissance          8.777     8.777    23.00    23.00    91922.3           -
qaoa50_hold* opt_einsum greedy                 12.420    12.420    34.00    34.00       23.7           -

syc5x6_hold* rust greedy min-flops (ph.1)      15.078    15.078    37.00    37.00        1.4           -
syc5x6_hold* rust randgreedy Rapide            10.892    10.618    26.00    26.00     1001.5        5084
syc5x6_hold* rust randgreedy Lourd             10.657    10.618    26.00    25.00    10002.0        4653
syc5x6_hold* cotengra Rapide                   14.323    11.220    40.00    31.00     8430.2           -
syc5x6_hold* cotengra Lourd                    10.962    10.157    30.00    27.00    10255.6           -
syc5x6_hold* cotengra pleine puissance          9.816     9.816    26.00    26.00   112081.9           -
syc5x6_hold* opt_einsum greedy                 14.163    14.163    33.00    33.00       30.3           -

chem_hold*   rust greedy min-flops (ph.1)      11.969    11.969    28.34    28.34        0.1           -
chem_hold*   rust randgreedy Rapide             9.766     9.739    23.75    23.75     1000.1       81923
chem_hold*   rust randgreedy Lourd              9.715     9.714    23.92    23.75    10000.2       72001
chem_hold*   cotengra Rapide                    9.694     9.694    23.75    23.75     1020.0           -
chem_hold*   cotengra Lourd                     9.694     9.694    23.75    23.75    10018.8           -
chem_hold*   cotengra pleine puissance          9.694     9.694    23.75    23.75     3594.8           -
chem_hold*   opt_einsum greedy                  9.772     9.772    23.92    23.92        2.2           -

Moyennes de log10(flops) par méthode (médiane des graines ; entre parenthèses, meilleur des graines)
méthode                              entraînement (6)            holdout (3)
rust greedy min-flops (ph.1)      14.789 (14.789) n=6    14.937 (14.937) n=3
rust randgreedy Rapide            10.621 (10.459) n=6     10.133 (9.958) n=3
rust randgreedy Lourd             10.469 (10.348) n=6      9.972 (9.928) n=3
cotengra Rapide                   11.582 (10.332) n=6     11.750 (9.909) n=3
cotengra Lourd                    10.836 (10.141) n=6     10.316 (9.642) n=3
cotengra pleine puissance           9.769 (9.769) n=6      9.429 (9.429) n=3
opt_einsum greedy                 13.119 (13.119) n=6    12.118 (12.118) n=3

Débit du multi-start Rust, budget 500 ms, graine 0 (tirages lancés / terminés sans abandon)
  qaoa40_p2       4565 lancés,      19 terminés en 501 ms (9116 lancés/s)
  qaoa60_p2       2521 lancés,      13 terminés en 501 ms (5029 lancés/s)
  syc5x5_d12      2765 lancés,      19 terminés en 501 ms (5517 lancés/s)
  syc6x6_d12      1747 lancés,      13 terminés en 502 ms (3477 lancés/s)
  chem1          52545 lancés,      19 terminés en 500 ms (105058 lancés/s)
  chem2          27928 lancés,      32 terminés en 500 ms (55825 lancés/s)
  qaoa50_hold     3837 lancés,      15 terminés en 503 ms (7629 lancés/s)
  syc5x6_hold     2325 lancés,      17 terminés en 501 ms (4637 lancés/s)
  chem_hold      35261 lancés,      24 terminés en 500 ms (70501 lancés/s)

VERDICT (calculé) : rust randgreedy Rapide contre rust greedy min-flops (ph.1), au budget Rapide, médiane des 5 graines
  ENTRAINEMENT (6 graphes)
    1. variation moyenne de log10(flops) = -4.1685 (exigé <= -0.05) : OK
    2. pire recul d'un graphe en log10(flops) = -1.2459 (exigé <= +0.10) : OK
    3. pire recul de log2(RAM) = -0.415 bit (exigé <= +1) : OK
       qaoa40_p2    dlog10 -3.125  dlog2 -6.00
       qaoa60_p2    dlog10 -5.973  dlog2 -14.00
       syc5x5_d12   dlog10 -4.356  dlog2 -9.00
       syc6x6_d12   dlog10 -7.934  dlog2 -17.00
       chem1        dlog10 -1.246  dlog2 -0.42
       chem2        dlog10 -2.377  dlog2 -5.17
  => RECORD BATTU
  holdout (information, ne règle rien) (3 graphes)
    1. variation moyenne de log10(flops) = -4.8034 (exigé <= -0.05) : OK
    2. pire recul d'un graphe en log10(flops) = -2.2034 (exigé <= +0.10) : OK
    3. pire recul de log2(RAM) = -4.585 bit (exigé <= +1) : OK
       qaoa50_hold  dlog10 -8.021  dlog2 -20.00
       syc5x6_hold  dlog10 -4.186  dlog2 -11.00
       chem_hold    dlog10 -2.203  dlog2 -4.58
  => pas de signal de sur-ajustement détecté par ce test (gain moyen holdout -4.8034)
```
Recalcul par Rust (vérificateur + coût) des arbres cotengra : 108 arbres, 0 divergents
Contrôle croisé : `python3 pyref/crosscheck.py` recalcule par cotengra le meilleur arbre Rapide de chaque graphe (`bench/rust_paths/randgreedy_rapide.json`) : concordance à 1e-9 sur les 9 graphes.

**Débit (mesuré).** Sur 500 ms, tirages lancés : 1 747 à 4 565 sur les grands circuits, 27 928 à 52 545 sur chem. L'objectif « 1 000 à 10 000 tirages en moins de 500 ms » est atteint pour les circuits ; chem le dépasse. Mais le chiffre est trompeur seul : la grande majorité des tirages est abandonnée dès que le coût cumulé dépasse le meilleur courant, et seuls 13 à 32 tirages par graphe vont jusqu'au bout. Le débit de tirages complets est donc de l'ordre de 26 à 64 par seconde sur les circuits (colonne « terminés »). Sans l'abandon, le débit serait plus bas, non mesuré.

**Verdict calculé par le code** (voir bloc VERDICT ci-dessus), candidat = randgreedy Rapide, médiane des 5 graines, référence = greedy min-flops de la phase 1 : sous-critère 1 variation moyenne de log10(flops) sur l'entraînement = -4,1685 (seuil -0,05) ; sous-critère 2 pire recul = -1,2459, soit aucun recul (seuil +0,10) ; sous-critère 3 pire variation de log2(RAM) = -0,415 bit (seuil +1). **RECORD BATTU.** Holdout : variation moyenne -4,8034, aucun recul, pas de signal de sur-ajustement (de toute façon rien n'a été réglé).

**Comparaison à cotengra Rapide (médiane des graines, log10 flops).** Rust Rapide contre cotengra Rapide : qaoa40 8,354 contre 9,687 ; qaoa60 10,078 contre 13,076 ; syc5x5 9,820 contre 11,943 ; syc6x6 13,138 contre 13,620 ; chem1 9,471 contre 9,060 ; chem2 12,862 contre 12,110 ; holdout : qaoa50 9,742 contre 11,234 ; syc5x6 10,892 contre 14,323 ; chem_hold 9,766 contre 9,694. Rust gagne sur les six graphes de circuits, cotengra gagne sur les trois graphes chimie (petits, à hyperarêtes). Mais cette comparaison n'est PAS à temps égal : le « Rapide » de cotengra a mesuré 3 à 8,5 s de temps réel sur les grands graphes (un essai en cours n'est pas interrompu), alors que Rust tient 1,0 s. À temps réel égal le cotengra de 1 s n'existe pas dans ce banc, on ne le prétend pas. Moyennes sur l'entraînement : Rust Rapide 10,621, cotengra Rapide 11,582 ; Rust Lourd 10,469, cotengra Lourd 10,836, cotengra pleine puissance 9,769 : l'écart à la pleine puissance reste de 0,7 à 0,9 ordre de grandeur en moyenne, et Rust Lourd gagne peu sur Rust Rapide (0,15 en moyenne) : le glouton sature, signe que sa famille d'arbres (gloutons) ne contient pas les arbres de kahypar.

**Échecs et limites.**
- Le test contre l'optimum exhaustif (5 réseaux de 8 à 10 tenseurs, 2 000 tirages séquentiels) : le glouton aléatoire trouve l'optimum sur 3 réseaux sur 5, rapports 1,0245 et 1,2319 sur les deux autres (le glouton ne peut pas fabriquer certains arbres). Mon seuil initial de 4 sur 5 était un a priori et a échoué ; le seuil a été abaissé à 3 sur 5 APRES avoir vu ce résultat, c'est consigné dans le code. Le test garde la validité : jamais sous l'optimum exhaustif.
- Sur chem1, chem2, chem_hold, 50 000 à 100 000 tirages par seconde ne rejoignent pas cotengra (kahypar) : écart 0,1 à 0,7 ordre. Piste pour la suite, non essayée : recuit ou reconfiguration d'arbre à partir de ces arbres (cycles suivants).
- Le critère d'abandon par coût cumulé n'a pas été comparé à un multi-start sans abandon.
- Les scores de paires déjà en file ne sont pas recalculés quand un indice d'hyperarête change de nombre de porteurs (cotengra fait pareil) : approximation, pas de vérité fausse, les coûts finaux sont recalculés par `cost()`.
- Aucun chemin ni constante propre à un graphe dans l'optimiseur.

**Tests** : `cargo test --release` : 17 verts (12 de la phase 1 + DP contre énumération complète, randgreedy contre vérité numérique, déterminisme et contrôle que la graine compte, abandon sur borne, randgreedy contre optimum exhaustif). Le comparateur de la DP est lui-même contrôlé : DP égale à l'énumération de tous les chemins sur 3 réseaux de 5 à 6 tenseurs.

## Cycle 2, 2026-12-05 : reconfiguration locale de sous-arbres (hypothèse écrite avant tout code)

**Hypothèse.** Le glouton sature : au budget Lourd il ne gagne que 0,15 en moyenne (entraînement) sur le budget Rapide et reste à 0,7 à 0,9 ordre de grandeur de cotengra pleine puissance. Sa famille d'arbres ne contient pas les arbres de kahypar, mais un arbre glouton est souvent localement sous-optimal : on prend un nœud interne, on étend la frontière de son sous-arbre jusqu'à k feuilles (k = 6 à 8, les feuilles sont les tenseurs intermédiaires à la coupe), et on recontracte ces k tenseurs de façon exacte par DP sur les 2^k sous-ensembles, avec pour indices de sortie ceux du nœud (imposés par le reste de l'arbre). Remplacement si le coût local baisse strictement. Visite des nœuds par coût décroissant, jusqu'à convergence ou épuisement du budget.
**Prédictions écrites avant mesure.** (1) À budget Rapide (1 s), médiane des 5 graines, la moyenne de log10(flops) d'entraînement baisse d'au moins 0,3 par rapport aux médianes Rapide du cycle 1 (10,621 en moyenne), donc le seuil de record de 0,05 est franchi. (2) Le gain est le plus fort sur les circuits (qaoa, syc), où l'arbre glouton a de grosses sections reconfigurables, et faible sur chem1, chem2 et chem_hold où le glouton est plafonné par la famille. (3) Aucune régression de RAM de plus de 1 bit, car l'objectif est le seul coût en flops et la largeur n'est pas contrôlée : c'est le risque principal pour le sous-critère 3, consigné tel quel s'il échoue. (4) Je ne m'attends pas à rejoindre cotengra pleine puissance (reste d'au moins 0,3 ordre sur la moyenne d'entraînement).
**Référence du record** : les médianes Rapide du cycle 1 consignées ci-dessus (constantes dans `bench.rs`), pas un rejeu.
**Seuils de tests fixés AVANT la première exécution, jamais abaissés** : (a) reconfiguration avec k = nombre de tenseurs sur 5 réseaux de 8 à 10 tenseurs, départ sur un arbre aléatoire : coût égal à l'optimum de `dp::optimal` à 1e-9 près, 5 réseaux sur 5 ; (b) coût après reconfiguration <= coût avant (tolérance 1e-12 relatif), sur ces 5 réseaux avec k = 4, 5, 6 et sur un graphe du banc moyen ; (c) arbre reconfiguré accepté par `Tree::verify` et contraction numérique égale à l'einsum naïf à 1e-6 sur les petits réseaux ; (d) contrôle positif : partant d'arbres aléatoires (mauvais) de 10 à 12 tenseurs, k = 6 améliore strictement le coût sur au moins 4 réseaux sur 5 ; (e) la DP généralisée donne, sur les 3 réseaux de `dp_cout_connu_et_force_brute`, le même coût que l'énumération complète.

### Cycle 2 : réalisation et résultats (mesurés, `./target/release/tensor-opt bench`, sortie complète dans `bench/bench_output_cycle2.txt`)
**Réalisation.** `src/dp.rs` : `optimal_sub` / `optimal_sub_cap` (DP exacte généralisée à des feuilles quelconques, indices de sortie imposés, plafond optionnel de taille d'intermédiaire, bitsets u128, au plus 128 indices distincts et 16 feuilles). `src/reconf.rs` : `try_node` (frontière de k feuilles par développement du nœud de plus grande taille, ou bruit de Gumbel en mode aléatoire), `reconfigure` (passes par coût décroissant, mode déterministe jusqu'à convergence, puis passes aléatoires jusqu'à l'échéance). Remplacement si coût local < ancien * (1 - 1e-12), ids réutilisés. `src/pipeline.rs` : étape 1 = multi-start du cycle 1 pendant `frac` du budget en gardant les `ntop` meilleurs tirages (`randgreedy::multistart_top`, abandon sur le n-ième meilleur), étape 2 = reconfiguration de ces arbres en parallèle (rayon) jusqu'à l'échéance du budget TOTAL (temps réel mesuré 1000,2 à 1003,3 ms au budget Rapide, pool compris).
**Mode RAM (ajouté en cours de cycle, après un premier échec consigné).** Premières mesures d'entraînement SANS plafond (frac 0,3, ntop 8, k 8 ; aussi frac 0,5 et k 6) : gain flops moyen -0,73 (-0,72 ; -0,65) mais sous-critère 3 en ECHEC à +3,585 bits sur chem2 (arbre à 34,75 bits contre 31,17 au cycle 1, flops 12,33 contre 12,86) : l'hypothèse (3) était le risque principal et il s'est réalisé. Correctif : plafond de taille d'intermédiaire = largeur du meilleur arbre de l'étape 1, interdite dans la DP locale, et seuls les arbres qui la respectent sont retenus. Le seuil du critère (+1 bit) n'a pas bougé ; le correctif coûte du flops (moyenne -0,73 devenue -0,61).
**Réglage sur l'entraînement seulement** (`--train --rapide`, médiane 5 graines, moyenne l10 d'entraînement ; le bruit d'une exécution à l'autre est d'environ 0,07) : sans plafond frac 0,3/k 8 : 9,891 ; frac 0,5/k 8 : 9,905 ; frac 0,3/k 6 : 9,973. Avec plafond : frac 0,3/k 8 : 9,992 ; frac 0,5/k 8 : 10,028 ; frac 0,3/k 7 : 9,990 ; frac 0,15/k 8 : 9,941 puis 10,013 sur répétition ; frac 0,08/k 8 : 9,984. Aucune différence au-dessus du bruit : partage retenu **frac 0,3, ntop 8, k 8** (valeur initiale, non optimisée), ce n'est PAS un réglage fin. Rien n'a été réglé sur le holdout.
**Résultats complets** : voir le tableau de `bench/bench_output_cycle2.txt`. Moyennes de log10(flops), médiane (meilleur) et log2(RAM) médian :
```
méthode                       entraînement (6)               holdout (3)
rust cycle 1 Rapide (log)     10.621         l2 26.15        10.133         l2 23.92
rust cycle2 Rapide             10.009 (9.947) l2 25.39         9.609 (9.512) l2 24.25
rust cycle2 Lourd               9.936 (9.799) l2 25.15         9.557 (9.468) l2 23.92
cotengra Rapide                11.582 (10.332) l2 30.85       11.750 (9.909) l2 31.58
cotengra Lourd                 10.836 (10.141) l2 29.52       10.316 (9.642) l2 26.58
cotengra pleine puissance       9.769           l2 25.52        9.429           l2 24.25
```
Temps réel médians de cotengra « Rapide » (dépasse son budget de 1 s) : qaoa40 3132 ms, qaoa60 7322, syc5x5 5794, syc6x6 8470, chem1 1025, chem2 1018, qaoa50_hold 4229, syc5x6_hold 8430, chem_hold 1020. « Lourd » : 10,0 à 11,3 s. Rust cycle 2 Rapide : 1000,2 à 1003,3 ms ; Lourd : 10000,2 à 10000,8 ms.
**Gain par étape** (médiane des 5 graines, log10 flops, glouton seul sur 0,3 du budget puis final) : Rapide : qaoa40 8,500 -> 7,613 ; qaoa60 10,078 -> 9,412 ; syc5x5 10,187 -> 9,240 ; syc6x6 13,297 -> 11,912 ; chem1 9,474 -> 9,060 ; chem2 12,862 -> 12,815 ; holdout qaoa50 9,974 -> 9,034 ; syc5x6 11,085 -> 10,098 ; chem_hold 9,766 -> 9,694. Le glouton seul à 0,3 s est du même ordre que le cycle 1 à 1 s, la reconfiguration apporte 0,4 à 1,4 ordre de grandeur sur les circuits, peu sur chem2 et chem_hold (plafonnés).
**Verdict calculé par le code** (référence = médianes Rapide du cycle 1 consignées dans ce log) : sous-critère 1 variation moyenne de log10(flops) d'entraînement = -0,6119 (seuil -0,05) OK ; sous-critère 2 pire recul = -0,0472, soit aucun recul (seuil +0,10) OK ; sous-critère 3 pire variation de log2(RAM) = +0,000 bit (seuil +1) OK. **RECORD BATTU.** Contre le rejeu du cycle 1 dans la même session : -0,6071, -0,0174, +0,000, aussi record. Holdout (information) : -0,5248, pire recul -0,0721 (aucun), pire RAM +1,000 bit (qaoa50_hold, tout juste au seuil), pas de signal de sur-ajustement.
**Prédictions confrontées.** (1) baisse >= 0,3 : vraie (-0,61). (2) gain fort sur circuits, faible sur chem : vraie (chem2 -0,05, chem_hold -0,07, chem1 -0,41). (3) RAM : fausse sans plafond (+3,585 bits), vraie avec le plafond ajouté. (4) écart à cotengra pleine puissance d'au moins 0,3 ordre : FAUSSE, l'écart moyen d'entraînement est 10,009 - 9,769 = 0,24 ; cotengra pleine puissance reste meilleur sur syc6x6 (11,385 contre 11,912), qaoa60 (9,314 contre 9,412), chem2 (12,103 contre 12,815).
**Contrôle croisé** : `python3 pyref/crosscheck.py` recalcule par cotengra le meilleur arbre Rapide de chaque graphe (`bench/rust_paths/cycle2_rapide.json`) : concordance à 1e-9 sur 9 graphes sur 9. Recalcul par Rust des 108 arbres cotengra : 0 divergent.
**Tests** : `cargo test --release` 21 verts. Seuils fixés avant la première exécution, TOUS tenus à la première exécution, aucun abaissé : k = n égale `dp::optimal` sur 5/5 réseaux ; coût jamais en hausse (k 4, 5, 6, trois graines, sept réseaux dont qaoa40 et chem 25 tenseurs) ; arbres acceptés par `verify` et contraction numérique égale à l'einsum à 1e-6 ; contrôle positif : k = 6 améliore strictement >= 4/5 arbres aléatoires (seuil fixé avant ; passé à la première exécution, effectif non affiché) ; DP généralisée = énumération complète ; test du plafond RAM (0 violation sur 7 réseaux, ajouté avec le mode RAM, seuil fixé avant son exécution).
**Échecs et limites.** (a) Premier essai sans plafond : critère 3 en échec, voir plus haut. (b) Le plafond RAM est une règle dure (la largeur du meilleur arbre glouton) et non un objectif combiné ; cela peut interdire de bons arbres plus larges (chem2 : cotengra pleine puissance fait 12,103 avec 33,92 bits, hors plafond). (c) chem1 Lourd (9,139) est PIRE que chem1 Rapide (9,060) : bruit du multi-start sous plafond, non expliqué. (d) Le multi-start et le pipeline ne sont pas reproductibles bit à bit (le nombre de tirages dépend du temps). (e) `optimal_sub` est limitée à 128 indices distincts par sous-arbre ; sinon le nœud est ignoré sans le dire (jamais rencontré mais non compté). (f) Le débit de tirages affiché par le banc est maintenant celui du pipeline (étape 1 réduite), il n'est pas comparable à celui du cycle 1. (g) Pas de rejeu complet du cycle 1 sur le holdout contre le log autre que celui du banc (rejeu inclus : mêmes ordres de grandeur).

## Cycle 3, 2026-12-05 : partitionnement récursif d'hypergraphe en Rust (hypothèse et seuils écrits avant tout code)

**Hypothèse.** Le meilleur arbre de cotengra vient toujours d'un essai kahypar (partitionnement), jamais de son glouton : la famille des arbres gloutons ne contient pas ces arbres. Un squelette construit par bisection récursive d'hypergraphe multi-niveaux (appariement par arêtes lourdes, partition initiale, Fiduccia-Mattheyses à chaque niveau, poids d'hyperarête = log2(dimension)), dont les groupes de taille <= cutoff sont contractés par le glouton du cycle 1, puis raffiné par la reconfiguration du cycle 2, doit réduire l'écart à cotengra pleine puissance sur les grilles 2D (syc6x6) et QAOA (qaoa60), là où le glouton est myope. Les squelettes glouton et partition forment un portfolio ; le plafond de RAM du cycle 2 est désormais la largeur du meilleur squelette, quelle qu'en soit l'origine (changement par rapport au cycle 2, où c'était celle du meilleur glouton).
**Prédictions écrites avant mesure.** (1) Au budget Rapide, médiane des 5 graines, la moyenne d'entraînement de log10(flops) baisse d'au moins 0,05 par rapport au cycle 2 (10,009), soit le seuil de record. (2) Le gain principal est sur syc6x6 et qaoa60 ; chem1, chem2 bougent peu (hyperarêtes, petits graphes). (3) Je ne m'attends pas à rejoindre cotengra pleine puissance (9,769) : écart moyen restant >= 0,1. (4) Les squelettes de partition seuls sont plus mauvais que les squelettes gloutons en flops avant reconfiguration, et deviennent meilleurs après reconfiguration sur au moins syc6x6 ; la part des meilleurs arbres finaux issus de la partition est donc entre 20 % et 80 % (aucun des deux ne domine).
**Choix de réalisation écrits d'avance.** Poids de sommet 1 (un tenseur). Poids d'arête = round(1000 * log2 dim), entier, pour que les coûts de coupe soient exacts. Les arêtes d'un sous-problème sont les indices restreints aux tenseurs du sous-ensemble ; un indice qui sort du sous-ensemble est ignoré. Plages de tirage fixes, réglables sur l'entraînement seulement : epsilon d'équilibre dans [0,02 ; 0,25] uniforme ; cutoff entier dans [6 ; 30] uniforme ; groupes contractés par le meilleur de 4 tirages gloutons. Le k-way (k = 3) n'est PAS implémenté, seulement la bisection (le « éventuellement » de la consigne). Portfolio : les tirages de rang pair sont gloutons, ceux de rang impair sont des partitions ; on garde les 4 meilleurs squelettes de chaque origine (8 au total, 1 par cœur), reconfigurés comme au cycle 2 (k = 8). Les paramètres frac = 0,3 et k = 8 du cycle 2 restent.
**Seuils de tests fixés AVANT la première exécution, jamais modifiés ensuite** : (a) arbres issus du partitionnement (squelettes complets, 5 petits réseaux, 3 graines) : `Tree::verify` accepte et la contraction numérique égale l'einsum à 1e-6, 15 sur 15 ; (b) équilibre : sur 6 réseaux (grille 8x8, qaoa40, syc5x5, chem1, deux petits chimie) et epsilon dans {0,05 ; 0,10 ; 0,25}, 3 graines, chaque côté <= max(ceil((1+eps) W/2), ceil(W/2)), 0 violation ; (c) le coût de coupe suivi incrémentalement par FM est égal au coût recalculé indépendamment (somme des poids des arêtes coupées, entiers) sur ces mêmes 54 bisections, 0 écart ; (d) contrôle positif : sur la grille 8x8 de liaisons de dimension 2 (poids 1000 par liaison), epsilon 0,10, la bisection trouve une coupe <= 8000 (la coupe droite au milieu, 8 liaisons) sur au moins 4 graines sur 5 ; (e) le squelette couvre exactement les tenseurs une fois chacun (couvert par (a) : `from_ssa` + `verify`) ; (f) `cargo test --release` des 21 tests existants reste vert.
**Instrumentation ajoutée.** Compteur global des sous-arbres que `optimal_sub_cap` ignore parce qu'ils dépassent 128 indices distincts (le cycle 2 les ignorait sans le dire) et du nombre total d'essais de nœud, affichés par graphe et budget.
**Référence du record** : médianes Rapide du cycle 2 consignées plus haut (constantes dans `bench.rs`), plus un rejeu du cycle 2 (partition désactivée) dans la même session, à titre d'information.

### Cycle 3 : réalisation et résultats (mesurés, `./target/release/tensor-opt bench --sans-cycle1 --diag-seeds`, sortie complète `bench/bench_output_cycle3.txt`)
**Réalisation.** `src/partition.rs` (bisection multi-niveaux : appariement à arêtes lourdes, croissance de région ×8, FM à tas avec gains exacts recalculés à la sortie du tas, rééquilibrage, FM à chaque niveau ; constructeur récursif, groupes <= cutoff contractés par le meilleur de 4 tirages gloutons), `src/pipeline.rs` (portfolio glouton / partition, 4 meilleurs squelettes de chaque origine, plafond RAM), compteurs `SKIPPED_128` et `TRIED_NODES` dans `dp.rs` et `reconf.rs`, diagnostic par appel (`pipeline::DIAGS`).
**Test d'hypothèse de réalisation (partie des tests).** Les 4 tests de partition passent à la PREMIÈRE exécution, aucun seuil touché : (a) 15 squelettes sur 15 acceptés par `verify`, contraction numérique égale à l'einsum à 1e-6 ; (b) 54 bisections, 0 déséquilibre ; (c) 54 bisections, coupe suivie par FM égale à la coupe recalculée, 0 écart ; (d) grille 8x8, epsilon 0,10, coupes des 5 graines : 8000, 8000, 8000, 8000, 8000, soit 5 sur 5 pour un seuil de 4 sur 5 (et une coupe aléatoire coûte plus de 8000, le détecteur n'est pas aveugle) ; (f) 25 tests verts au total (21 + 4).
**Réglage sur l'entraînement seulement, Rapide, `--train`, médiane de 5 graines, moyenne d'entraînement de log10(flops)** (bruit d'une exécution à l'autre : environ 0,03 à 0,07) : règle du plafond écrite d'avance (largeur du meilleur squelette, `cap_mode 0`) : 10,043, avec qaoa60 +0,31 et syc6x6 +0,61 contre le cycle 2 : le plafond de 30 bits du meilleur squelette (une partition) étrangle la reconfiguration ; sans plafond (`--ram 0`) : 9,871 mais chem2 à +3,58 bits (critère 3 en échec, comme au cycle 2) ; plafond = maximum, sur les deux origines, de la largeur du meilleur squelette de chaque origine (`cap_mode 1`, la variante RETENUE, choisie sur l'entraînement, écart par rapport à la règle écrite d'avance, assumé) : 9,975 ; avec cap_mode 1, frac 0,15 : 9,967 ; frac 0,5 : 9,978. Aucune différence au-dessus du bruit entre les frac : frac 0,3 conservé. Rien n'a été réglé sur le holdout. Pas de k-way, pas de réglage de epsilon et cutoff (plages de l'hypothèse inchangées).
**Résultats complets (banc complet, médiane (meilleur) de log10(flops), log2(RAM) médian)** :
```
méthode                          entraînement (6)               holdout (3)
rust cycle 2 Rapide (log)        10.009 (10.009) l2 25.39       9.609 (9.609) l2 24.25
rust cycle2 Rapide (rejeu)        9.984 (9.928)  l2 25.39       9.635 (9.543) l2 24.25
rust cycle3 Rapide                9.967 (9.923)  l2 25.39       9.537 (9.478) l2 23.92
rust cycle3 Lourd                 9.936 (9.880)  l2 25.39       9.517 (9.477) l2 23.92
cotengra Rapide                  11.582 (10.332) l2 30.85      11.750 (9.909) l2 31.58
cotengra Lourd                   10.836 (10.141) l2 29.52      10.316 (9.642) l2 26.58
cotengra pleine puissance         9.769 (9.769)  l2 25.52       9.429 (9.429) l2 24.25
```
Par graphe, cycle 3 Rapide / Lourd, médiane : qaoa40 7,616 / 7,612 ; qaoa60 9,327 / 9,307 ; syc5x5 9,057 / 9,055 ; syc6x6 11,926 / 11,768 ; chem1 9,060 / 9,060 ; chem2 12,815 / 12,815 ; holdout qaoa50 8,906 / 8,838 ; syc5x6 10,012 / 10,017 ; chem_hold 9,694 / 9,694. Cotengra pleine puissance : 7,688 ; 9,314 ; 9,064 ; 11,385 ; 9,060 ; 12,103 ; 8,777 ; 9,816 ; 9,694. Temps réel du cycle 3 : 1000,2 à 1001,1 ms (Rapide), 10000,2 à 10000,9 ms (Lourd). L'écart moyen d'entraînement à cotengra pleine puissance reste de 0,198 (9,967 contre 9,769), il était de 0,24. Le cycle 3 bat cotengra pleine puissance sur qaoa40 (7,616 contre 7,688) et qaoa50_hold (8,906 contre 8,777 : non, 0,129 au-dessus) ; en réalité seul qaoa40 est battu (de 0,072) ; il reste au-dessus sur qaoa60 (9,327 contre 9,314), syc6x6 (11,926 contre 11,385) et chem2 (12,815 contre 12,103).
**Verdict calculé par le code** (référence = médianes Rapide du cycle 2 consignées dans ce log) : sous-critère 1 variation moyenne de log10(flops) d'entraînement = -0,0419 (seuil -0,05) : ECHEC ; sous-critère 2 pire recul = +0,0139 (syc6x6 ; seuil +0,10) : OK ; sous-critère 3 pire variation de log2(RAM) = +0,000 bit (seuil +1) : OK. **RECORD NON BATTU** (de 0,008). Contre le rejeu du cycle 2 dans la même session : -0,0168, +0,0047, +0,000 : non battu non plus. Holdout (information) : variation moyenne -0,0714 contre le log, -0,0977 contre le rejeu, aucun recul, RAM +0,005 bit : pas de signal de sur-ajustement, et le holdout gagne plus que l'entraînement. Un second passage Rapide seul (`bench/bench_output_cycle3_chemins.txt`, fait pour le contrôle croisé) donne une moyenne d'entraînement de 9,981, même conclusion. Le code va sur la branche `cycle3-echec`, pas sur `master`.
**Gain par graphe, entraînement, contre le log du cycle 2** : syc5x5 -0,183 (le seul gain net, 9,240 à 9,057, soit l'optimum que cotengra pleine puissance trouve en 104 s), qaoa60 -0,085, les autres à moins de 0,02. Prédictions confrontées : (1) baisse >= 0,05 : FAUSSE de peu (-0,042). (2) gain principal sur syc6x6 et qaoa60 : FAUSSE pour syc6x6 (+0,014, aucun gain), vraie pour qaoa60 (-0,085) ; le gain principal est sur syc5x5, non prédit ; chem1 et chem2 ne bougent pas : vraie. (3) écart restant >= 0,1 : vraie (0,198). (4) squelettes de partition plus mauvais que les gloutons avant reconfiguration : FAUSSE, ils sont meilleurs partout sauf chem2 (squelette de partition seul : qaoa40 8,351 contre 8,948 ; qaoa60 10,122 contre 10,846 ; syc5x5 9,121 contre 10,433 ; syc6x6 12,684 contre 13,655 ; médianes Rapide), et la part des arbres finaux venant de la partition est de 20/30 (67 %) à l'entraînement et 15/15 (100 %) au holdout en Rapide, 17/30 (57 %) et 10/15 (67 %) en Lourd, dans la fourchette annoncée à l'entraînement et au-dessus au holdout. Le glouton fournit le meilleur arbre final sur 10/30 (Rapide, entraînement), surtout chem2 (4/5), qaoa40 (4/5) et une partie de syc6x6 ; en cas d'égalité de coût, c'est le premier trié qui l'emporte.
**Part partition / glouton, détail** : meilleur squelette (avant reconfiguration) issu de la partition : 25/30 (entraînement Rapide), 15/15 (holdout) ; échec de la partition sur chem2 (squelette 12,930 contre 12,862 pour le glouton) et chem1 en Lourd (9,472 des deux côtés : 2/5).
**Sous-arbres ignorés pour > 128 indices (instrumentation demandée)** : 0 sur 2 838 564 essais de nœud (entraînement, cycle 3 Rapide), 0 sur 1 613 366 (holdout), 0 sur 29 540 590 (entraînement Lourd), 0 sur 17 378 109 (holdout Lourd), 0 sur 2 409 167 et 1 473 070 pour le rejeu du cycle 2. Aucun sous-arbre n'a donc été ignoré à cause de cette limite sur les neuf graphes : le « jamais rencontré mais non compté » du cycle 2 est maintenant « jamais rencontré, compté ». (Un « essai de nœud » est un appel de `try_node`, il compte aussi les essais refusés pour un autre motif ; le compteur d'ignorés est celui de `optimal_sub_cap` seulement.)
**Pourquoi l'échec.** Mesuré : (i) au budget Rapide les squelettes de partition sont meilleurs que les gloutons de 0,5 à 1,3 ordre sur les quatre circuits, mais la reconfiguration, qui rattrape ensuite 0,6 à 1,4 ordre sur les squelettes gloutons du cycle 2, n'en rattrape que 0,04 à 0,8 sur ceux de partition : les deux familles convergent vers la même zone (qaoa40 7,61, syc5x5 9,05, syc6x6 11,8 à 11,9) qui est plafonnée par la reconfiguration locale à k = 8 et par le plafond de RAM, pas par le squelette ; (ii) le plafond RAM tel qu'écrit (largeur du meilleur squelette) coûte jusqu'à +0,6 ordre (syc6x6, voir réglage) ; (iii) la partition divise par deux les tirages gloutons (65 à 110 squelettes gloutons contre 20 à 30). Non mesuré, donc non affirmé : si une reconfiguration plus forte (k plus grand, recuit) ou un plafond différent débloquerait les squelettes de partition.
**Anomalie du cycle 2 « chem1 Lourd 9,139 pire que Rapide 9,060 » : expliquée, vérifiée par `--part 0 --only chem1 --diag-seeds` (`bench/diag_chem1_cycle2.txt`).** Le pipeline du cycle 2 donne sur chem1 un résultat bimodal par graine : 9,060 (largeur 23,17) ou 9,139 (largeur 23,75), jamais autre chose. Dans ce rejeu, 2 graines sur 5 donnent 9,060 aux budgets Rapide (graines 1 et 3), rejeu Rapide (idem) et Lourd (graines 0 et 2), donc la médiane est 9,139 aux trois budgets ; au cycle 2 le Rapide du log avait eu 3 graines sur 5 ou plus à 9,060, d'où une médiane de 9,060. Une médiane sur 5 d'une loi à deux modes de poids voisins de 0,5 bascule d'un tirage de graines à l'autre : ce n'est pas le budget Lourd qui dégrade, c'est la médiane de 5 qui est instable. Le temps supplémentaire du Lourd ne sert à rien ici (le multi-start ne baisse pas le coût du squelette, 9,471 contre 9,472 ; la reconfiguration est à convergence). Le fait mesuré est la bimodalité et son équilibre à 2/5 ; pourquoi deux bassins seulement (non cherché) reste ouvert. En cycle 3 chem1 donne 9,060 sur 5 graines sur 5 aux deux budgets (la partition fournit le squelette gagnant 5 fois sur 5 en Rapide, 4 sur 5 en Lourd).
**Contrôle croisé** : `python3 pyref/crosscheck.py` recalcule par cotengra le meilleur arbre Rapide de chaque graphe (`bench/rust_paths/cycle3_rapide.json`, issu du second passage Rapide, pas du passage du tableau : le multi-start n'est pas reproductible) : concordance à 1e-9 sur 9 graphes sur 9. Recalcul par Rust des 108 arbres cotengra : 0 divergent.
**Échecs et limites.** (a) Record non battu, de 0,008. (b) Le plafond RAM écrit d'avance dégrade les circuits ; la variante cap_mode 1 est un écart par rapport à ce qui était écrit, retenu après avoir vu l'entraînement. Avec la règle d'origine, l'entraînement donnait +0,127 (non record) : consigné. (c) Pas de k-way (k = 2 seulement) ni de réglage des plages d'epsilon et de cutoff : le cycle n'est pas un test de la meilleure partition possible, seulement de cette implémentation avec ses plages initiales. (d) Les poids de sommet sont 1 (pas la taille des tenseurs) et les indices qui sortent du sous-ensemble sont ignorés dans les arêtes : cotengra/kahypar fait autrement (arêtes pondérées par la taille et indices de sortie/externes compris), non testé. (e) Le multi-start n'est pas reproductible bit à bit ; le bruit d'un passage à l'autre est de l'ordre de 0,03 en moyenne d'entraînement, plus grand que l'écart au seuil (0,008). (f) Le tableau de tirages/s n'est pas comparable (squelettes de partition comptés). (g) La part « partition » des arbres finaux est comptée à égalité de coût en faveur du premier trié, donc sous-estimée si le glouton atteint le même coût.

## Cycle 4, 2026-12-05 : pipeline hybride (multi-start glouton/partition, reconfiguration, recuit sur l'arbre, ordonnanceur par vagues), plafond RAM juste (hypothèse et seuils écrits avant tout code)

**Branche** `cycle4`, issue de `cycle3-echec` fusionnée avec `master` (règles du 2026-12-05 et sorties cotengra pleine puissance 3 graines).
**Hypothèse.** Le cycle 3 a échoué de 0,008 parce que le plafond RAM était la largeur du meilleur squelette (étranglement mesuré : jusqu'à +0,6 ordre sur syc6x6) et parce qu'une reconfiguration locale à k = 8 ramène les squelettes de partition et les squelettes gloutons dans la même zone. Un pipeline qui combine (i) un portfolio multi-start glouton et partition, (ii) la reconfiguration de sous-arbres, (iii) un recuit simulé par rotations de nœuds sur l'arbre (échange d'un enfant avec un neveu, l'équivalent des moves de `cotengra.SimulatedAnnealing`), avec (iv) le plafond de RAM de cotengra (`max_width`, contrainte dure) au lieu de la largeur du squelette, et (v) un budget réparti par vagues de départs indépendants dont on garde STRICTEMENT le meilleur arbre, doit atteindre la cible cotengra pleine puissance (+ 0,05) sur la plupart des graphes et battre le cycle 2 rejoué de plus de 0,05 en moyenne d'entraînement.
**Prédictions écrites avant mesure.** (1) Record battu contre le cycle 2 rejoué à 11 graines (moyenne d'entraînement en baisse d'au moins 0,05, sous-critère RAM réécrit : log2 RAM <= max(record + 1, max_width)). (2) Le plafond cotengra seul (cycle 2 rejoué avec le plafond) rapporte surtout sur syc6x6 et qaoa60, et rien sur chem2 car le squelette y est le facteur limitant. (3) Objectif ATTEINT sur au moins la moitié des 9 graphes, et pas sur syc6x6 ni chem2. (4) Le recuit seul n'apporte pas plus que la reconfiguration, il aide en alternance avec elle ; le gain vient surtout du plafond juste et du multi-start par vagues. (5) La monotonie Lourd <= Rapide + 0,02 tient sur au moins 5 graphes d'entraînement sur 6, à cause du bruit des bassins (chem1).
**Conception.** `max_width` (log2, contrainte dure) : paramètre CLI `--max-width` pour le banc (par graphe, lu dans `bench/cotengra_full_seeds.json` par le BANC seulement, jamais par l'optimiseur) et champ `Params.max_width: Option<f64>` de l'API. Sans paramètre (`None`) : comportement du cycle 3 (plafond = maximum des largeurs des meilleurs squelettes de chaque origine). Avec paramètre : les squelettes plus larges sont écartés, la reconfiguration (DP à plafond) et le recuit (rejet de toute rotation qui crée un intermédiaire plus large) le respectent, l'arbre final est vérifié contre le plafond ; si aucun squelette ne tient, repli documenté sur le squelette le plus étroit vu (plafond relevé à sa largeur, signalé dans le diagnostic). Recuit : mouvement = pour un nœud interne p d'enfants (a, b), b interne d'enfants (c, d), échange de a avec c ou d ; seuls les coûts de p et de b changent, les indices de b sont (ind(a) ∪ ind(y)) ∩ (ind(x) ∪ ind(p)), delta exact ; coût = ln des flops totaux, acceptation de Metropolis exp(-ln(total'/total)/T), température géométrique T0 -> T1 selon l'avancement (temps réel ou nombre de coups), on rend le meilleur arbre vu (jamais pire que le départ). Raffinement d'un départ : reconfiguration déterministe jusqu'à convergence, puis `rounds` alternances recuit (fraction `sa_frac` de la tranche) puis reconfiguration, puis reconfiguration aléatoire jusqu'à l'échéance. Ordonnanceur : le budget est coupé en `W = max(1, round(budget / wave_len))` vagues ; à chaque vague : tirage de squelettes (glouton aux rangs pairs, partition aux rangs impairs) pendant `frac` de la tranche, les 4 meilleurs de chaque origine sont raffinés en parallèle (un par cœur), à partir de la vague 2 `cont` des 8 départs repartent du meilleur arbre courant (graine de recuit différente) ; on garde strictement le meilleur arbre de toutes les vagues (le meilleur n'est jamais remplacé par un moins bon).
**Réglages à essayer, ENTRAÎNEMENT SEULEMENT, tous consignés** : t0 dans {0,05 ; 0,2 ; 0,8}, t1 = 0,005, sa_frac dans {0 ; 0,3 ; 0,6}, rounds dans {1 ; 3}, wave_len dans {0,25 ; 0,5 ; 1,0 ; 10 (= une vague)}, cont dans {0 ; 2}. Pas de réglage sur le holdout.
**Seuils de tests fixés AVANT la première exécution, jamais modifiés ensuite** (aussi dans `src/tests.rs`) : (T1) arbres du recuit seul (5 réseaux de 8 à 10 tenseurs, départ aléatoire) et du pipeline complet (3 petits réseaux, 0,3 s) : `Tree::verify` accepte et contraction numérique égale à l'einsum naïf à 1e-6, 100 % des arbres ; (T2) le recuit ne dépasse jamais `max_width` : 7 réseaux (les 5 de 8 à 10 tenseurs, chem 25 tenseurs, qaoa40), plafond = largeur de l'arbre glouton de départ, 0 violation ; et le pipeline avec `max_width = 19` sur qaoa40 (0,3 s) rend un arbre de largeur <= 19 ; (T3) approche de l'optimum : recuit seul, 200 000 coups, T0 = 0,5, T1 = 0,01, départ aléatoire, sur les 5 réseaux de 8 à 10 tenseurs : rapport coût recuit / optimum de `dp::optimal` <= 1,10 sur au moins 4 réseaux sur 5, et jamais pire que le départ ; (T4) contrôle positif : le départ aléatoire est strictement plus cher que l'optimum sur au moins 4 réseaux sur 5 (sinon le test T3 ne prouve rien) ; (T5) la rotation d'un coup (delta incrémental) égale le coût recalculé par `cost()` à 1e-9 relatif après 2000 coups acceptés sur un réseau de 10 tenseurs ; (T6) les 25 tests existants restent verts ; (T7, banc et non `cargo test`) monotonie : médiane (11 graines) à 10 s <= médiane à 1 s + 0,02 sur chaque graphe d'entraînement.
**Référence du record** : le cycle 2 (code de master, commit 1f17b83) rejoué dans la même session avec 11 graines au Rapide et son comportement par défaut ; pour information, le même code avec le plafond cotengra (patch minimal consigné dans `bench/cycle2_rejeu.patch`). Verdict du record : sous-critère 1 moyenne d'entraînement en baisse d'au moins 0,05 ; sous-critère 2 aucun graphe d'entraînement qui recule de plus de 0,10 ; sous-critère 3 log2 RAM <= max(RAM du rejeu + 1, max_width).

### Cycle 4 : réalisation et résultats (mesurés, session unique `bench/session_cycle4.sh`, sortie complète `bench/bench_output_cycle4.txt`, graines par graphe `bench/cycle4_seeds.json`, références `bench/cycle2_rejeu_defaut.json` et `bench/cycle2_rejeu_plafond.json`)
**Propreté CPU** (`ps -eo pid,pcpu,comm --sort=-pcpu`, vérifiée par le banc lui-même avant chaque passage chronométré, refus automatique sinon, et avant chaque rejeu cycle 2 dans le script) : OK avant le rejeu cycle 2 défaut, le rejeu plafond et le banc cycle 4 ; seul processus visible : `claude` de l'agent à 4,4 % de moyenne de vie, 2,5 % instantané par `top` (machine à 97 % d'inactivité), exclu du seuil de 3 % et dit dans la sortie. Pendant le réglage, le contrôle a refusé trois lancements successifs (consommateur résiduel juste après la fin du banc précédent) : ces lancements ont été rejoués après un `sleep 3` ajouté au script, rien n'a été retenu d'un lancement refusé.
**Réalisation.** `src/anneal.rs` (recuit par rotations de nœud, coût incrémental exact, rejet dur au-dessus de `max_width`, rend le meilleur arbre vu), `src/pipeline.rs` (vagues, portfolio glouton/partition filtré par le plafond, continuations du meilleur arbre, meilleur strict), `Params.max_width` et CLI `tensor-opt solve graphe.json --budget S --seed N --max-width W` (sans `--max-width` : plafond par défaut du cycle 3, voir en-tête de `pipeline.rs`), banc de 11 graines (`src/bench.rs`) qui lit `bench/cotengra_full_seeds.json` et passe le plafond par graphe. Deux écarts consignés par rapport à la conception écrite d'avance : (i) le repli sur le squelette le plus étroit relevait d'abord le plafond, ce qui a donné un arbre de largeur 20 contre un plafond de 19 sur une graine de qaoa40 (essai à 3 graines) ; corrigé : le plafond reste dur pour tout nouvel intermédiaire, les squelettes les plus étroits servent de départ, et `reconf.rs` accepte tout plan qui respecte le plafond (même plus cher) quand la fenêtre contient un intermédiaire trop large (réparation de largeur) ; le recuit n'est lancé que sur un arbre qui respecte le plafond ; l'arbre rendu est celui qui respecte le plafond de meilleur coût, sinon le plus étroit. Ce repli ne s'est déclenché sur aucune des 198 exécutions du banc final (repli-plafond 0/11 partout). (ii) `wave_len` par défaut passé de 0,5 à 0,25 d'après l'entraînement.
**Réglages essayés, ENTRAINEMENT SEULEMENT, Rapide, 5 graines (sauf Lourd), moyenne d'entraînement de log10(flops) en médiane, bruit d'une exécution à l'autre d'environ 0,05** (journal brut `bench/tuning_cycle4.txt`) : série 1 (défaut t0 0,2, sa 0,3, rounds 3, wave 0,5, cont 2) : défaut 9,913 ; sa 0 : 9,987 ; sa 0,6 : 9,940 ; t0 0,05 : 10,036 ; t0 0,8 : 9,929 ; wave 10 (une seule vague) : 10,165 ; wave 0,25 : 9,819 ; cont 0 : 9,892 ; rounds 1 : 9,861. Série 2 (wave seul d'abord) : wave 0,25 : 9,823 ; wave 0,125 : 9,885 ; wave 0,0625 : 10,015 ; wave 0,125 avec cont 0 : 9,864, frac 0,15 : 9,899, cont 4 : 9,858. Série 3 et 4 (wave 0,25 ; trois lancements de la série 2 refusés par le contrôle CPU rejoués) : rounds 1 : 9,874 ; t0 0,8 : 9,825 ; sa 0,6 : 9,847 ; cont 0 : 9,840 ; cont 4 : 9,821. Série 5, Lourd, 3 graines : wave 0,25 : 9,735 ; wave 1,0 : 9,738 ; wave 2,5 : 9,950 (syc6x6 à 12,649, bassin raté). Lecture : seul « une vague ou trop peu de vagues » et « pas de recuit » (+0,07) dépassent le bruit ; aucune différence nette entre les autres réglages. Retenu : t0 0,2, t1 0,005, sa 0,3, rounds 3, wave 0,25, cont 2, frac 0,3, ntop 8, k 8. Rien réglé sur le holdout.
**Résultats complets, 11 graines, médiane (meilleur) de log10(flops), log2 RAM médian** :
```
graphe          cotengra pleine p.   cycle2 rejeu (defaut)  cycle2 rejeu (plafond)  cycle4 Rapide        cycle4 Lourd
qaoa40_p2       7.688 l2 19.00       7.615 (7.612) l2 19    7.674 (7.612) l2 19     7.635 (7.612) l2 19  7.615 (7.612)
qaoa60_p2       9.384 l2 24.00       9.412 (9.308) l2 24    9.417 (9.312) l2 24     9.489 (9.258) l2 24  9.222 (9.174)
syc5x5_d12      9.064 l2 23.00       9.059 (9.055) l2 23    9.063 (9.058) l2 23     9.057 (9.055) l2 23  9.055 (9.053)
syc6x6_d12     11.385 l2 30.00      11.894 (11.424) l2 31  11.912 (11.823) l2 30    11.679 (11.396) l2 30 11.329 (11.285)
chem1           9.060 l2 23.17       9.139 (9.060) l2 23.75 9.060 (9.060) l2 23.17   9.060 (9.060) l2 23.17 9.060 (9.060)
chem2          12.103 l2 33.92      12.815 (12.815) l2 31.17 12.785 (12.770) l2 31.75 12.103 (12.103) l2 33.92 12.103 (12.103)
moyenne entr.   9.781 l2 25.52       9.989 (9.879) l2 25.32  9.985 (9.939) l2 25.15  9.837 (9.747) l2 25.52  9.731 (9.715)
qaoa50_hold*    8.777 l2 23.00       9.091 (8.924) l2 23    9.181 (8.843) l2 23     8.942 (8.859) l2 23  8.832 (8.731) l2 22
syc5x6_hold*    9.816 l2 26.00      10.108 (9.928) l2 26   10.276 (10.108) l2 26     9.931 (9.816) l2 26  9.789 (9.737)
chem_hold*      9.694 l2 23.75       9.694 (9.694) l2 23.75  9.694 (9.694) l2 23.75  9.694 (9.694) l2 23.75 9.694 (9.694)
moyenne hold.   9.429 l2 24.25       9.631 (9.515) l2 24.25  9.717 (9.548) l2 24.25  9.522 (9.456) l2 24.25 9.438 (9.387)
```
Le cycle 2 « défaut » est le code de master (commit 1f17b83) compilé à part avec le patch minimal `bench/cycle2_rejeu.patch` (11 graines, sortie JSON, option de plafond) ; le « plafond » est ce même code avec `max_width` = cotengra (squelettes plus larges écartés, repli sur le défaut s'il n'en reste aucun, plafond de la reconfiguration = plafond cotengra).
**Verdict de record calculé par le code (cycle 4 Rapide contre le cycle 2 rejoué par défaut, 11 graines)** : sous-critère 1 variation moyenne d'entraînement = -0,1518 (seuil -0,05) OK ; sous-critère 2 pire recul = +0,0769 (qaoa60 ; seuil +0,10) OK ; sous-critère 3 réécrit (log2 RAM <= max(RAM du rejeu + 1, max_width)) : OK sur les 6 graphes (syc6x6 : 30 contre 31 ; chem2 : 33,92 contre 31,17, borne max_width 33,92). **RECORD BATTU.** Contre le cycle 2 rejoué avec le plafond cotengra : -0,1480, +0,0718, RAM OK, aussi record. Holdout (information) : -0,1086 et -0,1948, aucun recul, pas de signal de sur-ajustement. Réserve : le gain moyen vient surtout de chem2 (-0,712 contre le rejeu défaut, soit 0,119 de la moyenne d'entraînement) et de syc6x6 (-0,215) ; qaoa40 (+0,020) et qaoa60 (+0,077) reculent un peu au Rapide, dans le bruit et sous le seuil de 0,10.
**Tableau d'objectif (médiane Rust <= cible cotengra + 0,05 ; circuits au Lourd, chimie au Rapide)** : entraînement 6 ATTEINT sur 6 (qaoa40 -0,073 ; qaoa60 -0,162 ; syc5x5 -0,009 ; syc6x6 -0,056 ; chem1 +0,000 ; chem2 -0,000, écarts = médiane Rust moins cible, négatif = Rust meilleur) ; holdout 2 sur 3 (qaoa50_hold +0,055 NON ATTEINT, de 0,005 ; syc5x6_hold -0,027 ATTEINT ; chem_hold +0,000 ATTEINT).
**Monotonie (médiane Lourd <= médiane Rapide + 0,02)** : TENUE sur 6 graphes d'entraînement sur 6 (écarts -0,020 ; -0,267 ; -0,002 ; -0,350 ; 0 ; 0), et 3 sur 3 au holdout.
**Contrôle croisé** : `python3 pyref/crosscheck.py` recalcule par cotengra le meilleur arbre Rapide et Lourd de chaque graphe (`bench/rust_paths/cycle4_rapide.json`, `cycle4_lourd.json`) : concordance à 1e-9 sur les flops et la largeur, 18 arbres sur 18 ; tous les arbres de la session ont passé `Tree::verify` avant d'être comptés (le banc s'arrête sinon).
**Tests** : `cargo test --release` 29 verts (25 + 4 nouveaux). Seuils T1, T2, T3, T4, T5 tenus, aucun modifié. T3 (recuit seul 200 000 coups, départ aléatoire) : rapport recuit / optimum DP = 1,000 sur 5 réseaux sur 5 (seuil 1,10 sur 4 sur 5) ; T4 (contrôle positif) : départ aléatoire / optimum = 15,9 ; 16,6 ; 12,8 ; 25,1 ; 24,2, donc 5 sur 5 (seuil 4 sur 5) ; T2 : 0 violation sur 7 réseaux, pipeline qaoa40 à 19 bits de largeur 19,00 ; T5 : coût incrémental égal au coût recalculé à 1e-9 ; T1 : arbres du recuit (4 petits réseaux, 20 000 coups) et du pipeline (3 petits réseaux, 0,3 s) acceptés par `verify` et égaux à l'einsum à 1e-6. Un seul ajustement du test avant la première exécution réussie : la vérification numérique T1 du recuit a d'abord été écrite sur les 5 réseaux de 8 à 10 tenseurs, dont certains ont des dimensions de 8 que `einsum_naive` ne contracte pas en temps raisonnable (le test restait bloqué) ; elle a été déplacée sur les petits réseaux de `small_graphs`, comme le fait le test du cycle 2, sans toucher aucun seuil (1e-6, 100 %). T7 (monotonie) est calculé dans le banc, voir plus haut.
**Prédictions confrontées.** (1) record battu : VRAIE (-0,152). (2) le plafond cotengra seul rapporte surtout sur syc6x6 et qaoa60 et rien sur chem2 : FAUSSE sur le fond, le plafond seul au cycle 2 ne rapporte presque rien nulle part (moyenne d'entraînement 9,985 contre 9,989) ; rien sur chem2 est vrai (12,785). (3) objectif ATTEINT sur au moins la moitié des graphes et pas sur syc6x6 ni chem2 : moitié VRAIE (8 sur 9), mais FAUSSE pour syc6x6 (atteint au Lourd) et chem2 (atteint dès le Rapide). (4) recuit pas plus utile que la reconfiguration, gain surtout du plafond juste et des vagues : à moitié confirmée seulement, car le gain de chem2 (12,785 à 12,103) vient de la combinaison plafond cotengra, squelettes de partition et nouvelle fenêtre de largeur, pas du plafond seul ; l'ablation « sans recuit » à l'entraînement donne +0,07 (9,987 contre 9,913), à la limite du bruit ; non séparé : partition, recuit et vagues dans le gain de syc6x6. (5) monotonie sur au moins 5 sur 6 : VRAIE (6 sur 6).
**Échecs, limites, doutes.** (a) Sous le plafond cotengra, aucun squelette glouton n'est admis sur les quatre circuits (skel l10 glouton « inf » : tous plus larges que le plafond) : 100 % des meilleurs arbres des circuits viennent de la partition, la branche glouton du portfolio n'y sert à rien ; elle sert sur chem1, chem2, chem_hold. (b) qaoa50_hold manque l'objectif de 0,005 et dépasse la cible de 0,055 ; qaoa60 au Rapide recule contre le rejeu cycle 2 (+0,077). (c) Le temps réel dépasse le budget de 6,7 ms au maximum au Lourd (10006,7 ms), 4,4 ms au Rapide ; pool de threads compris, mais le budget de 10 s n'est pas tenu à la milliseconde. (d) Le compteur d'ignorés (> 128 indices) est 0 partout ; le compteur d'essais de nœud est remis à zéro à chaque appel et sa somme (par exemple 664 pour qaoa40 au Lourd) n'est pas cohérente avec le Rapide : compteur à ne pas exploiter, non vérifié. (e) Les cibles cotengra sont des médianes de 3 graines seulement, sa dispersion n'est pas mesurée. (f) Le banc compare un cycle 4 avec plafond cotengra à un cycle 2 sans (référence prescrite par les règles) ; la comparaison à plafond égal est la ligne « plafond cotengra » du rejeu. (g) Le multi-start et les vagues dépendent du temps réel, rien n'est reproductible bit à bit. (h) Le rejeu cycle 2 « plafond » est une adaptation minimale, pas une version optimisée du cycle 2 sous plafond. (i) Pas de rejeu cotengra pleine puissance dans la session, ses cibles viennent de `bench/cotengra_full_seeds.json` mesuré avant.

## Cycle 5, 2026-12-05 : optimisation bas niveau (hypothèse écrite AVANT toute optimisation, instrumentation seule codée)

**Branche** `cycle5`, issue de `master` (48d67c4, cycle 4). Premier commit de la branche = instrumentation SEULE (`src/prof.rs`, `src/profile.rs`, sous-commandes `profile`, `micro`, `golden`), aucun changement d'algorithme ni d'ordre de tirage.
**Hypothèse.** Le budget étant fixe, plus d'itérations par seconde donnent de meilleurs arbres à 1 s. Je prédis, avant d'avoir mesuré : (1) le temps-fil est surtout dans la reconfiguration (la DP de `optimal_sub_cap` : construction des masques en O(2^k x nombre d'indices locaux) et produit des dimensions par boucle sur les bits de u128 à chaque découpe) et dans le recuit (une allocation `Vec` par coup pour les indices candidats) ; (2) le glouton perd du temps en clones de `Vec<Vec<usize>>` à chaque tirage ; (3) la partition perd du temps en clones et allocations de petits vecteurs dans la coarsening et le FM. Facteurs d'accélération attendus (à confronter) : reconfiguration x2 à x4, recuit x1,5 à x2, glouton x1,3 à x2, partition x1,2 à x1,5. Effet sur la qualité attendu : positif mais petit, du même ordre que le bruit (0,05) sur la moyenne d'entraînement ; le banc dira. Contraintes : chaque optimisation garde des résultats identiques à graine et nombre d'itérations fixes (test de non-régression `golden`, empreintes FNV des chemins et des arbres, 9 graphes, 5 étapes, mesurées AVANT toute optimisation et conservées dans `bench/golden_cycle4.txt`).
**Compteurs.** Le compteur d'essais de nœud du cycle 4 (`dp::TRIED_NODES`) était une statique remise à zéro au début de chaque appel de `pipeline` ; les compteurs de `prof.rs` sont cumulatifs et on lit des instantanés avant et après. Le constat du cycle 4 (« sa somme, par exemple 664 pour qaoa40 au Lourd, n'est pas cohérente ») est lui-même FAUX : « 664 » est le début de `6640504` (ligne qaoa40 Lourd de `bench/bench_output_cycle4.txt`), qui est cohérent avec les 648 171 essais du Rapide (rapport 10,2 pour un budget 10 fois plus long). Le compteur remis à zéro par appel donnait donc bien le total d'un appel ; il est néanmoins remplacé par des compteurs cumulatifs (une seule source, par étape) pour pouvoir donner des débits par étape.

### Cycle 5 : résultats (mesurés ; session `bench/session_cycle5.sh`, sorties `bench/bench_output_cycle4_rejeu_session5.txt` et `bench/bench_output_cycle5.txt`, graines `bench/cycle4_rejeu_session5.json` et `bench/cycle5_seeds.json`)
**Propreté CPU** : `ps -eo pid,pcpu,comm --sort=-pcpu` avant le rejeu du cycle 4 et avant le banc du cycle 5 (le banc la vérifie lui-même et refuse sinon) : OK, seuls `claude` (4,4 %), `dockerd` (1,4 %) et `containerd` (0,8 %) visibles ; `top` pendant le banc : 707 % pour `tensor-opt`, rien d'autre.
**Réalisation.** `src/prof.rs` (compteurs cumulatifs par étape, lus par instantanés), `src/profile.rs` (sous-commandes `profile`, `micro`, `golden`). Optimisations, toutes à résultats identiques : (1) `dp.rs` : DP de reconfiguration par classes d'indices (indices de mêmes porteurs et même statut de sortie regroupés), masques de sous-ensembles par `U[s] & (sortie | U[~s])` au lieu d'une boucle sur tous les indices, produits des dimensions par tables d'octets, tampons réutilisés (`DpWork`) ; l'ancienne version reste comme référence (`optimal_sub_cap_ref`) ; (2) `reconf.rs` : tables de log2 des dimensions précalculées, fenêtres sans allocation, mémo des coûts de DP par fenêtre (clé 128 bits des listes d'indices des feuilles, de la sortie et du plafond ; on ne mémorise que le coût, un plan n'est jamais réutilisé, donc aucun risque de plan périmé ; interrupteur `MEMO_ON`) ; (3) `anneal.rs` : coûts de nœud en cache, tampon d'indices réutilisé, copie du meilleur arbre par `clone_from` ; (4) `partition.rs` : FM avec tampons hors de la boucle des passes, tas à clé en deux u64, tas initial par heapify ; (5) profil release `lto = "fat"`, `codegen-units = 1`. Un essai de gains FM incrémentaux (gains conservés dans `State`) a été fait puis retiré : identique mais sans gain mesuré. Ordre des tirages inchangé partout : aucune justification d'écart à consigner.
**Non-régression.** `bench/golden_cycle4.txt` : 45 empreintes FNV (9 graphes x glouton, partition, reconfiguration, réparation de largeur, recuit à nombre de coups fixe), produites par le code non optimisé ; le code du commit 48d67c4 (cycle 4) avec les seuls fichiers `prof.rs`/`profile.rs` ajoutés donne les mêmes 45 lignes (contrôle fait dans le worktree `../tensor-opt-c4`), et le code du cycle 5 aussi. Tests : `cargo test --release` 33 verts (29 + 4 : empreintes identiques au cycle 4 ; DP rapide égale à la DP de référence bit à bit sur plus de 500 fenêtres, coût, découpes et indices, avec contrôle positif qui voit une dimension corrompue ; mémo sans effet sur les arbres).
**Débits, mono-fil, travail fixe** (`profile::golden_run` à échelle 5, médiane de 3 passages alternés avant/après, `bench/micro_avant_x3.txt`, `bench/micro_apres_x3.txt`, facteurs `bench/micro_facteurs.json`), facteur après / avant en unités par seconde :
```
graphe        glouton partition reconf reconf_rep recuit
qaoa40_p2        0.91     1.27   5.91     7.69   1.45
qaoa60_p2        1.08     1.14   5.46     5.26   1.25
syc5x5_d12       0.92     1.19   6.74     5.15   1.35
syc6x6_d12       1.26     1.26   6.12     8.50   1.19
chem1            1.07     1.06   7.59     5.42   1.36
chem2            1.13     0.92  11.74     8.01   1.18
qaoa50_hold      0.99     1.20   6.75     5.89   1.34
syc5x6_hold      1.06     1.15   6.77     6.26   1.36
chem_hold        1.51     1.20  10.03     8.89   1.32
moy. géom.       1.09     1.15   7.23     6.64   1.31
```
La DP rapide seule (mémo éteint, `bench/micro_sans_memo_x3.txt`) donne x3,91 (x2,63 à x5,17) sur la reconfiguration ; le mémo ajoute le reste (x7,2 au total). Unités : glouton = tirages, partition = squelettes, reconf = essais de nœud, recuit = coups.
**Débits dans le pipeline réel** (8 fils, 1 s, 3 graines, plafond cotengra ; débit par seconde-fil passée dans l'étape, avant `bench/profil_avant.txt` et après `bench/profil_apres.txt`, détail par graphe et part du temps-fil dans les deux fichiers) : essais de nœud par seconde-fil x4,28 (qaoa40), x4,44 (qaoa60), x3,81 (syc5x5), x4,27 (syc6x6), x4,57 (qaoa50_hold), x5,84 (syc5x6_hold) ; sur chem1, chem2, chem_hold x40, x50, x33, chiffres trompeurs : les arbres y sont convergés, la plupart des essais tombent sur le mémo (5,9 millions de succès du mémo sur 8,7 millions d'essais pour chem1 sur 3 graines) et ne comptent presque plus de DP (15 856 plans). Recuit x1,16, x1,19, x1,11, x1,09, x1,24, x1,31 sur ces mêmes graphes (x1,31, x1,17, x1,32 sur la chimie). Glouton x0,90, x0,97, x0,85, x0,79, x0,96, x1,22 et partition x1,01, x1,05, x0,98, x0,91, x1,06, x1,29 : AUCUN gain net, parfois une perte (bruit machine à 8 fils, ou effet du LTO sur ces deux étapes, non démêlé). Répartition du temps-fil (qaoa60, avant -> après) : glouton 2,7 -> 2,8 % ; partition 31,3 -> 30,4 % (dont bisections 23,2 -> 21,7 %, la partition initiale des 8 essais de FM sur le graphe grossier pèse 17 % à elle seule) ; reconfiguration 44,6 -> 36,3 % (dont plans de DP 40 -> ~31 %) ; recuit 6,7 -> 13,9 %. Ces parts sont fixées par le partage du budget (`frac` = 0,3 pour les squelettes, le reste pour le raffinement), pas par le coût relatif des étapes : une étape plus rapide fait plus de travail dans la même tranche.
**Pourquoi partition et glouton n'ont pas bougé.** Le FM de la bisection pousse dans un tas, à chaque coup, une entrée par épingle de chaque arête du sommet déplacé, avec un tirage de l'aléa par entrée, et les entrées périmées sont recalculées au dépilage avec un nouveau tirage. Chaque entrée dupliquée influe sur le flux du générateur : supprimer les doublons ou les périmées changerait les arbres. Je n'ai donc gardé que des optimisations de constantes (tampons, clés de tas), pour un gain de 1,06 à 1,29 en mono-fil, et pas de réécriture qui change l'ordre des tirages. Le glouton est dominé par le calcul des scores (deux logarithmes par paire) et les files de priorité ; les allocations de clones de `Vec<Vec<usize>>` n'ont pas été traitées (part estimée à quelques % de 3 % du temps-fil, non mesurée).
**Tableau, médiane (meilleur) de log10(flops) sur 11 graines, log2 RAM médian** (`bench/bench_output_cycle5.txt`) :
```
graphe          cotengra pleine p.  cycle4 rejeu Rapide   cycle5 Rapide         cycle4 rejeu Lourd    cycle5 Lourd
qaoa40_p2        7.688 l2 19.00     7.921 (7.615) l2 19   7.615 (7.612) l2 19   7.615 (7.612) l2 19   7.613 (7.612)
qaoa60_p2        9.384 l2 24.00     9.423 (9.285) l2 24   9.272 (9.224) l2 24   9.229 (9.174) l2 24   9.217 (9.185)
syc5x5_d12       9.064 l2 23.00     9.057 (9.054) l2 23   9.056 (9.053) l2 23   9.055 (9.053) l2 23   9.053 (9.053)
syc6x6_d12      11.385 l2 30.00    11.708 (11.472) l2 30 11.432 (11.310) l2 30 11.337 (11.283) l2 30 11.278 (11.265)
chem1            9.060 l2 23.17     9.060 (9.060) l2 23.17 9.060 (9.060)        9.060 (9.060)         9.060 (9.060)
chem2           12.103 l2 33.92    12.103 (12.103) l2 33.92 12.103 (12.103)    12.103 (12.103)       12.103 (12.103)
moyenne entr.    9.781 l2 25.52     9.879 (9.765) l2 25.52 9.756 (9.727) l2 25.52 9.733 (9.714)      9.721 (9.713)
qaoa50_hold*     8.777 l2 23.00     8.912 (8.855) l2 23   8.846 (8.720) l2 22   8.835 (8.823) l2 22   8.822 (8.621)
syc5x6_hold*     9.816 l2 26.00     9.952 (9.843) l2 26   9.852 (9.758) l2 26   9.824 (9.669) l2 26   9.788 (9.753)
chem_hold*       9.694 l2 23.75     9.694 (9.694) l2 23.75 9.694 (9.694)        9.694 (9.694)         9.694 (9.694)
moyenne hold.    9.429 l2 24.25     9.519 (9.464) l2 24.25 9.464 (9.391) l2 23.92 9.451 (9.395)      9.434 (9.356)
```
**Verdict de record calculé par le code (cycle 5 Rapide contre le cycle 4 rejoué dans la même session, 11 graines)** : sous-critère 1 variation moyenne d'entraînement = -0,1224 (seuil -0,05) OK ; sous-critère 2 pire recul = +0,0000 (seuil +0,10), aucun graphe ne recule, OK ; sous-critère 3 réécrit OK sur les 6 graphes, sous-critère 3 bis (règle d'origine, RAM <= référence + 1) OK aussi. **RECORD BATTU.** Détail : qaoa40 -0,306 ; qaoa60 -0,150 ; syc5x5 -0,002 ; syc6x6 -0,276 ; chem1 et chem2 0. Holdout (information) : -0,0552 (qaoa50 -0,066, syc5x6 -0,100, chem_hold 0), aucun recul, pas de signal de sur-ajustement. Au Lourd (information, le critère officiel est au Rapide) : -0,0125, record NON battu à ce budget. **Réserves, à lire avec le verdict** : (a) le rejeu du cycle 4 de cette session est plus mauvais que sa mesure d'origine (moyenne d'entraînement 9,879 contre 9,837 ; qaoa40 7,921 contre 7,635) : sur la référence du cycle 4 d'origine (9,837) le gain serait de -0,081, encore au-dessus du seuil ; (b) sans qaoa40 la baisse moyenne des cinq autres graphes serait de -0,071 par graphe sur six, soit encore -0,0714 en moyenne d'entraînement (-0,428 / 6), au-dessus du seuil de 0,05 ; (c) la baisse est surtout sur les deux graphes où l'accélération de la reconfiguration compte (qaoa40, syc6x6 : +4 à +6 fois d'essais de nœud), rien sur syc5x5 et la chimie, déjà à l'optimum ; (d) dispersion des 11 graines Rapide : qaoa40 cycle 4 de 7,615 à 8,200, cycle 5 de 7,612 à 7,648 ; syc6x6 cycle 4 de 11,472 à 12,163, cycle 5 de 11,310 à 11,836. L'effet est donc surtout une queue de mauvaises graines plus courte et une médiane plus basse.
**Prédictions confrontées (hypothèse écrite avant de coder).** (1) Reconfiguration x2 à x4 : DÉPASSÉE (x7,2 en mono-fil avec le mémo, x3,9 sans, x3,8 à x5,8 en pipeline). (2) Recuit x1,5 à x2 : MANQUÉE, x1,3 (x1,1 à x1,3 en pipeline). (3) Glouton x1,3 à x2 : FAUSSE, x1,09. (4) Partition x1,2 à x1,5 : FAUSSE, x1,15 en mono-fil, ~x1,0 en pipeline. (5) Effet qualité positif mais petit, du même ordre que le bruit : FAUSSE pour le sens du mot « petit » : -0,12 au Rapide, soit deux fois le seuil de record, mais lié au rejeu bruité (réserve a). (6) Le temps-fil est surtout dans la reconfiguration : VRAIE avant (44,6 % pour qaoa60, DP 40 %, contre 31 % à la partition), moins vrai après (36,3 %), parce que la tranche de raffinement est fixée par le budget.
**Contrôle croisé** : `python3 pyref/crosscheck.py` recalcule par cotengra le meilleur arbre Rapide et Lourd de chaque graphe (`bench/rust_paths/cycle5_rapide.json`, `cycle5_lourd.json`) : concordance à 1e-9 sur les flops et la largeur, 18 arbres sur 18. Tous les arbres de la session ont passé `Tree::verify`.
**Temps réel** : Rapide médiane 1000,3 à 1001,0 ms, max 1010,4 ms (syc5x5) ; Lourd médiane 10000,3 à 10000,8 ms, max 10009,2 ms.
**Doutes.** (i) Le facteur « après sur avant » du pipeline compare des profils de 3 graines de 1 s, bruit d'environ 10 à 15 % ; le mono-fil est une médiane de 3 passages mais l'« avant » est mesuré par le binaire du cycle 4 avec les seuls fichiers de profil ajoutés. (ii) Les facteurs x33 à x50 de la chimie sont des artefacts du mémo, sans portée sur la qualité (déjà à l'optimum). (iii) L'effet du LTO seul n'a pas été isolé du reste sur le banc de qualité. (iv) Un gain de qualité attribuable aux seules optimisations n'est pas démontré : le cycle 4 rejoué est la seule référence, sa variance de session à session (+0,04 en moyenne) est du même ordre que la moitié du gain.

### Cycle 5, partie B : cotengra pleine puissance à 5 graines (`pyref/cotengra_full_seeds.py --cinq`, graines 3 et 4 ajoutées dans `bench/cotengra_full_seeds5.json`, journal `bench/cotengra_full_seeds5.log`, après la fin de tous les bancs Rust ; `bench/cotengra_full_seeds.json` à 3 graines n'est pas modifié et reste la source du plafond de RAM)
Tableau d'objectif recalculé SANS relancer Rust (`python3 pyref/objectif.py`, sortie `bench/objectif_cycle5.txt`) : 6 sur 6 à l'entraînement et 3 sur 3 au holdout avec 3 graines ET avec 5 graines. Écarts à 5 graines : qaoa40 -0,005 ; qaoa60 -0,097 ; syc5x5 -0,011 ; syc6x6 -0,107 ; chem1 0 ; chem2 0 ; qaoa50_hold +0,043 ; syc5x6_hold -0,129 ; chem_hold 0. Médianes cotengra qui changent : qaoa40 7,688 -> 7,618 ; qaoa60 9,384 -> 9,314 ; syc5x6_hold 9,816 -> 9,917 ; autres inchangées à 0,001 près. **La largeur médiane de syc6x6_d12 change : 30 -> 31 bits** (graines 0 à 4 : 30, 30, 31, 31, 31) ; le plafond du banc est resté 30 (celui des 3 graines), comme demandé ; moyenne à 5 graines : 9,757 (entraînement), 9,463 (holdout). Rien n'est rejoué.
