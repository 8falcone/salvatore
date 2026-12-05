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
