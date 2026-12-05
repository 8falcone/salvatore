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
