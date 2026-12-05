# TODO

## Phase 2 (cycles 1 et 2 faits le 2026-12-05, records battus ; cycle 3 fait, record non battu de 0,008 ; reste 4 et 5)

1. FAIT. Cycle 1 : glouton aléatoire à critère de réduction de taille, multi-start rayon (voir RESEARCH_LOG.md). Idée non retenue pour l'instant : partitionnement récursif (bissection), qui pourrait combler l'écart restant à cotengra pleine puissance (0,7 à 0,9 ordre sur l'entraînement).
2. FAIT. Cycle 2 : reconfiguration locale de sous-arbres (DP exacte sur k = 8 feuilles) sur les 8 meilleurs arbres gloutons, mode RAM à plafond dur, record battu (-0,61 en moyenne d'entraînement). Reste à 0,24 ordre de cotengra pleine puissance.
3. FAIT (échec, branche `cycle3-echec`, pas fusionné). Cycle 3 : partitionnement récursif en Rust (`src/partition.rs`), -0,042 contre -0,05 exigé, voir RESEARCH_LOG.md. Les squelettes de partition sont meilleurs que les gloutons avant reconfiguration mais la reconfiguration les ramène au même niveau. Pistes pour la suite : reconfiguration plus forte (k plus grand, recuit, moves de rotation) qui profiterait aux squelettes de partition, plafond RAM en objectif combiné (cycle 4), partition à poids de sommet et arêtes externes comme kahypar, k-way.
4. FAIT. Cycle 4 : pipeline hybride (portfolio glouton/partition, reconfiguration, recuit sur l'arbre par rotations, vagues, plafond RAM = cotengra via `max_width`), record BATTU (-0,152 en moyenne d'entraînement contre le cycle 2 rejoué à 11 graines), objectif atteint sur 6 graphes d'entraînement sur 6 et 2 holdout sur 3, voir RESEARCH_LOG.md. Code fusionné sur master.
5. FAIT. Cycle 5 : optimisation bas niveau (DP rapide + mémo : reconfiguration x3,9 à x7,2 en mono-fil ; recuit x1,3 ; partition x1,15 ; glouton x1,09), record BATTU au Rapide contre le cycle 4 rejoué (-0,1224), objectif 9 sur 9 avec 3 et 5 graines cotengra, voir RESEARCH_LOG.md et REPORT.md. Code sur master.

Règle de chaque cycle : tout arbre produit passe par `Tree::verify` avant d'être compté, et son coût est recalculé par cotengra (`pyref/crosscheck.py` étendu).

## Après le cycle 5

- Partition et glouton n'ont pas été accélérés (l'ordre des tirages du FM les verrouille) ; la partition initiale à 8 essais de FM sur le graphe grossier pèse 17 % du temps-fil : piste, à décider (changer l'ordre des tirages exigerait de re-banc).
- Le rejeu du cycle 4 varie de 0,04 d'une session à l'autre : un gain attribuable aux seules optimisations n'est pas démontré.
- Largeur médiane de cotengra de syc6x6 : 31 à 5 graines contre 30 à 3 graines ; plafond non répercuté, à décider si on rejoue.
- Le cycle 5 d'origine (portfolio parallèle, temps comparé à cotengra à budget égal) n'a pas été fait : remplacé par l'optimisation bas niveau.

## Après le cycle 4

- Pistes si l'on rouvre l'algorithme : qaoa50_hold manque l'objectif de 0,005 ; ablation partition / recuit / vagues non faite ; compteur d'essais de nœud à réparer ; budget Lourd dépassé de 7 ms au pire.
- Le cycle 5 (optimisation bas niveau, temps de calcul comparé à cotengra à budget égal) n'est PAS commencé.

## Restes de la phase 1

- Les temps cotengra dépendent de la machine et du parallélisme (8 processus) : à rejouer avant toute conclusion de vitesse.
- Pas de graine commune garantie pour le parallélisme de cotengra : relancer plusieurs fois pour mesurer la dispersion.

## Après le cycle 1

- `src/dp.rs` (optimum exhaustif, n <= 16) est prêt pour valider le cycle 2.
- Le « Rapide » de cotengra ne tient pas 1 s (3 à 8,5 s mesurés sur les grands graphes) : dire à chaque comparaison que ce n'est pas à temps réel égal, ou trouver un moyen d'interrompre un essai.
- Sur les graphes chimie à hyperarêtes, le glouton plafonne au-dessus de cotengra (0,1 à 0,7 ordre) : cible du recuit ou de la reconfiguration.

## Après le cycle 2

- Le plafond RAM est une règle dure ; l'objectif combiné flops + pénalité de taille (cycle 4) reste à faire.
- chem2 et chem_hold n'avancent presque pas avec la reconfiguration (plafonnés par la famille de départ).
- Le partage frac 0,3 / ntop 8 / k 8 n'est pas optimisé (bruit 0,07 sur la moyenne, plus grand que les écarts mesurés).

## Après le cycle 3

- Le code du cycle 3 est sur la branche `cycle3-echec` seulement ; `master` reste au cycle 2. À fusionner si le cycle 4 ou 5 s'appuie sur la partition.
- Le plafond RAM (largeur du meilleur squelette) étrangle les circuits quand le meilleur squelette est une partition étroite : le cycle 4 (objectif combiné flops + RAM) est la suite naturelle.
- chem1 du cycle 2 est bimodal (9,060 ou 9,139) : médiane sur 5 graines instable, à ne pas lire comme un effet du budget.
- Le bruit d'un passage du banc à l'autre (environ 0,03 sur la moyenne d'entraînement) est plus grand que le seuil de record à 0,05 pour un gain de cet ordre : envisager 10 graines pour les cycles suivants (non décidé).
