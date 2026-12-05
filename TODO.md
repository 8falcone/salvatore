# TODO

## Phase 2 (cycles 1 et 2 faits le 2026-12-05, records battus ; reste 3 à 5)

1. FAIT. Cycle 1 : glouton aléatoire à critère de réduction de taille, multi-start rayon (voir RESEARCH_LOG.md). Idée non retenue pour l'instant : partitionnement récursif (bissection), qui pourrait combler l'écart restant à cotengra pleine puissance (0,7 à 0,9 ordre sur l'entraînement).
2. FAIT. Cycle 2 : reconfiguration locale de sous-arbres (DP exacte sur k = 8 feuilles) sur les 8 meilleurs arbres gloutons, mode RAM à plafond dur, record battu (-0,61 en moyenne d'entraînement). Reste à 0,24 ordre de cotengra pleine puissance.
3. Cycle 3 (à redéfinir, la reconfiguration est faite) : recuit simulé sur l'arbre, ou reconfiguration avec k plus grand / moves de rotation, ou partitionnement récursif pour les graphes chimie et syc6x6.
4. Cycle 4 : équilibrage FLOPs contre RAM, ou slicing d'indices, avec objectif combiné explicite et vérification numérique sur petits réseaux.
5. Cycle 5 : portfolio parallèle (rayon, plusieurs graines et méthodes, meilleur arbre retenu), temps de calcul comparé à cotengra à budget égal.

Règle de chaque cycle : tout arbre produit passe par `Tree::verify` avant d'être compté, et son coût est recalculé par cotengra (`pyref/crosscheck.py` étendu).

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
