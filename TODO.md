# TODO

## Phase 2 (cycle 1 fait le 2026-12-05 : glouton aléatoire, record battu ; reste 2 à 5)

1. FAIT. Cycle 1 : glouton aléatoire à critère de réduction de taille, multi-start rayon (voir RESEARCH_LOG.md). Idée non retenue pour l'instant : partitionnement récursif (bissection), qui pourrait combler l'écart restant à cotengra pleine puissance (0,7 à 0,9 ordre sur l'entraînement).
2. Cycle 2 : recuit simulé sur l'arbre de contraction (coup = rotation locale de sous-arbre), température et critère documentés, graines fixes.
3. Cycle 3 : échanges de sous-arbres (reconfiguration) pour réduire le coût.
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
