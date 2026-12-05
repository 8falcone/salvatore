# TODO

## Phase 2 (non commencée, 5 cycles)

1. Cycle 1 : partitionnement récursif du réseau (bissection de l'hypergraphe) pour construire l'arbre de haut en bas, comparé au greedy de la phase 1 et à cotengra sur les six graphes.
2. Cycle 2 : recuit simulé sur l'arbre de contraction (coup = rotation locale de sous-arbre), température et critère documentés, graines fixes.
3. Cycle 3 : échanges de sous-arbres (reconfiguration) pour réduire le coût.
4. Cycle 4 : équilibrage FLOPs contre RAM, ou slicing d'indices, avec objectif combiné explicite et vérification numérique sur petits réseaux.
5. Cycle 5 : portfolio parallèle (rayon, plusieurs graines et méthodes, meilleur arbre retenu), temps de calcul comparé à cotengra à budget égal.

Règle de chaque cycle : tout arbre produit passe par `Tree::verify` avant d'être compté, et son coût est recalculé par cotengra (`pyref/crosscheck.py` étendu).

## Restes de la phase 1

- Les temps cotengra dépendent de la machine et du parallélisme (8 processus) : à rejouer avant toute conclusion de vitesse.
- Pas de graine commune garantie pour le parallélisme de cotengra : relancer plusieurs fois pour mesurer la dispersion.
