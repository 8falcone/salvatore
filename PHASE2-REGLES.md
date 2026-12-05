# Règles de la phase 2 (fixées le 2026-12-05, avant tout calcul)

Ces règles valent pour les cinq cycles. On ne les change pas en cours de cycle pour faire passer un résultat.

## Graphes
- **Entraînement** : les 6 graphes de la phase 1. C'est sur eux seuls qu'on règle les paramètres.
- **Holdout** : `qaoa50_hold`, `syc5x6_hold`, `chem_hold`, générés par les mêmes générateurs, mais avec des graines neuves jamais utilisées pour régler quoi que ce soit. Leur famille de paramètres est fixée avant de voir un seul résultat, sans regarder le coût d'aucun optimiseur. On les mesure et on les consigne, mais on ne règle rien dessus. Si un cycle gagne sur l'entraînement et perd sur le holdout, c'est écrit comme un signal de sur-ajustement.

## Budgets et répétitions
- Budget **Rapide** = 1 s de temps réel (wall clock), 8 cœurs. Budget **Lourd** = 10 s.
- Toute méthode aléatoire (Rust ou cotengra) tourne avec **5 graines**. On rapporte la médiane et le meilleur des 5, jamais le seul meilleur.
- cotengra bridé : `HyperOptimizer(max_time=1.0 ou 10.0, max_repeats très grand, parallel=8)`. Le temps rapporté est le temps réel mesuré, démarrage du pool de processus compris, et on le note s'il dépasse le budget.

## Critère de record, fixé d'avance
Un cycle **bat le record** si, au budget Rapide et en médiane des 5 graines :
1. la moyenne de log10(flops) sur les 6 graphes d'entraînement baisse d'au moins 0,05 ;
2. aucun graphe d'entraînement ne recule de plus de 0,10 en log10(flops) ;
3. log2(RAM) ne recule de plus de 1 bit sur aucun graphe d'entraînement.

Sinon le cycle est consigné comme échec ou résultat neutre, et son code ne va pas sur `master` : branche `cycleN-echec`, ou code inactif derrière une option.

## Validité
- Chaque arbre est passé au vérificateur strict avant d'être compté.
- `cargo test --release` doit rester vert. Tout nouvel algorithme reçoit au moins un test qui le compare à une vérité connue (programmation dynamique exhaustive sur un petit réseau, contraction numérique).
- Aucun chemin, graine ou constante propre à un graphe de test dans l'optimiseur.

## Consignation
- `RESEARCH_LOG.md` reçoit une entrée par cycle : hypothèse, chiffres complets (entraînement, holdout, les deux budgets si pertinent), verdict selon le critère ci-dessus, échecs compris.
- Un commit par cycle qui bat le record, message en français terminé par `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Pas de push.
- Prose sans tiret cadratin ni double tiret.
