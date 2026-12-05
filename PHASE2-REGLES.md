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

## Ajout du 2026-12-05, décisions de Jules après le cycle 2 (écrit avant tout résultat du cycle 4)

### Objectif de victoire contre cotengra pleine puissance
- Référence : cotengra pleine puissance (`max_repeats=128`, `parallel=8`), mesuré sur **3 graines** ; on prend la médiane. Mesure lancée seule sur la machine, après la fin des bancs Rust chronométrés, jamais en parallèle. Passage à 5 graines avant `REPORT.md` si les scores sont serrés.
- **Circuits** (qaoa*, syc*) : Rust au budget Lourd (10 s), en médiane des 5 graines, doit être ≤ médiane cotengra pleine puissance + 0,05 en log10(flops), graphe par graphe.
- **Chimie** (chem*) : même exigence au budget Rapide (1 s).
- Le tableau d'objectif est calculé par le code, graphe par graphe, entraînement et holdout séparés.

### Équité sur la RAM
- Le plafond de largeur devient un **paramètre d'entrée du problème** (`--max-width`, en log2), et non une constante de l'optimiseur. Sans paramètre, le comportement actuel est conservé : plafond = largeur du meilleur squelette.
- Pour la comparaison à cotengra pleine puissance, le banc passe à Rust, sur chaque graphe, `max_width` = la largeur log2 de l'arbre de cotengra pleine puissance (médiane des graines). Le plafond de Rust n'est donc jamais plus sévère que la RAM réellement consommée par cotengra. C'est une donnée du problème fournie par le banc. L'optimiseur ne lit jamais les fichiers de cotengra.
- Le sous-critère 3 du record devient : log2(RAM) ≤ max(RAM du record précédent + 1 bit, `max_width` fourni), sur chaque graphe d'entraînement.

### Cycle 4, priorités ajoutées
- Progression monotone en fonction du budget. On garde strictement le meilleur arbre, toutes passes confondues, et on découpe le budget en paliers pour ne pas affamer l'exploration au profit d'un seul long raffinement. Un test vérifie, sur l'entraînement, que la médiane à 10 s n'est jamais pire que la médiane à 1 s, avec une tolérance de 0,02 en log10(flops), écrite ici avant la mesure.
- Supprimer la limite des 128 indices de la DP locale (bitset fixe `[u64; 4]` ou `[u64; 8]`, sans allocation), si le compteur du cycle 3 montre qu'elle se déclenche sur chem2 ou syc6x6.
