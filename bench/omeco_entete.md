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
