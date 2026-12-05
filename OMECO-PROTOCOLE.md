# Banc salvatore contre OMECO : protocole fixé AVANT tout calcul (05/12/2026)

Raison : OMECO (github.com/GiggleLiu/omeco, Rust + Python, TreeSA) revendique de battre cotengra hyper à 90 s.
Avant toute annonce de salvatore, on mesure les deux outils dans les mêmes conditions. Rien de ce
fichier ne se modifie après le premier calcul ; tout écart s'écrit dans `OMECO-RESULTATS.md`, daté, avec sa raison.

## Versions
- salvatore : commit `7f08545` (étiquette `py-v0.2.0`), module Python installé par `maturin develop --release`.
- OMECO : 0.2.6 depuis le sdist PyPI (compilé sur la VM), réglages par défaut sauf ceux écrits ici.
- cotengra 0.8.4 (`pyref/lib`) pour le contrôle croisé.

## Graphes
Les 9 de `bench/graphs/` : qaoa40_p2, qaoa60_p2, syc5x5_d12, syc6x6_d12, chem1, chem2, qaoa50_hold, syc5x6_hold, chem_hold.
Aucun réglage par graphe, pour aucun des deux outils.

## Mesure
- Coût : log10(flops) et log2(largeur) dans la convention de `REPORT.md`, recalculés par `salvatore.contraction_cost`
  sur l'arbre rendu (converti en chemin SSA), jamais lus dans la sortie de l'outil. Contrôle croisé par
  cotengra (`ContractionTree.from_path`) sur le meilleur arbre de chaque (outil, graphe, budget) : concordance à 1e-9 exigée.
- Plafond de largeur : médiane log2 de cotengra pleine puissance, 3 graines (`bench/cotengra_full_seeds.json`),
  comme au banc de salvatore. salvatore : `max_width`. OMECO : `sc_target` (ou l'équivalent de son API) à la même valeur.
  Un arbre au-dessus du plafond est compté, signalé, et classé derrière tout arbre sous le plafond.
- Budgets : 1 s et 10 s de temps réel par appel, mesurés en Python autour de l'appel, conversion comprise.
  Les deux outils ont les 8 cœurs ; on consigne combien OMECO en occupe réellement.
- Contrôle du temps d'OMECO : s'il a un paramètre de temps limite, on l'utilise. Sinon, boucle « à tout moment » :
  appels successifs de TreeSA (paramètres par défaut, graine différente à chaque appel, `ntrials` = nombre de fils
  si les essais sont parallèles), on ne lance pas un nouvel appel si le temps écoulé plus la durée du précédent dépasse
  le budget ; on garde le meilleur arbre. Le temps réel effectif est rapporté.
- Référence en plus : un appel unique d'OMECO avec ses réglages par défaut complets, sans budget, temps rapporté.
- Graines : 11 par (outil, graphe, budget) ; on rapporte la médiane et le meilleur, jamais le seul meilleur.
- salvatore est REJOUÉ dans la même session (pas de reprise des chiffres de `REPORT.md`).
- CPU propre vérifié par `ps` avant chaque série, un seul outil à la fois.

## Critère écrit d'avance
Par budget, en médiane, écart = salvatore moins OMECO (négatif = salvatore meilleur), sur les 9 graphes :
- « salvatore plus rapide qu'OMECO à ce budget » est autorisé dans une annonce si l'écart est <= 0 sur au moins 7 graphes
  sur 9 ET si l'écart moyen est <= -0,05.
- « comparable » si l'écart moyen est dans [-0,05 ; +0,05] ; aucune phrase de supériorité alors.
- Sinon OMECO est meilleur, et c'est écrit tel quel.
Quel que soit le résultat, le tableau complet est publié avec l'annonce, s'il y en a une.

## Limites connues d'avance
9 graphes synthétiques choisis pour salvatore (ils ont servi à le régler : 6 d'entraînement) ; OMECO n'a pas eu ce
privilège, ce qui biaise en faveur de salvatore et sera écrit. Les instances publiées par OMECO (king graph,
surface code d=21, Sycamore-53) ne sont pas dans ce banc.
