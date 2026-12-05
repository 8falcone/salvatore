use crate::cost::cost;
use crate::dense::*;
use crate::generators::*;
use crate::graph::Hypergraph;
use crate::optimizer::greedy_ssa;
use crate::tree::Tree;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn random_ssa(n: usize, seed: u64) -> Vec<(usize, usize)> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut act: Vec<usize> = (0..n).collect();
    let mut path = Vec::new();
    let mut next = n;
    while act.len() > 1 {
        act.shuffle(&mut rng);
        let a = act.pop().unwrap();
        let b = act.pop().unwrap();
        path.push((a, b));
        act.push(next);
        next += 1;
    }
    path
}

/// Petits réseaux : (graphe, a une hyperarête, a des indices ouverts)
fn small_graphs() -> Vec<(Hypergraph, bool, bool)> {
    vec![
        (chem_like(8, 3, 0, 0, &[2, 3], 1), false, false),
        (chem_like(9, 3, 2, 0, &[2, 2, 3], 2), true, false),
        (chem_like(8, 3, 1, 3, &[2, 2, 3], 3), true, true),
        (chem_like(12, 3, 1, 2, &[2, 2], 4), true, true),
        (qaoa(4, 1, 5), false, false),
    ]
}

#[test]
fn les_petits_reseaux_ont_les_proprietes_annoncees() {
    for (g, hyper, open) in small_graphs() {
        assert_eq!(g.counts().iter().any(|&c| c >= 3), hyper);
        assert_eq!(!g.output.is_empty(), open);
    }
}

#[test]
fn greedy_arbre_aleatoire_et_einsum_naif_concordent() {
    for (k, (g, _, _)) in small_graphs().into_iter().enumerate() {
        if g.n_tensors() > 12 || k == 4 {
            continue;
        }
        let ts = random_tensors(&g, 100 + k as u64);
        let t_gr = Tree::from_ssa(&g, &greedy_ssa(&g)).unwrap();
        let t_rd = Tree::from_ssa(&g, &random_ssa(g.n_tensors(), 7 + k as u64)).unwrap();
        t_gr.verify(&g).unwrap();
        t_rd.verify(&g).unwrap();
        let r_gr = contract_tree(&g, &t_gr, &ts, false);
        let r_rd = contract_tree(&g, &t_rd, &ts, false);
        let r_ref = einsum_naive(&g, &ts);
        assert!(rel_diff(&g, &r_gr, &r_ref, &g.output) < 1e-6, "greedy vs einsum, graphe {k}");
        assert!(rel_diff(&g, &r_rd, &r_ref, &g.output) < 1e-6, "aleatoire vs einsum, graphe {k}");
    }
}

#[test]
fn controle_positif_contraction_fausse_detectee() {
    // règle fausse (somme des indices partagés par la paire, hyperarête et ouverts ignorés)
    let g = &small_graphs()[2].0;
    let ts = random_tensors(g, 55);
    let t = Tree::from_ssa(g, &greedy_ssa(g)).unwrap();
    let bonne = einsum_naive(g, &ts);
    let fausse = contract_tree(g, &t, &ts, true);
    assert!(rel_diff(g, &fausse, &bonne, &g.output) > 1e-6);
    // données altérées d'une seule valeur, mêmes formes : doit être vu
    let mut ts2 = ts.clone();
    ts2[0].data[0] += 0.5;
    let alteree = contract_tree(g, &t, &ts2, false);
    assert!(rel_diff(g, &alteree, &bonne, &g.output) > 1e-6);
    // et le comparateur ne crie pas faux sur l'identique
    assert!(rel_diff(g, &contract_tree(g, &t, &ts, false), &bonne, &g.output) < 1e-6);
}

fn arbre_ok() -> (Hypergraph, Tree) {
    let g = small_graphs()[2].0.clone();
    let t = Tree::from_ssa(&g, &greedy_ssa(&g)).unwrap();
    t.verify(&g).unwrap();
    (g, t)
}

fn premiere_feuille(t: &Tree) -> usize {
    t.nodes.iter().position(|n| n.leaf.is_some()).unwrap()
}

#[test]
fn verificateur_rejette_feuille_dupliquee() {
    let (g, mut t) = arbre_ok();
    // une feuille d'indice 1 devient une copie de la feuille 0
    t.nodes[1].leaf = Some(0);
    let e = t.verify(&g).unwrap_err();
    assert!(e.contains("dupliquée") || e.contains("manquante"), "{e}");
}

#[test]
fn verificateur_rejette_feuille_manquante() {
    let (g, mut t) = arbre_ok();
    let k = g.n_tensors();
    // tronque : l'enfant gauche de la racine pointe vers l'enfant droit (sous-arbre partagé)
    let r = t.root;
    t.nodes[r].left = t.nodes[r].right;
    let e = t.verify(&g).unwrap_err();
    assert!(e.contains("deux fois") || e.contains("orphelin") || e.contains("manquante"), "{e}");
    let _ = k;
}

#[test]
fn verificateur_rejette_deux_racines_noeud_orphelin() {
    let (g, mut t) = arbre_ok();
    // ajoute un nœud feuille non rattaché
    t.nodes.push(crate::tree::Node { left: None, right: None, leaf: Some(0), inds: vec![] });
    let e = t.verify(&g).unwrap_err();
    assert!(e.contains("orphelin"), "{e}");
}

#[test]
fn verificateur_rejette_indice_faux_et_racine_fausse() {
    let (g, mut t) = arbre_ok();
    let v = (0..t.nodes.len()).find(|&v| t.nodes[v].leaf.is_none() && v != t.root).unwrap();
    t.nodes[v].inds.push(g.n_indices() - 1);
    t.nodes[v].inds.sort_unstable();
    t.nodes[v].inds.dedup();
    assert!(t.verify(&g).is_err());
    // racine qui garde un indice non ouvert
    let (g, mut t) = arbre_ok();
    let r = t.root;
    let non_ouvert = (0..g.n_indices()).find(|i| !g.output.contains(i)).unwrap();
    t.nodes[r].inds.push(non_ouvert);
    t.nodes[r].inds.sort_unstable();
    assert!(t.verify(&g).is_err());
    // racine qui perd un indice ouvert
    let (g, mut t) = arbre_ok();
    let r = t.root;
    t.nodes[r].inds.clear();
    assert!(t.verify(&g).is_err());
}

#[test]
fn verificateur_rejette_cycle_et_noeud_mal_forme() {
    let (g, mut t) = arbre_ok();
    let r = t.root;
    t.nodes[r].left = Some(r);
    assert!(t.verify(&g).is_err());
    let (g, mut t) = arbre_ok();
    let f = premiere_feuille(&t);
    t.nodes[f].left = Some(0); // feuille avec enfant
    assert!(t.verify(&g).is_err());
    let (g, mut t) = arbre_ok();
    let r = t.root;
    t.nodes[r].right = None; // unaire
    assert!(t.verify(&g).is_err());
    let (g, mut t) = arbre_ok();
    t.root = 10_000;
    assert!(t.verify(&g).is_err());
}

#[test]
fn chemin_ssa_invalide_rejete() {
    let g = &small_graphs()[0].0;
    let n = g.n_tensors();
    assert!(Tree::from_ssa(g, &[(0, 0)]).is_err());
    let mut p = greedy_ssa(g);
    p.pop();
    assert!(Tree::from_ssa(g, &p).is_err());
    let mut p = greedy_ssa(g);
    p[1] = (p[0].0, p[0].1); // réutilise des ids déjà consommés
    assert!(Tree::from_ssa(g, &p).is_err());
    assert_eq!(greedy_ssa(g).len(), n - 1);
}

#[test]
fn aller_retour_ssa_et_json() {
    for (name, g) in bench_graphs() {
        let p = greedy_ssa(&g);
        let t = Tree::from_ssa(&g, &p).unwrap();
        t.verify(&g).unwrap_or_else(|e| panic!("{name}: {e}"));
        let q = t.to_ssa(g.n_tensors());
        let t2 = Tree::from_ssa(&g, &q).unwrap();
        t2.verify(&g).unwrap();
        assert!((cost(&g, &t).flops - cost(&g, &t2).flops).abs() <= 1e-9 * cost(&g, &t).flops);
        let s = g.to_json_string();
        let g2 = Hypergraph::from_json_str(&s).unwrap();
        assert_eq!(g2.to_json_string(), s, "{name}: JSON non stable");
        let t3 = Tree::from_ssa(&g2, &greedy_ssa(&g2)).unwrap();
        t3.verify(&g2).unwrap();
        assert!((cost(&g2, &t3).log10_flops - cost(&g, &t).log10_flops).abs() < 1e-9, "{name}");
    }
}

#[test]
fn cout_connu_chaine_de_trois_matrices() {
    // A(i,j) B(j,k) C(k,l) ouvert i,l ; dims 2,3,4,5 ; ((AB)C)
    let g = Hypergraph::new(
        vec!["i".into(), "j".into(), "k".into(), "l".into()],
        vec![2, 3, 4, 5],
        vec![vec![0, 1], vec![1, 2], vec![2, 3]],
        vec![0, 3],
    )
    .unwrap();
    let t = Tree::from_ssa(&g, &[(0, 1), (3, 2)]).unwrap();
    t.verify(&g).unwrap();
    let c = cost(&g, &t);
    // AB : union {i,j,k} = 24 ; (AB)C : union {i,k,l} = 40
    assert_eq!(c.flops, 64.0);
    // intermédiaires : AB -> {i,k} = 8, racine {i,l} = 10 ; entrées : max 4*5 = 20
    assert!((c.log2_width - 10.0f64.log2()).abs() < 1e-12);
    assert!((c.log2_width_with_inputs - 20.0f64.log2()).abs() < 1e-12);
}

#[test]
fn les_six_graphes_sont_reproductibles() {
    let a = bench_graphs();
    let b = bench_graphs();
    assert_eq!(a.len(), 6);
    for ((n1, g1), (_, g2)) in a.iter().zip(&b) {
        assert_eq!(g1, g2, "{n1}");
    }
}

// ---------- Cycle 1 : programmation dynamique exhaustive et glouton aléatoire ----------

use crate::dp;
use crate::randgreedy::{greedy_draw, multistart, multistart_draws, Prep, SplitMix};
use std::time::Duration;

/// Énumère TOUS les chemins SSA d'un petit réseau et renvoie le plus petit coût, via `cost()`.
fn force_brute(g: &Hypergraph) -> f64 {
    fn rec(g: &Hypergraph, act: &mut Vec<usize>, next: usize, path: &mut Vec<(usize, usize)>, best: &mut f64) {
        if act.len() == 1 {
            let t = Tree::from_ssa(g, path).unwrap();
            *best = best.min(cost(g, &t).flops);
            return;
        }
        for i in 0..act.len() {
            for j in i + 1..act.len() {
                let (a, b) = (act[i], act[j]);
                let mut nxt: Vec<usize> = act.iter().cloned().filter(|&x| x != a && x != b).collect();
                nxt.push(next);
                path.push((a, b));
                rec(g, &mut nxt, next + 1, path, best);
                path.pop();
            }
        }
    }
    let mut best = f64::INFINITY;
    rec(g, &mut (0..g.n_tensors()).collect(), g.n_tensors(), &mut Vec::new(), &mut best);
    best
}

#[test]
fn dp_cout_connu_et_force_brute() {
    let g = Hypergraph::new(
        vec!["i".into(), "j".into(), "k".into(), "l".into()],
        vec![2, 3, 4, 5],
        vec![vec![0, 1], vec![1, 2], vec![2, 3]],
        vec![0, 3],
    )
    .unwrap();
    // ((AB)C) = 24 + 40 = 64 ; (A(BC)) = 60 + 30 = 90
    assert_eq!(dp::optimal(&g).0, 64.0);
    // réseaux de 5 tenseurs avec hyperarête et indices ouverts : DP = énumération complète
    for (k, g) in [chem_like(5, 3, 0, 0, &[2, 3], 11), chem_like(5, 3, 1, 2, &[2, 3, 4], 12), chem_like(6, 3, 1, 1, &[2, 3], 13)]
        .iter()
        .enumerate()
    {
        let (opt, path) = dp::optimal(g);
        let t = Tree::from_ssa(g, &path).unwrap();
        t.verify(g).unwrap();
        assert_eq!(cost(g, &t).flops, opt, "chemin DP incohérent, réseau {k}");
        let fb = force_brute(g);
        assert_eq!(opt, fb, "DP différent de l'énumération complète, réseau {k}");
        // le comparateur sait dire non : un arbre aléatoire n'est jamais meilleur, et DP n'est pas trivial
        let rd = cost(g, &Tree::from_ssa(g, &random_ssa(g.n_tensors(), 5)).unwrap()).flops;
        assert!(rd >= opt);
    }
}

#[test]
fn randgreedy_arbres_valides_et_verite_numerique() {
    for (k, (g, _, _)) in small_graphs().into_iter().enumerate() {
        let d = multistart_draws(&g, 50, 3 + k as u64);
        let t = Tree::from_ssa(&g, &d.path).unwrap();
        t.verify(&g).unwrap();
        let c = cost(&g, &t);
        assert!((c.flops - d.flops).abs() <= 1e-9 * c.flops, "coût interne différent de cost(), réseau {k}");
        if g.n_tensors() > 12 || k == 4 {
            continue;
        }
        let ts = random_tensors(&g, 200 + k as u64);
        let r = contract_tree(&g, &t, &ts, false);
        assert!(rel_diff(&g, &r, &einsum_naive(&g, &ts), &g.output) < 1e-6, "randgreedy vs einsum, réseau {k}");
    }
}

#[test]
fn randgreedy_deterministe_et_graphes_du_banc_valides() {
    let g = qaoa(40, 2, 4001);
    let (a, b) = (multistart_draws(&g, 5, 9), multistart_draws(&g, 5, 9));
    assert_eq!(a.path, b.path);
    let c = multistart_draws(&g, 5, 10);
    assert_ne!(a.path, c.path, "deux graines ne donnent pas le même arbre (contrôle que la graine compte)");
    let t = Tree::from_ssa(&g, &a.path).unwrap();
    t.verify(&g).unwrap();
    assert!((cost(&g, &t).flops - a.flops).abs() <= 1e-9 * a.flops);
    // multi-start parallèle sur graphe à hyperarêtes : arbre valide, coût recalculé concordant
    let h = chem_like(25, 4, 3, 3, CHEM_DIMS, 7003);
    let r = multistart(&h, Duration::from_millis(100), 1);
    let th = Tree::from_ssa(&h, &r.path).unwrap();
    th.verify(&h).unwrap();
    assert!((cost(&h, &th).flops - r.flops).abs() <= 1e-9 * r.flops);
    assert!(r.draws >= 1);
}

#[test]
fn randgreedy_contre_optimum_exhaustif_sur_8_a_10_tenseurs() {
    let reseaux = [
        chem_like(8, 3, 1, 2, &[2, 3, 4], 21),
        chem_like(9, 3, 2, 2, &[2, 3, 4, 8], 22),
        chem_like(10, 3, 1, 3, &[2, 2, 3, 4], 23),
        chem_like(10, 4, 2, 1, &[2, 3, 8], 24),
        chem_like(9, 3, 0, 0, &[2, 3, 4], 25),
    ];
    let mut egaux = 0;
    let mut pire = 1.0f64;
    for (k, g) in reseaux.iter().enumerate() {
        let (opt, _) = dp::optimal(g);
        let d = multistart_draws(g, 2000, 17);
        assert!(d.flops >= opt * (1.0 - 1e-9), "réseau {k} : le glouton bat l'optimum exhaustif, donc DP ou glouton faux");
        let greedy1 = cost(g, &Tree::from_ssa(g, &greedy_ssa(g)).unwrap()).flops;
        assert!(greedy1 >= opt * (1.0 - 1e-9));
        let ratio = d.flops / opt;
        pire = pire.max(ratio);
        if ratio <= 1.0 + 1e-9 {
            egaux += 1;
        }
        eprintln!("réseau {k} : optimum {opt:.0}, randgreedy {:.0} (x{ratio:.4}), greedy phase 1 {greedy1:.0}", d.flops);
    }
    // Seuil posé APRES la première exécution (3/5 observé, pire rapport 1,23) : le test garde
    // la validité (jamais sous l'optimum) et un plancher de qualité, il ne prétend pas à l'optimalité.
    assert!(egaux >= 3, "randgreedy trouve l'optimum sur {egaux}/5 réseaux seulement (pire rapport {pire})");
    assert!(pire < 1.5);
}

#[test]
fn greedy_draw_abandonne_si_la_borne_est_depassee() {
    let g = chem_like(10, 3, 1, 3, &[2, 2, 3, 4], 23);
    let p = Prep::new(&g);
    let mut rng = SplitMix(1);
    assert!(greedy_draw(&p, 1.0, 0.1, &mut rng, 1.0).is_none());
    let mut rng = SplitMix(1);
    assert!(greedy_draw(&p, 1.0, 0.1, &mut rng, f64::INFINITY).is_some());
}

// ---------- Cycle 2 : reconfiguration locale de sous-arbres ----------
// Seuils fixés AVANT la première exécution (voir RESEARCH_LOG.md, entrée Cycle 2), jamais abaissés.

use crate::reconf::reconfigure;

fn reseaux_8_a_10() -> Vec<Hypergraph> {
    vec![
        chem_like(8, 3, 1, 2, &[2, 3, 4], 21),
        chem_like(9, 3, 2, 2, &[2, 3, 4, 8], 22),
        chem_like(10, 3, 1, 3, &[2, 2, 3, 4], 23),
        chem_like(10, 4, 2, 1, &[2, 3, 8], 24),
        chem_like(9, 3, 0, 0, &[2, 3, 4], 25),
    ]
}

fn reconf_depuis_aleatoire(g: &Hypergraph, seed: u64, k: usize) -> (f64, f64, Tree) {
    let mut t = Tree::from_ssa(g, &random_ssa(g.n_tensors(), seed)).unwrap();
    let avant = cost(g, &t).flops;
    reconfigure(g, &mut t, k, f64::INFINITY, None, &mut SplitMix(seed), 0);
    t.verify(g).unwrap();
    (avant, cost(g, &t).flops, t)
}

#[test]
fn reconf_k_egal_n_donne_l_optimum_de_la_dp_globale() {
    let mut exacts = 0;
    for (i, g) in reseaux_8_a_10().iter().enumerate() {
        let (opt, _) = dp::optimal(g);
        let (_, apres, _) = reconf_depuis_aleatoire(g, 100 + i as u64, g.n_tensors());
        eprintln!("réseau {i} : DP globale {opt:.0}, reconfiguration k=n {apres:.0}");
        if (apres - opt).abs() <= 1e-9 * opt {
            exacts += 1;
        }
    }
    assert_eq!(exacts, 5, "k = n doit donner l'optimum exact sur 5 réseaux sur 5");
}

#[test]
fn reconf_ne_degrade_jamais_et_verite_numerique() {
    let mut graphes = reseaux_8_a_10();
    graphes.push(chem_like(25, 4, 3, 3, CHEM_DIMS, 7003));
    graphes.push(qaoa(40, 2, 4001));
    for (i, g) in graphes.iter().enumerate() {
        for k in [4, 5, 6] {
            for seed in 0..3u64 {
                let (avant, apres, _) = reconf_depuis_aleatoire(g, 300 + seed, k);
                assert!(apres <= avant * (1.0 + 1e-12), "réseau {i} k={k} : coût monté de {avant} à {apres}");
            }
        }
        // départ glouton phase 1 aussi
        let mut t = Tree::from_ssa(g, &greedy_ssa(g)).unwrap();
        let avant = cost(g, &t).flops;
        reconfigure(g, &mut t, 6, f64::INFINITY, None, &mut SplitMix(1), 2);
        t.verify(g).unwrap();
        assert!(cost(g, &t).flops <= avant * (1.0 + 1e-12));
    }
    for (k, (g, _, _)) in small_graphs().into_iter().enumerate() {
        if g.n_tensors() > 12 || k == 4 {
            continue;
        }
        let (_, _, t) = reconf_depuis_aleatoire(&g, 41 + k as u64, 5);
        let ts = random_tensors(&g, 500 + k as u64);
        let r = contract_tree(&g, &t, &ts, false);
        assert!(rel_diff(&g, &r, &einsum_naive(&g, &ts), &g.output) < 1e-6, "reconfiguré vs einsum, réseau {k}");
    }
}

#[test]
fn reconf_controle_positif_ameliore_les_arbres_aleatoires_et_dp_sub_egale_enumeration() {
    let reseaux = [
        chem_like(10, 3, 1, 3, &[2, 2, 3, 4], 31),
        chem_like(11, 3, 2, 2, &[2, 3, 4], 32),
        chem_like(12, 3, 1, 2, &[2, 3, 4, 8], 33),
        chem_like(12, 4, 2, 1, &[2, 3, 8], 34),
        chem_like(11, 3, 0, 0, &[2, 3, 4], 35),
    ];
    let mut meilleurs = 0;
    for (i, g) in reseaux.iter().enumerate() {
        let (avant, apres, _) = reconf_depuis_aleatoire(g, 7 + i as u64, 6);
        eprintln!("réseau {i} : arbre aléatoire {avant:.0} -> reconfiguré {apres:.0}");
        if apres < avant {
            meilleurs += 1;
        }
    }
    assert!(meilleurs >= 4, "k = 6 améliore strictement {meilleurs}/5 arbres aléatoires seulement");
    // DP généralisée appliquée aux entrées brutes = énumération complète (réseaux de dp_cout_connu_et_force_brute)
    for (k, g) in [chem_like(5, 3, 0, 0, &[2, 3], 11), chem_like(5, 3, 1, 2, &[2, 3, 4], 12), chem_like(6, 3, 1, 1, &[2, 3], 13)]
        .iter()
        .enumerate()
    {
        let plan = dp::optimal_sub(&g.dims, &g.inputs, &g.output).unwrap();
        assert_eq!(plan.cost, force_brute(g), "DP généralisée différente de l'énumération, réseau {k}");
    }
}

// Mode RAM (seuil fixé avant exécution) : avec plafond = largeur de l'arbre de départ (glouton phase 1),
// la largeur finale ne dépasse jamais le plafond (0 violation sur 7 réseaux), le coût ne monte pas.
#[test]
fn reconf_mode_ram_respecte_le_plafond() {
    let mut graphes = reseaux_8_a_10();
    graphes.push(chem_like(25, 4, 3, 3, CHEM_DIMS, 7003));
    graphes.push(qaoa(40, 2, 4001));
    for (i, g) in graphes.iter().enumerate() {
        let mut t = Tree::from_ssa(g, &greedy_ssa(g)).unwrap();
        let c0 = cost(g, &t);
        let cap = c0.log2_width.exp2() * (1.0 + 1e-9);
        reconfigure(g, &mut t, 6, cap, None, &mut SplitMix(2), 2);
        t.verify(g).unwrap();
        let c1 = cost(g, &t);
        assert!(c1.log2_width <= c0.log2_width + 1e-9, "réseau {i} : plafond RAM violé");
        assert!(c1.flops <= c0.flops * (1.0 + 1e-12), "réseau {i} : coût monté");
    }
}

// ---------- Cycle 3 : partitionnement (seuils fixés dans RESEARCH_LOG.md avant la première exécution) ----------
use crate::partition::{balance_bound, bisect, cut_cost, part_params, partition_path, subgraph, PartParams};

fn grille(r: usize, c: usize) -> Hypergraph {
    let mut inputs = vec![Vec::new(); r * c];
    let mut dims = Vec::new();
    for i in 0..r {
        for j in 0..c {
            if j + 1 < c {
                inputs[i * c + j].push(dims.len());
                inputs[i * c + j + 1].push(dims.len());
                dims.push(2);
            }
            if i + 1 < r {
                inputs[i * c + j].push(dims.len());
                inputs[(i + 1) * c + j].push(dims.len());
                dims.push(2);
            }
        }
    }
    let labels = (0..dims.len()).map(|i| format!("b{i}")).collect();
    Hypergraph::new(labels, dims, inputs, vec![]).unwrap()
}

fn reseaux_partition() -> Vec<Hypergraph> {
    vec![grille(8, 8), qaoa(40, 2, 1), sycamore(5, 5, 12), chem_like(25, 3, 2, 0, &[2, 2, 3], 7), small_graphs()[1].0.clone(), small_graphs()[3].0.clone()]
}

#[test]
fn partition_squelettes_valides_et_verite_numerique() {
    // (a) 5 petits réseaux, 3 graines : verify + contraction numérique à 1e-6, 15 sur 15
    let mut ok = 0;
    for (k, (g, _, _)) in small_graphs().into_iter().enumerate() {
        for s in 0..3u64 {
            let (mut pp, rng) = part_params(s, k as u64);
            pp.cutoff = 4; // force au moins une bisection sur les petits réseaux
            let path = partition_path(&g, pp, rng);
            let t = Tree::from_ssa(&g, &path).unwrap();
            t.verify(&g).unwrap();
            if g.n_tensors() <= 12 && k != 4 {
                let ts = random_tensors(&g, 300 + k as u64);
                let r = contract_tree(&g, &t, &ts, false);
                assert!(rel_diff(&g, &r, &einsum_naive(&g, &ts), &g.output) < 1e-6, "partition vs einsum, réseau {k}");
            }
            ok += 1;
        }
    }
    assert_eq!(ok, 15);
    // et sur les grands réseaux du banc de test : verify seulement
    for g in reseaux_partition() {
        let (pp, rng) = part_params(1, 2);
        let t = Tree::from_ssa(&g, &partition_path(&g, pp, rng)).unwrap();
        t.verify(&g).unwrap();
    }
}

#[test]
fn bisection_equilibre_et_coupe_fm_egale_coupe_recalculee() {
    // (b) et (c) : 6 réseaux x 3 epsilon x 3 graines = 54 bisections, 0 violation, 0 écart
    let mut n = 0;
    for g in reseaux_partition() {
        let hg = subgraph(&g, &(0..g.n_tensors()).collect::<Vec<_>>());
        for eps in [0.05, 0.10, 0.25] {
            for s in 0..3u64 {
                let mut rng = SplitMix(1000 + s);
                let b = bisect(&hg, eps, &mut rng);
                let w = hg.total();
                let bound = balance_bound(w, eps);
                let w0: i64 = (0..hg.nv()).filter(|&v| b.side[v] == 0).map(|v| hg.vw[v]).sum();
                assert!(w0 <= bound && w - w0 <= bound, "déséquilibre : {w0} / {} (borne {bound})", w - w0);
                assert!(w0 > 0 && w - w0 > 0);
                assert_eq!(b.cut_fm, cut_cost(&hg, &b.side), "coupe FM différente de la coupe recalculée");
                n += 1;
            }
        }
    }
    assert_eq!(n, 54);
}

#[test]
fn bisection_controle_positif_grille_8x8() {
    // (d) la coupe droite au milieu coûte 8 liaisons de poids 1000 ; au moins 4 graines sur 5 doivent faire <= 8000
    let g = grille(8, 8);
    let hg = subgraph(&g, &(0..64).collect::<Vec<_>>());
    assert_eq!(hg.pins.len(), 112);
    let mut bons = 0;
    let mut coupes = vec![];
    for s in 0..5u64 {
        let b = bisect(&hg, 0.10, &mut SplitMix(s));
        coupes.push(b.cut_fm);
        if b.cut_fm <= 8000 {
            bons += 1;
        }
    }
    eprintln!("coupes grille 8x8 (graines 0 à 4) : {coupes:?}");
    assert!(bons >= 4, "coupes {coupes:?}");
    // le détecteur n'est pas aveugle : une coupe aléatoire est bien pire
    let mut r = SplitMix(9);
    let side: Vec<u8> = (0..64).map(|_| (r.next_u64() & 1) as u8).collect();
    assert!(cut_cost(&hg, &side) > 8000);
}

#[test]
fn partition_params_dans_les_plages() {
    for i in 0..200 {
        let (p, _): (PartParams, _) = part_params(3, i);
        assert!((0.02..=0.25).contains(&p.eps) && (6..=30).contains(&p.cutoff));
    }
}

// ---------- Cycle 4 : recuit sur l'arbre et pipeline hybride ----------
// Seuils fixés AVANT la première exécution (RESEARCH_LOG.md, entrée Cycle 4), jamais modifiés.

use crate::anneal::{anneal, SaParams, Stop};
use crate::pipeline::{pipeline, Params, DEFAULT};

fn recuit_depuis_aleatoire(g: &Hypergraph, seed: u64, moves: u64, cap: f64) -> (f64, f64, Tree) {
    let mut t = Tree::from_ssa(g, &random_ssa(g.n_tensors(), seed)).unwrap();
    let avant = cost(g, &t).flops;
    anneal(g, &mut t, cap, &SaParams { t0: 0.5, t1: 0.01 }, Stop::Moves(moves), &mut SplitMix(seed ^ 77));
    t.verify(g).unwrap();
    (avant, cost(g, &t).flops, t)
}

// T1 : arbres du recuit et du pipeline : verify + contraction numérique à 1e-6, 100 %.
#[test]
fn recuit_et_pipeline_arbres_valides_et_verite_numerique() {
    let mut m = 0;
    for (i, (g, _, _)) in small_graphs().into_iter().enumerate() {
        if g.n_tensors() > 12 || i == 4 {
            continue;
        }
        m += 1;
        let (_, _, t) = recuit_depuis_aleatoire(&g, 900 + i as u64, 20_000, f64::INFINITY);
        let ts = random_tensors(&g, 600 + i as u64);
        let r = contract_tree(&g, &t, &ts, false);
        assert!(rel_diff(&g, &r, &einsum_naive(&g, &ts), &g.output) < 1e-6, "recuit vs einsum, réseau {i}");
    }
    assert_eq!(m, 4);
    let mut n = 0;
    for (k, (g, _, _)) in small_graphs().into_iter().enumerate() {
        if g.n_tensors() > 12 || k == 4 || n == 3 {
            continue;
        }
        n += 1;
        let p = Params { wave_len: 0.15, ..DEFAULT };
        let r = pipeline(&g, std::time::Duration::from_millis(300), 5, &p);
        let t = Tree::from_ssa(&g, &r.path).unwrap();
        t.verify(&g).unwrap();
        let ts = random_tensors(&g, 700 + k as u64);
        let res = contract_tree(&g, &t, &ts, false);
        assert!(rel_diff(&g, &res, &einsum_naive(&g, &ts), &g.output) < 1e-6, "pipeline vs einsum, réseau {k}");
    }
    assert_eq!(n, 3);
}

// T2 : le recuit ne dépasse jamais max_width ; le pipeline avec max_width = 19 sur qaoa40 non plus.
#[test]
fn recuit_et_pipeline_respectent_max_width() {
    let mut graphes = reseaux_8_a_10();
    graphes.push(chem_like(25, 4, 3, 3, CHEM_DIMS, 7003));
    graphes.push(qaoa(40, 2, 4001));
    let mut violations = 0;
    for (i, g) in graphes.iter().enumerate() {
        let mut t = Tree::from_ssa(g, &greedy_ssa(g)).unwrap();
        let cap = cost(g, &t).log2_width;
        anneal(g, &mut t, cap, &SaParams { t0: 1.0, t1: 0.02 }, Stop::Moves(60_000), &mut SplitMix(10 + i as u64));
        t.verify(g).unwrap();
        if cost(g, &t).log2_width > cap + 1e-9 {
            violations += 1;
        }
    }
    assert_eq!(violations, 0, "violations du plafond par le recuit");
    let g = qaoa(40, 2, 4001);
    let p = Params { max_width: Some(19.0), wave_len: 0.15, ..DEFAULT };
    let r = pipeline(&g, std::time::Duration::from_millis(300), 3, &p);
    let t = Tree::from_ssa(&g, &r.path).unwrap();
    t.verify(&g).unwrap();
    let w = cost(&g, &t).log2_width;
    assert!(w <= 19.0 + 1e-9, "pipeline : largeur {w} > 19");
}

// T3 et T4 : approche de l'optimum DP (rapport <= 1,10 sur 4 réseaux sur 5, jamais pire que le départ), et
// contrôle positif : le départ aléatoire est strictement plus cher que l'optimum sur au moins 4 réseaux sur 5.
#[test]
fn recuit_approche_l_optimum_dp_et_controle_positif() {
    let (mut proches, mut departs_mauvais) = (0, 0);
    for (i, g) in reseaux_8_a_10().iter().enumerate() {
        let (opt, _) = dp::optimal(g);
        let (avant, apres, _) = recuit_depuis_aleatoire(g, 1000 + i as u64, 200_000, f64::INFINITY);
        eprintln!("réseau {i} : départ/opt {:.3}, recuit/opt {:.3}", avant / opt, apres / opt);
        assert!(apres <= avant * (1.0 + 1e-12), "réseau {i} : pire que le départ");
        if apres <= 1.10 * opt {
            proches += 1;
        }
        if avant > opt * (1.0 + 1e-9) {
            departs_mauvais += 1;
        }
    }
    assert!(departs_mauvais >= 4, "contrôle positif : départs aléatoires trop bons ({departs_mauvais}/5)");
    assert!(proches >= 4, "recuit proche de l'optimum sur {proches}/5 réseaux seulement");
}

// T5 : le coût incrémental du recuit égale le coût recalculé par cost() (1e-9 relatif) après 2000 coups acceptés.
#[test]
fn recuit_cout_incremental_egal_cout_recalcule() {
    let g = chem_like(10, 4, 2, 1, &[2, 3, 8], 24);
    let mut t = Tree::from_ssa(&g, &random_ssa(10, 5)).unwrap();
    // T très haut : quasi tout est accepté ; on arrête après au moins 2000 coups acceptés
    let mut rng = SplitMix(9);
    let mut accepted = 0u64;
    let mut moves = 0u64;
    let mut last_best = 0.0;
    while accepted < 2000 {
        let st = anneal(&g, &mut t, f64::INFINITY, &SaParams { t0: 1e6, t1: 1e6 }, Stop::Moves(512), &mut rng);
        accepted += st.accepted;
        moves += st.moves;
        // l'arbre rendu est le meilleur vu : son coût recalculé égale best_flops
        last_best = st.best_flops;
        let c = cost(&g, &t).flops;
        assert!((c - st.best_flops).abs() <= 1e-9 * c, "incrémental {} contre recalculé {c}", st.best_flops);
        assert!(moves < 1_000_000);
    }
    assert!(last_best > 0.0);
}

// ---------- Cycle 5 : non-régression des optimisations bas niveau ----------
// Écrits AVANT les optimisations : les empreintes de `bench/golden_cycle4.txt` ont été produites par le code
// instrumenté mais non optimisé (commit d'instrumentation du cycle 5), sur nombres d'itérations FIXES.

#[test]
fn cycle5_empreintes_identiques_au_code_du_cycle_4() {
    let attendu = std::fs::read_to_string("bench/golden_cycle4.txt").expect("bench/golden_cycle4.txt");
    let mut lignes = Vec::new();
    for (name, g, _) in all_graphs() {
        for s in crate::profile::golden_run(&g, 1) {
            lignes.push(format!("{name} {} {:016x}", s.name, s.hash));
        }
    }
    let att: Vec<&str> = attendu.lines().collect();
    assert_eq!(att.len(), lignes.len(), "nombre de lignes d'empreintes");
    let diff: Vec<String> = att.iter().zip(&lignes).filter(|(a, b)| a != &&b.as_str()).map(|(a, b)| format!("attendu {a} obtenu {b}")).collect();
    assert!(diff.is_empty(), "empreintes différentes du cycle 4 : {diff:#?}");
}

/// Fenêtre de `k` feuilles autour de `v`, construite comme `try_node` en mode déterministe.
fn fenetre(t: &Tree, g: &Hypergraph, v: usize, k: usize) -> Vec<usize> {
    let ld: Vec<f64> = g.dims.iter().map(|&d| (d as f64).log2()).collect();
    let mut fr = vec![t.nodes[v].left.unwrap(), t.nodes[v].right.unwrap()];
    while fr.len() < k {
        let mut pick: Option<(f64, usize)> = None;
        for (p, &x) in fr.iter().enumerate() {
            if t.nodes[x].leaf.is_some() {
                continue;
            }
            let sc: f64 = t.nodes[x].inds.iter().map(|&i| ld[i]).sum();
            if pick.is_none_or(|(b, _)| sc > b) {
                pick = Some((sc, p));
            }
        }
        let Some((_, p)) = pick else { break };
        let x = fr[p];
        fr[p] = t.nodes[x].left.unwrap();
        fr.push(t.nodes[x].right.unwrap());
    }
    fr
}

#[test]
fn cycle5_dp_rapide_egale_la_reference_bit_a_bit() {
    let mut n_fenetres = 0;
    let mut graphes: Vec<Hypergraph> = reseaux_8_a_10();
    graphes.extend(all_graphs().into_iter().map(|(_, g, _)| g));
    for g in &graphes {
        let path = if g.n_tensors() <= 10 { random_ssa(g.n_tensors(), 3) } else { greedy_ssa(g) };
        let t = Tree::from_ssa(g, &path).unwrap();
        let cap = cost(g, &t).log2_width;
        for v in (0..t.nodes.len()).filter(|&v| t.nodes[v].leaf.is_none()).step_by(3) {
            for k in [3usize, 6, 8] {
                let fr = fenetre(&t, g, v, k);
                if fr.len() < 3 {
                    continue;
                }
                let leaves: Vec<Vec<usize>> = fr.iter().map(|&x| t.nodes[x].inds.clone()).collect();
                for max_size in [f64::INFINITY, (cap - 1.0).exp2(), cap.exp2()] {
                    let a = dp::optimal_sub_cap_ref(&g.dims, &leaves, &t.nodes[v].inds, max_size).expect("ref");
                    let b = dp::optimal_sub_cap(&g.dims, &leaves, &t.nodes[v].inds, max_size).expect("rapide");
                    assert_eq!(a.cost.to_bits(), b.cost.to_bits(), "coût différent (fenêtre {v}, k {k})");
                    assert_eq!(a.split, b.split, "découpes différentes (fenêtre {v}, k {k})");
                    if a.cost.is_finite() {
                        for s in 1..(1u32 << fr.len()) {
                            assert_eq!(a.inds_of(s), b.inds_of(s), "indices du sous-ensemble {s} différents");
                        }
                    }
                    n_fenetres += 1;
                }
            }
        }
    }
    eprintln!("DP rapide contre référence : {n_fenetres} fenêtres identiques");
    assert!(n_fenetres > 500);
}

#[test]
fn cycle5_dp_rapide_controle_positif_la_comparaison_voit_une_difference() {
    // contrôle positif : si l'on corrompt une dimension, la comparaison doit échouer
    let g = chem_like(9, 3, 2, 2, &[2, 3, 4, 8], 22);
    let t = Tree::from_ssa(&g, &random_ssa(9, 3)).unwrap();
    let v = t.root;
    let fr = fenetre(&t, &g, v, 8);
    let leaves: Vec<Vec<usize>> = fr.iter().map(|&x| t.nodes[x].inds.clone()).collect();
    let a = dp::optimal_sub_cap_ref(&g.dims, &leaves, &t.nodes[v].inds, f64::INFINITY).unwrap();
    let mut dims2 = g.dims.clone();
    dims2[leaves[0][0]] += 1;
    let b = dp::optimal_sub_cap(&dims2, &leaves, &t.nodes[v].inds, f64::INFINITY).unwrap();
    assert_ne!(a.cost.to_bits(), b.cost.to_bits());
}

#[test]
fn cycle5_memo_de_dp_ne_change_pas_les_arbres() {
    use crate::reconf::{try_node_w, Tabs, Work};
    for (name, g, _) in all_graphs().into_iter().filter(|(n, _, _)| n == "qaoa40_p2" || n == "chem1" || n == "syc5x5_d12") {
        let mut t1 = Tree::from_ssa(&g, &greedy_ssa(&g)).unwrap();
        let mut t2 = t1.clone();
        let tb = Tabs::new(&g);
        let (mut w1, mut w2) = (Work::default(), Work::default());
        w2.use_memo = true;
        let (mut r1, mut r2) = (SplitMix(11), SplitMix(11));
        let ints: Vec<usize> = (0..t1.nodes.len()).filter(|&v| t1.nodes[v].leaf.is_none()).collect();
        for _ in 0..6 {
            for &v in &ints {
                let a = try_node_w(&g, &tb, &mut w1, &mut t1, v, 8, f64::INFINITY, Some(&mut r1));
                let b = try_node_w(&g, &tb, &mut w2, &mut t2, v, 8, f64::INFINITY, Some(&mut r2));
                assert_eq!(a, b, "{name} : décision différente");
            }
        }
        assert_eq!(crate::profile::hash_tree(&t1), crate::profile::hash_tree(&t2), "{name} : arbres différents avec et sans mémo");
    }
}

/// Indices pendants (un seul tenseur, fermés) : convention de cotengra, sommés dans la feuille sans coût.
/// Valeurs de `cotengra.ContractionTree.contraction_cost()` (0.8.4) sur le même réseau.
#[test]
fn indices_pendants_convention_cotengra() {
    let j = r#"{"inputs": [["x","a"],["a","b"],["b","y"]], "output": [], "size_dict": {"x":5,"a":3,"b":4,"y":7}}"#;
    let g = Hypergraph::from_json_str(j).unwrap();
    for (ssa, attendu) in [(vec![(0, 1), (3, 2)], 16.0), (vec![(1, 2), (0, 3)], 15.0), (vec![(0, 2), (3, 1)], 24.0)] {
        let t = Tree::from_ssa(&g, &ssa).unwrap();
        t.verify(&g).unwrap();
        assert_eq!(cost(&g, &t).flops, attendu);
        assert_eq!(crate::path_cost(&g, &ssa).unwrap().flops, attendu);
    }
    let s = crate::optimize(&g, std::time::Duration::from_millis(50), 0, None).unwrap();
    assert_eq!(s.flops, 15.0);
}
