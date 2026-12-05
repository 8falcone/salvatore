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

