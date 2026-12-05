//! Cycle 2 : reconfiguration locale de sous-arbres.
//!
//! Pour un nœud interne `v`, on étend la frontière de son sous-arbre jusqu'à `k` « feuilles » (nœuds
//! quelconques de l'arbre : tenseurs d'entrée ou intermédiaires), en développant à chaque fois le
//! nœud interne de la frontière de plus grande taille (mode déterministe) ou tiré avec un bruit de
//! Gumbel sur log2(taille) (mode aléatoire, utilisé une fois que le mode déterministe a convergé).
//! La DP exacte `dp::optimal_sub` recontracte ces feuilles, indices de sortie = ceux de `v`. Le
//! sous-arbre est remplacé si le coût local baisse strictement (marge relative 1e-12) ; les ids des
//! nœuds internes sont réutilisés, `v` garde son id, donc le reste de l'arbre n'est pas touché.
//! Visite des nœuds par coût décroissant (coût = produit des dimensions de l'union des enfants).
//! L'objectif est le coût en flops ; la largeur (RAM) n'est contrôlée que par le plafond optionnel
//! `max_size` (taille maximale d'un intermédiaire, INFINITY = aucun) : mode RAM du pipeline.

use crate::dp::SubPlan;
use crate::graph::Hypergraph;
use crate::randgreedy::SplitMix;
use crate::tree::Tree;
use std::time::Instant;

#[derive(Debug, Default, Clone)]
pub struct ReconfStats {
    pub passes: usize,
    pub tried: usize,
    pub improved: usize,
    pub converged_det: bool,
}

fn node_cost(g: &Hypergraph, t: &Tree, v: usize) -> f64 {
    t.child_union(v).iter().map(|&i| g.dims[i] as f64).product()
}

/// Tables précalculées pour une série d'essais : dimensions en flottants et log2 des dimensions (mêmes valeurs
/// que `(g.dims[i] as f64).log2()` recalculées à chaque appel, donc mêmes sommes).
pub struct Tabs {
    pub dimf: Vec<f64>,
    pub ld: Vec<f64>,
}

impl Tabs {
    pub fn new(g: &Hypergraph) -> Tabs {
        let dimf: Vec<f64> = g.dims.iter().map(|&d| d as f64).collect();
        let ld = dimf.iter().map(|d| d.log2()).collect();
        Tabs { dimf, ld }
    }
}

fn node_cost_t(tb: &Tabs, t: &Tree, v: usize) -> f64 {
    let nd = &t.nodes[v];
    crate::tree::union_prod(&tb.dimf, &t.nodes[nd.left.unwrap()].inds, &t.nodes[nd.right.unwrap()].inds)
}

fn log2_size_t(tb: &Tabs, t: &Tree, v: usize) -> f64 {
    t.nodes[v].inds.iter().map(|&i| tb.ld[i]).sum()
}

fn build(plan: &SubPlan, s: u32, id: usize, frontier: &[usize], nodes: &mut [crate::tree::Node], pool: &mut Vec<usize>) {
    let a = plan.split[s as usize];
    let mut kids = [0usize; 2];
    for (n, part) in [a, s ^ a].into_iter().enumerate() {
        kids[n] = if part.count_ones() == 1 {
            frontier[part.trailing_zeros() as usize]
        } else {
            let nid = pool.pop().expect("pool d'ids internes épuisé");
            build(plan, part, nid, frontier, nodes, pool);
            nid
        };
    }
    nodes[id].left = Some(kids[0]);
    nodes[id].right = Some(kids[1]);
    nodes[id].leaf = None;
    nodes[id].inds = plan.inds_of(s);
}

/// Interrupteur du mémo de DP pour `reconfigure` (vrai par défaut ; le banc de débit l'éteint pour séparer les effets).
pub static MEMO_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Tampons réutilisés par fil pour `try_node`.
#[derive(Default)]
pub struct Work {
    pub dp: crate::dp::DpWork,
    frontier: Vec<usize>,
    internal: Vec<usize>,
    pool: Vec<usize>,
    /// mémo des coûts de DP : clé 128 bits de la fenêtre (indices des feuilles, sortie, plafond) -> coût optimal
    memo: std::collections::HashMap<(u64, u64), f64>,
    pub use_memo: bool,
}

/// Tente la reconfiguration du sous-arbre de `v` avec `k` feuilles. Vrai si le sous-arbre a été remplacé.
pub fn try_node(g: &Hypergraph, t: &mut Tree, v: usize, k: usize, max_size: f64, rng: Option<&mut SplitMix>) -> bool {
    let tb = Tabs::new(g);
    let mut w = Work::default();
    try_node_w(g, &tb, &mut w, t, v, k, max_size, rng)
}

pub fn try_node_w(g: &Hypergraph, tb: &Tabs, w: &mut Work, t: &mut Tree, v: usize, k: usize, max_size: f64, rng: Option<&mut SplitMix>) -> bool {
    crate::prof::add(&crate::prof::TRIED, 1);
    w.frontier.clear();
    w.internal.clear();
    w.frontier.push(t.nodes[v].left.unwrap());
    w.frontier.push(t.nodes[v].right.unwrap());
    w.internal.push(v);
    let mut rng = rng;
    while w.frontier.len() < k {
        let mut pick: Option<(f64, usize)> = None;
        for (p, &x) in w.frontier.iter().enumerate() {
            if t.nodes[x].leaf.is_some() {
                continue;
            }
            let mut sc = log2_size_t(tb, t, x);
            if let Some(r) = rng.as_deref_mut() {
                sc += -(-r.unif().ln()).ln();
            }
            if pick.is_none_or(|(b, _)| sc > b) {
                pick = Some((sc, p));
            }
        }
        let Some((_, p)) = pick else { break };
        let x = w.frontier[p];
        w.frontier[p] = t.nodes[x].left.unwrap();
        w.frontier.push(t.nodes[x].right.unwrap());
        w.internal.push(x);
    }
    if w.frontier.len() < 3 {
        return false;
    }
    let old: f64 = w.internal.iter().map(|&x| node_cost_t(tb, t, x)).sum();
    let tdp = std::time::Instant::now();
    let mut key = (0u64, 0u64);
    if w.use_memo {
        let (mut h1, mut h2) = (0xcbf29ce484222325u64, 0x9E3779B97F4A7C15u64);
        let mut feed = |x: u64| {
            h1 = (h1 ^ x).wrapping_mul(0x100000001b3);
            h2 = (h2.rotate_left(23) ^ x).wrapping_mul(0xC2B2AE3D27D4EB4F);
        };
        for &x in &w.frontier {
            feed(t.nodes[x].inds.len() as u64 | 1 << 40);
            for &i in &t.nodes[x].inds {
                feed(i as u64);
            }
        }
        feed(2 << 40);
        for &i in &t.nodes[v].inds {
            feed(i as u64);
        }
        feed(max_size.to_bits());
        key = (h1, h2);
        if let Some(&c) = w.memo.get(&key) {
            // un coût en cache fini et non meilleur que l'ancien, hors réparation : l'essai échouerait pareil
            let violated = max_size.is_finite() && w.internal.iter().any(|&x| 2f64.powf(log2_size_t(tb, t, x)) > max_size * (1.0 + 1e-9));
            if !c.is_finite() || !(violated || c < old * (1.0 - 1e-12)) {
                crate::prof::add(&crate::prof::MEMO_HIT, 1);
                return false;
            }
        }
    }
    let ok = {
        let mut refs: [&[usize]; 16] = [&[]; 16];
        let nf = w.frontier.len();
        for (r, &x) in refs.iter_mut().zip(&w.frontier) {
            *r = &t.nodes[x].inds;
        }
        if nf > 16 {
            false
        } else {
            crate::dp::optimal_sub_cap_work(&mut w.dp, &g.dims, &refs[..nf], &t.nodes[v].inds, max_size)
        }
    };
    crate::prof::add(&crate::prof::DP_NS, crate::prof::since_ns(tdp));
    crate::prof::add(&crate::prof::DP_N, 1);
    if !ok {
        return false;
    }
    let plan = &w.dp.plan;
    if w.use_memo {
        if w.memo.len() > 1 << 17 {
            w.memo.clear();
        }
        w.memo.insert(key, plan.cost);
    }
    // Cycle 4 : si la fenêtre contient un intermédiaire au-dessus du plafond, tout plan qui le respecte est
    // accepté même plus cher (réparation de largeur) ; sinon, remplacement seulement si le coût baisse.
    let violated = max_size.is_finite() && w.internal.iter().any(|&x| 2f64.powf(log2_size_t(tb, t, x)) > max_size * (1.0 + 1e-9));
    if !plan.cost.is_finite() || !(violated || plan.cost < old * (1.0 - 1e-12)) {
        return false;
    }
    w.pool.clear();
    w.pool.extend(w.internal.iter().cloned().filter(|&x| x != v));
    let full = ((1u64 << w.frontier.len()) - 1) as u32;
    build(plan, full, v, &w.frontier, &mut t.nodes, &mut w.pool);
    debug_assert!(w.pool.is_empty());
    crate::prof::add(&crate::prof::IMPROVED, 1);
    true
}

/// Reconfigure l'arbre jusqu'à convergence du mode déterministe, puis `extra_random_passes` passes
/// aléatoires (exactement `extra_random_passes`), ou jusqu'à `deadline`. Le coût ne peut que baisser.
pub fn reconfigure(
    g: &Hypergraph, t: &mut Tree, k: usize, max_size: f64, deadline: Option<Instant>, rng: &mut SplitMix, extra_random_passes: usize,
) -> ReconfStats {
    let t_in = Instant::now();
    let st = reconfigure_inner(g, t, k, max_size, deadline, rng, extra_random_passes);
    crate::prof::add(&crate::prof::RECONF_NS, crate::prof::since_ns(t_in));
    st
}

fn reconfigure_inner(
    g: &Hypergraph, t: &mut Tree, k: usize, max_size: f64, deadline: Option<Instant>, rng: &mut SplitMix, extra_random_passes: usize,
) -> ReconfStats {
    let mut st = ReconfStats::default();
    let tb = Tabs::new(g);
    let mut work = Work { use_memo: MEMO_ON.load(std::sync::atomic::Ordering::Relaxed), ..Work::default() };
    let mut random_left = extra_random_passes.saturating_sub(1);
    let late = |d: &Option<Instant>| d.is_some_and(|d| Instant::now() >= d);
    loop {
        let mut order: Vec<(f64, usize)> =
            (0..t.nodes.len()).filter(|&v| t.nodes[v].leaf.is_none()).map(|v| (node_cost_t(&tb, t, v), v)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let randomized = st.converged_det;
        let mut gain = 0usize;
        for &(_, v) in &order {
            if late(&deadline) {
                return st;
            }
            st.tried += 1;
            let ok = if randomized { try_node_w(g, &tb, &mut work, t, v, k, max_size, Some(rng)) } else { try_node_w(g, &tb, &mut work, t, v, k, max_size, None) };
            if ok {
                gain += 1;
                st.improved += 1;
            }
        }
        st.passes += 1;
        if randomized {
            if random_left == 0 {
                return st;
            }
            random_left -= 1;
        } else if gain == 0 {
            st.converged_det = true;
            if extra_random_passes == 0 {
                return st;
            }
        }
    }
}
