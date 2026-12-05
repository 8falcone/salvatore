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

use crate::dp::{optimal_sub_cap, SubPlan};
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

fn log2_size(g: &Hypergraph, t: &Tree, v: usize) -> f64 {
    t.nodes[v].inds.iter().map(|&i| (g.dims[i] as f64).log2()).sum()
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

/// Tente la reconfiguration du sous-arbre de `v` avec `k` feuilles. Vrai si le sous-arbre a été remplacé.
pub fn try_node(g: &Hypergraph, t: &mut Tree, v: usize, k: usize, max_size: f64, rng: Option<&mut SplitMix>) -> bool {
    crate::dp::TRIED_NODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut frontier = vec![t.nodes[v].left.unwrap(), t.nodes[v].right.unwrap()];
    let mut internal = vec![v];
    let mut rng = rng;
    while frontier.len() < k {
        let mut pick: Option<(f64, usize)> = None;
        for (p, &x) in frontier.iter().enumerate() {
            if t.nodes[x].leaf.is_some() {
                continue;
            }
            let mut sc = log2_size(g, t, x);
            if let Some(r) = rng.as_deref_mut() {
                sc += -(-r.unif().ln()).ln();
            }
            if pick.is_none_or(|(b, _)| sc > b) {
                pick = Some((sc, p));
            }
        }
        let Some((_, p)) = pick else { break };
        let x = frontier[p];
        frontier[p] = t.nodes[x].left.unwrap();
        frontier.push(t.nodes[x].right.unwrap());
        internal.push(x);
    }
    if frontier.len() < 3 {
        return false;
    }
    let old: f64 = internal.iter().map(|&x| node_cost(g, t, x)).sum();
    let leaves: Vec<Vec<usize>> = frontier.iter().map(|&x| t.nodes[x].inds.clone()).collect();
    let Some(plan) = optimal_sub_cap(&g.dims, &leaves, &t.nodes[v].inds, max_size) else { return false };
    // Cycle 4 : si la fenêtre contient un intermédiaire au-dessus du plafond, tout plan qui le respecte est
    // accepté même plus cher (réparation de largeur) ; sinon, remplacement seulement si le coût baisse.
    let violated = max_size.is_finite() && internal.iter().any(|&x| 2f64.powf(log2_size(g, t, x)) > max_size * (1.0 + 1e-9));
    if !plan.cost.is_finite() || !(violated || plan.cost < old * (1.0 - 1e-12)) {
        return false;
    }
    let mut pool: Vec<usize> = internal.into_iter().filter(|&x| x != v).collect();
    let full = ((1u64 << frontier.len()) - 1) as u32;
    build(&plan, full, v, &frontier, &mut t.nodes, &mut pool);
    debug_assert!(pool.is_empty());
    true
}

/// Reconfigure l'arbre jusqu'à convergence du mode déterministe, puis `extra_random_passes` passes
/// aléatoires (exactement `extra_random_passes`), ou jusqu'à `deadline`. Le coût ne peut que baisser.
pub fn reconfigure(
    g: &Hypergraph, t: &mut Tree, k: usize, max_size: f64, deadline: Option<Instant>, rng: &mut SplitMix, extra_random_passes: usize,
) -> ReconfStats {
    let mut st = ReconfStats::default();
    let mut random_left = extra_random_passes.saturating_sub(1);
    let late = |d: &Option<Instant>| d.is_some_and(|d| Instant::now() >= d);
    loop {
        let mut order: Vec<(f64, usize)> =
            (0..t.nodes.len()).filter(|&v| t.nodes[v].leaf.is_none()).map(|v| (node_cost(g, t, v), v)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let randomized = st.converged_det;
        let mut gain = 0usize;
        for &(_, v) in &order {
            if late(&deadline) {
                return st;
            }
            st.tried += 1;
            let ok = if randomized { try_node(g, t, v, k, max_size, Some(rng)) } else { try_node(g, t, v, k, max_size, None) };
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
