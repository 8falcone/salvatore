//! Cycle 4 : recuit simulé sur l'arbre de contraction, mouvements de rotation de nœud.
//!
//! Mouvement : on tire un nœud interne p d'enfants (a, b) avec b interne d'enfants (c, d). On échange
//! a avec c (ou avec d) : p devient (c, b') et b' (qui garde l'id de b) devient (a, d). Seuls les coûts
//! de p et de b changent ; les indices de p sont inchangés (mêmes feuilles), ceux de b' valent
//! (ind(a) U ind(d)) INTER (ind(c) U ind(p)) : un indice de a ou d doit survivre dans b' s'il est
//! porté par c ou par l'extérieur de p (ouvert compris, déjà dans ind(p)).
//! Objectif : ln(flops totaux). Rejet dur de tout mouvement qui crée un intermédiaire de log2(taille)
//! supérieure à `max_width`. Acceptation de Metropolis exp(-delta_ln / T), température géométrique
//! T(s) = t0 * (t1 / t0)^s, s = avancement dans [0, 1] (nombre de coups ou temps réel). On rend le
//! meilleur arbre vu, donc jamais pire que le départ.

use crate::graph::Hypergraph;
use crate::randgreedy::SplitMix;
use crate::tree::{Node, Tree};
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct SaParams {
    /// température de départ, en unités de ln(flops)
    pub t0: f64,
    /// température d'arrivée
    pub t1: f64,
}

#[derive(Clone, Copy, Debug)]
pub enum Stop {
    /// nombre de coups exact (reproductible)
    Moves(u64),
    /// échéance en temps réel (le schéma de température suit le temps écoulé)
    Until(Instant, Instant),
}

#[derive(Debug, Default, Clone)]
pub struct SaStats {
    pub moves: u64,
    pub accepted: u64,
    pub rejected_width: u64,
    pub start_flops: f64,
    pub best_flops: f64,
}

fn union_prod(dimf: &[f64], a: &[usize], b: &[usize]) -> f64 {
    let (mut i, mut j) = (0, 0);
    let mut p = 1.0f64;
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && a[i] < b[j]) {
            p *= dimf[a[i]];
            i += 1;
        } else if i == a.len() || b[j] < a[i] {
            p *= dimf[b[j]];
            j += 1;
        } else {
            p *= dimf[a[i]];
            i += 1;
            j += 1;
        }
    }
    p
}

/// (ind(a) U ind(y)) INTER (ind(x) U ind(p)), trié.
fn new_inds(a: &[usize], y: &[usize], x: &[usize], p: &[usize]) -> Vec<usize> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::with_capacity(a.len() + y.len());
    let keep = |e: usize| x.binary_search(&e).is_ok() || p.binary_search(&e).is_ok();
    while i < a.len() || j < y.len() {
        let e;
        if j == y.len() || (i < a.len() && a[i] < y[j]) {
            e = a[i];
            i += 1;
        } else if i == a.len() || y[j] < a[i] {
            e = y[j];
            j += 1;
        } else {
            e = a[i];
            i += 1;
            j += 1;
        }
        if keep(e) {
            out.push(e);
        }
    }
    out
}

/// Recuit l'arbre sur place. `max_width` : log2 de la taille maximale d'un intermédiaire (INFINITY =
/// aucune contrainte). Le départ doit déjà respecter `max_width` pour que l'arrivée le respecte
/// (un départ plus large est toléré, on ne crée seulement jamais d'intermédiaire plus large).
pub fn anneal(g: &Hypergraph, t: &mut Tree, max_width: f64, p: &SaParams, stop: Stop, rng: &mut SplitMix) -> SaStats {
    let dimf: Vec<f64> = g.dims.iter().map(|&d| d as f64).collect();
    let ld: Vec<f64> = dimf.iter().map(|d| d.log2()).collect();
    let ints: Vec<usize> = (0..t.nodes.len()).filter(|&v| t.nodes[v].leaf.is_none()).collect();
    let mut st = SaStats::default();
    let mut total: f64 = ints.iter().map(|&v| union_prod(&dimf, &t.nodes[t.nodes[v].left.unwrap()].inds, &t.nodes[t.nodes[v].right.unwrap()].inds)).sum();
    st.start_flops = total;
    let mut best_total = total;
    let mut best_nodes: Option<Vec<Node>> = None;
    let mut cur_is_best_unsaved = true;
    let mut s = 0.0f64;
    let mut temp = p.t0;
    let tmax_bits = max_width + 1e-9;
    if ints.len() < 2 {
        st.best_flops = total;
        return st;
    }
    loop {
        if st.moves & 255 == 0 {
            match stop {
                Stop::Moves(n) => {
                    if st.moves >= n {
                        break;
                    }
                    s = st.moves as f64 / n as f64;
                }
                Stop::Until(t_start, t_end) => {
                    let now = Instant::now();
                    if now >= t_end {
                        break;
                    }
                    s = (now - t_start).as_secs_f64() / (t_end - t_start).as_secs_f64().max(1e-9);
                }
            }
            temp = p.t0 * (p.t1 / p.t0).powf(s.clamp(0.0, 1.0));
        }
        st.moves += 1;
        let pv = ints[(rng.next_u64() % ints.len() as u64) as usize];
        let (l, r) = (t.nodes[pv].left.unwrap(), t.nodes[pv].right.unwrap());
        let (li, ri) = (t.nodes[l].leaf.is_none(), t.nodes[r].leaf.is_none());
        let (a, b) = match (li, ri) {
            (false, false) => continue,
            (true, false) => (r, l),
            (false, true) => (l, r),
            (true, true) => {
                if rng.next_u64() & 1 == 0 { (l, r) } else { (r, l) }
            }
        };
        // a = enfant échangé, b = enfant interne ; (c, d) enfants de b
        let (c, d) = (t.nodes[b].left.unwrap(), t.nodes[b].right.unwrap());
        let (x, y) = if rng.next_u64() & 1 == 0 { (c, d) } else { (d, c) };
        // x remonte en enfant de p, nouveau b = (a, y)
        let ni = new_inds(&t.nodes[a].inds, &t.nodes[y].inds, &t.nodes[x].inds, &t.nodes[pv].inds);
        let w: f64 = ni.iter().map(|&i| ld[i]).sum();
        if w > tmax_bits {
            st.rejected_width += 1;
            continue;
        }
        let old = union_prod(&dimf, &t.nodes[a].inds, &t.nodes[b].inds) + union_prod(&dimf, &t.nodes[c].inds, &t.nodes[d].inds);
        let new = union_prod(&dimf, &t.nodes[a].inds, &t.nodes[y].inds) + union_prod(&dimf, &t.nodes[x].inds, &ni);
        let delta = new - old;
        let accept = if delta <= 0.0 {
            true
        } else {
            let dl = ((total + delta) / total).ln();
            rng.unif() < (-dl / temp).exp()
        };
        if !accept {
            continue;
        }
        if delta > 0.0 && cur_is_best_unsaved {
            best_nodes = Some(t.nodes.clone());
            cur_is_best_unsaved = false;
        }
        t.nodes[pv].left = Some(x);
        t.nodes[pv].right = Some(b);
        t.nodes[b].left = Some(a);
        t.nodes[b].right = Some(y);
        t.nodes[b].inds = ni;
        total += delta;
        st.accepted += 1;
        if total < best_total * (1.0 - 1e-12) {
            best_total = total;
            cur_is_best_unsaved = true;
            best_nodes = None;
        }
    }
    if !cur_is_best_unsaved {
        if let Some(bn) = best_nodes {
            t.nodes = bn;
        }
    }
    st.best_flops = best_total;
    st
}
