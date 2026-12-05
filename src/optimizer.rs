//! Baseline greedy min-flops avec index des voisins par indice et tas paresseux.

use crate::graph::Hypergraph;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(PartialEq)]
struct Key(f64, usize, usize);
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1)).then(self.2.cmp(&o.2))
    }
}

fn merge(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut v: Vec<usize> = a.iter().chain(b.iter()).cloned().collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn size(g: &Hypergraph, v: &[usize]) -> f64 {
    v.iter().map(|&i| g.dims[i] as f64).product()
}

/// Chemin SSA greedy : à chaque étape, la paire partageant un indice dont l'union
/// des indices est de plus petit produit de dimensions ; départage par ids croissants.
/// S'il reste des composantes disjointes : produits extérieurs, plus petits d'abord.
pub fn greedy_ssa(g: &Hypergraph) -> Vec<(usize, usize)> {
    let n = g.n_tensors();
    let mut inds: Vec<Vec<usize>> = Vec::with_capacity(2 * n);
    for t in &g.inputs {
        let mut s = t.clone();
        s.sort_unstable();
        inds.push(s);
    }
    let mut alive = vec![true; n];
    // indice -> tenseurs actifs le portant
    let mut owners: Vec<Vec<usize>> = vec![Vec::new(); g.n_indices()];
    for (k, t) in inds.iter().enumerate() {
        for &i in t {
            owners[i].push(k);
        }
    }
    let mut is_open = vec![false; g.n_indices()];
    for &o in &g.output {
        is_open[o] = true;
    }
    let mut heap: BinaryHeap<Reverse<Key>> = BinaryHeap::new();
    let push_pairs = |c: usize, inds: &Vec<Vec<usize>>, owners: &Vec<Vec<usize>>, alive: &Vec<bool>,
                      heap: &mut BinaryHeap<Reverse<Key>>| {
        let mut nb: Vec<usize> = Vec::new();
        for &i in &inds[c] {
            for &d in &owners[i] {
                if d != c && alive[d] {
                    nb.push(d);
                }
            }
        }
        nb.sort_unstable();
        nb.dedup();
        for d in nb {
            let u = merge(&inds[c], &inds[d]);
            let (a, b) = if c < d { (c, d) } else { (d, c) };
            heap.push(Reverse(Key(size(g, &u), a, b)));
        }
    };
    for k in 0..n {
        // paires (k,d) avec d>k seulement, pour éviter les doublons
        let mut nb: Vec<usize> = Vec::new();
        for &i in &inds[k] {
            for &d in &owners[i] {
                if d > k {
                    nb.push(d);
                }
            }
        }
        nb.sort_unstable();
        nb.dedup();
        for d in nb {
            let u = merge(&inds[k], &inds[d]);
            heap.push(Reverse(Key(size(g, &u), k, d)));
        }
    }
    let mut path = Vec::with_capacity(n.saturating_sub(1));
    let mut n_alive = n;
    while let Some(Reverse(Key(_, a, b))) = heap.pop() {
        if !alive[a] || !alive[b] {
            continue;
        }
        let c = inds.len();
        // indices du résultat : union, moins ceux qui n'ont plus d'autre propriétaire et non ouverts
        let u = merge(&inds[a], &inds[b]);
        alive[a] = false;
        alive[b] = false;
        for &i in &inds[a].clone() {
            owners[i].retain(|&x| x != a);
        }
        for &i in &inds[b].clone() {
            owners[i].retain(|&x| x != b);
        }
        let r: Vec<usize> = u.into_iter().filter(|&i| is_open[i] || !owners[i].is_empty()).collect();
        for &i in &r {
            owners[i].push(c);
        }
        inds.push(r);
        alive.push(true);
        path.push((a, b));
        n_alive -= 1;
        push_pairs(c, &inds, &owners, &alive, &mut heap);
    }
    // produits extérieurs
    while n_alive > 1 {
        let mut act: Vec<usize> = (0..inds.len()).filter(|&k| alive[k]).collect();
        act.sort_by(|&x, &y| size(g, &inds[x]).total_cmp(&size(g, &inds[y])).then(x.cmp(&y)));
        let (a, b) = (act[0], act[1]);
        let r = merge(&inds[a], &inds[b]);
        alive[a] = false;
        alive[b] = false;
        inds.push(r);
        alive.push(true);
        path.push((a.min(b), a.max(b)));
        n_alive -= 1;
    }
    path
}
