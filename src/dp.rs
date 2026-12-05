//! Optimum exhaustif par programmation dynamique sur les sous-ensembles (petits réseaux, n <= 16).
//! Même convention de coût que `cost.rs` : somme, sur chaque contraction, du produit des
//! dimensions de l'union des indices des deux enfants. Les produits extérieurs sont permis.

use crate::graph::Hypergraph;

/// Indices du sous-ensemble `s` de tenseurs : ouverts ou présents hors de `s`.
fn subset_inds(g: &Hypergraph, s: u32, total: &[usize], in_s_count: &mut [usize]) -> Vec<usize> {
    in_s_count.iter_mut().for_each(|c| *c = 0);
    for (k, t) in g.inputs.iter().enumerate() {
        if s >> k & 1 == 1 {
            for &i in t {
                in_s_count[i] += 1;
            }
        }
    }
    let mut open = vec![false; g.n_indices()];
    for &o in &g.output {
        open[o] = true;
    }
    (0..g.n_indices()).filter(|&i| in_s_count[i] > 0 && (open[i] || total[i] > in_s_count[i])).collect()
}

/// (coût optimal en flops, chemin SSA correspondant).
pub fn optimal(g: &Hypergraph) -> (f64, Vec<(usize, usize)>) {
    let n = g.n_tensors();
    assert!((2..=16).contains(&n));
    let total = g.counts();
    let full: u32 = ((1u64 << n) - 1) as u32;
    let mut inds: Vec<Vec<usize>> = vec![Vec::new(); full as usize + 1];
    let mut buf = vec![0usize; g.n_indices()];
    for s in 1..=full {
        inds[s as usize] = subset_inds(g, s, &total, &mut buf);
    }
    let dsz = |v: &[usize]| -> f64 { v.iter().map(|&i| g.dims[i] as f64).product() };
    let mut best = vec![f64::INFINITY; full as usize + 1];
    let mut split = vec![0u32; full as usize + 1];
    for k in 0..n {
        best[1 << k] = 0.0;
    }
    for s in 1..=full {
        if s.count_ones() < 2 {
            continue;
        }
        let low = s & s.wrapping_neg();
        // sous-ensembles a contenant le bit le plus bas, b = reste non vide
        let mut a = (s - 1) & s;
        while a > 0 {
            if a & low != 0 {
                let b = s ^ a;
                if b != 0 {
                    let mut u: Vec<usize> = inds[a as usize].iter().chain(inds[b as usize].iter()).cloned().collect();
                    u.sort_unstable();
                    u.dedup();
                    let c = best[a as usize] + best[b as usize] + dsz(&u);
                    if c < best[s as usize] {
                        best[s as usize] = c;
                        split[s as usize] = a;
                    }
                }
            }
            a = (a - 1) & s;
        }
    }
    // reconstruction SSA
    let mut path = Vec::new();
    let mut next = n;
    fn rec(s: u32, split: &[u32], path: &mut Vec<(usize, usize)>, next: &mut usize) -> usize {
        if s.count_ones() == 1 {
            return s.trailing_zeros() as usize;
        }
        let a = split[s as usize];
        let x = rec(a, split, path, next);
        let y = rec(s ^ a, split, path, next);
        path.push((x, y));
        *next += 1;
        *next - 1
    }
    rec(full, &split, &mut path, &mut next);
    (best[full as usize], path)
}

/// Plan de la DP généralisée (cycle 2) : coût optimal, découpe par sous-ensemble, indices conservés.
pub struct SubPlan {
    pub cost: f64,
    /// `split[s]` = sous-ensemble `a` (contenant le bit le plus bas de `s`) du dernier produit de `s`.
    pub split: Vec<u32>,
    masks: Vec<u128>,
    loc: Vec<usize>,
}

impl SubPlan {
    /// Indices (ids globaux, triés) du résultat de la contraction des feuilles du sous-ensemble `s`.
    pub fn inds_of(&self, s: u32) -> Vec<usize> {
        let mut m = self.masks[s as usize];
        let mut v = Vec::new();
        while m != 0 {
            v.push(self.loc[m.trailing_zeros() as usize]);
            m &= m - 1;
        }
        v
    }
}

/// DP exacte sur les sous-ensembles de `leaves.len()` tenseurs quelconques (tenseurs d'entrée ou
/// intermédiaires). `leaves[i]` = indices portés par la feuille i ; `out` = indices que le résultat
/// complet doit conserver (imposés par le reste de l'arbre). Un indice est conservé pour un
/// sous-ensemble s s'il est dans `out` ou porté par une feuille hors de s. Coût = somme, sur
/// chaque produit, du produit des dimensions de l'union des indices des deux opérandes (convention
/// de `cost.rs`). Renvoie None si plus de 128 indices distincts ou plus de 16 feuilles.
pub fn optimal_sub(dims: &[usize], leaves: &[Vec<usize>], out: &[usize]) -> Option<SubPlan> {
    optimal_sub_cap(dims, leaves, out, f64::INFINITY)
}

/// Comme `optimal_sub`, avec un plafond de RAM : tout intermédiaire (sous-ensemble de 2 feuilles ou
/// plus) dont la taille (produit des dimensions de ses indices conservés) dépasse `max_size` est
/// interdit. Renvoie un coût infini si aucun plan ne respecte le plafond.
/// Cycle 3 : nombre de sous-arbres ignorés parce qu'ils dépassent 128 indices distincts (compteur global).
pub static SKIPPED_128: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Cycle 3 : nombre d'appels de `try_node` (essais de nœud), pour le rapport avec `SKIPPED_128`.
pub static TRIED_NODES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn optimal_sub_cap(dims: &[usize], leaves: &[Vec<usize>], out: &[usize], max_size: f64) -> Option<SubPlan> {
    let k = leaves.len();
    if !(2..=16).contains(&k) {
        return None;
    }
    let mut loc: Vec<usize> = leaves.iter().flatten().cloned().collect();
    loc.sort_unstable();
    loc.dedup();
    if loc.len() > 128 {
        SKIPPED_128.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    let pos = |i: usize| loc.binary_search(&i).unwrap();
    let mut leaf_mask = vec![0u128; k]; // bits locaux portés par la feuille
    let mut holders = vec![0u32; loc.len()]; // feuilles portant l'indice local
    for (f, t) in leaves.iter().enumerate() {
        for &i in t {
            leaf_mask[f] |= 1u128 << pos(i);
            holders[pos(i)] |= 1 << f;
        }
    }
    let mut out_mask = 0u128;
    for &o in out {
        if let Ok(p) = loc.binary_search(&o) {
            out_mask |= 1u128 << p;
        }
    }
    let full: u32 = ((1u64 << k) - 1) as u32;
    let mut masks = vec![0u128; full as usize + 1];
    for s in 1..=full {
        if s.count_ones() == 1 {
            masks[s as usize] = leaf_mask[s.trailing_zeros() as usize];
            continue;
        }
        let mut m = 0u128;
        for (p, &h) in holders.iter().enumerate() {
            if h & s != 0 && (out_mask >> p & 1 == 1 || h & !s != 0) {
                m |= 1u128 << p;
            }
        }
        masks[s as usize] = m;
    }
    let d: Vec<f64> = loc.iter().map(|&i| dims[i] as f64).collect();
    let prod = |mut m: u128| -> f64 {
        let mut p = 1.0;
        while m != 0 {
            p *= d[m.trailing_zeros() as usize];
            m &= m - 1;
        }
        p
    };
    let mut best = vec![f64::INFINITY; full as usize + 1];
    let mut split = vec![0u32; full as usize + 1];
    for f in 0..k {
        best[1 << f] = 0.0;
    }
    for s in 1..=full {
        if s.count_ones() < 2 {
            continue;
        }
        if prod(masks[s as usize]) > max_size {
            continue;
        }
        let low = s & s.wrapping_neg();
        let mut a = (s - 1) & s;
        while a > 0 {
            if a & low != 0 {
                let b = s ^ a;
                let c = best[a as usize] + best[b as usize] + prod(masks[a as usize] | masks[b as usize]);
                if c < best[s as usize] {
                    best[s as usize] = c;
                    split[s as usize] = a;
                }
            }
            a = (a - 1) & s;
        }
    }
    Some(SubPlan { cost: best[full as usize], split, masks, loc })
}
