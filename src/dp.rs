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
