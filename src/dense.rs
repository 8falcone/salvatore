//! Vérité terrain numérique : contraction dense réelle en f64 (réseaux minuscules).

use crate::graph::Hypergraph;
use crate::tree::Tree;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[derive(Clone, Debug)]
pub struct Dense {
    pub inds: Vec<usize>,
    pub data: Vec<f64>,
}

pub fn random_tensors(g: &Hypergraph, seed: u64) -> Vec<Dense> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    g.inputs
        .iter()
        .map(|t| {
            let len: usize = t.iter().map(|&i| g.dims[i]).product();
            Dense { inds: t.clone(), data: (0..len).map(|_| rng.gen_range(-1.0..1.0)).collect() }
        })
        .collect()
}

fn strides(g: &Hypergraph, inds: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; inds.len()];
    for k in (0..inds.len().saturating_sub(1)).rev() {
        s[k] = s[k + 1] * g.dims[inds[k + 1]];
    }
    s
}

/// Einsum général par sommation directe : sortie dans l'ordre `out`.
pub fn einsum(g: &Hypergraph, ts: &[&Dense], out: &[usize]) -> Dense {
    let mut all: Vec<usize> = out.to_vec();
    for t in ts {
        for &i in &t.inds {
            if !all.contains(&i) {
                all.push(i);
            }
        }
    }
    let pos = |i: usize| all.iter().position(|&x| x == i).unwrap();
    let ostr = strides(g, out);
    let mut o_st = vec![0usize; all.len()];
    for (k, &i) in out.iter().enumerate() {
        o_st[pos(i)] = ostr[k];
    }
    let t_st: Vec<Vec<usize>> = ts
        .iter()
        .map(|t| {
            let st = strides(g, &t.inds);
            let mut v = vec![0usize; all.len()];
            for (k, &i) in t.inds.iter().enumerate() {
                v[pos(i)] = st[k];
            }
            v
        })
        .collect();
    let dims: Vec<usize> = all.iter().map(|&i| g.dims[i]).collect();
    let olen: usize = out.iter().map(|&i| g.dims[i]).product();
    let mut res = vec![0.0f64; olen];
    let mut ctr = vec![0usize; all.len()];
    let total: usize = dims.iter().product();
    for _ in 0..total {
        let mut prod = 1.0;
        for (t, st) in ts.iter().zip(&t_st) {
            let off: usize = ctr.iter().zip(st).map(|(c, s)| c * s).sum();
            prod *= t.data[off];
        }
        let oo: usize = ctr.iter().zip(&o_st).map(|(c, s)| c * s).sum();
        res[oo] += prod;
        for k in (0..ctr.len()).rev() {
            ctr[k] += 1;
            if ctr[k] < dims[k] {
                break;
            }
            ctr[k] = 0;
        }
    }
    Dense { inds: out.to_vec(), data: res }
}

/// Contracte l'arbre en suivant `nd.inds` de chaque nœud (règle correcte).
/// `wrong_rule` : règle fausse volontaire (somme sur tous les indices partagés
/// par la paire, sans regarder l'extérieur ni les indices ouverts).
pub fn contract_tree(g: &Hypergraph, t: &Tree, ts: &[Dense], wrong_rule: bool) -> Dense {
    fn rec(g: &Hypergraph, t: &Tree, ts: &[Dense], v: usize, wrong: bool) -> Dense {
        let nd = &t.nodes[v];
        if let Some(k) = nd.leaf {
            return ts[k].clone();
        }
        let a = rec(g, t, ts, nd.left.unwrap(), wrong);
        let b = rec(g, t, ts, nd.right.unwrap(), wrong);
        let keep: Vec<usize> = if wrong {
            let mut u: Vec<usize> = a.inds.iter().chain(b.inds.iter()).cloned().collect();
            u.sort_unstable();
            u.dedup();
            u.into_iter().filter(|i| !(a.inds.contains(i) && b.inds.contains(i))).collect()
        } else {
            nd.inds.clone()
        };
        einsum(g, &[&a, &b], &keep)
    }
    rec(g, t, ts, t.root, wrong_rule)
}

pub fn einsum_naive(g: &Hypergraph, ts: &[Dense]) -> Dense {
    let refs: Vec<&Dense> = ts.iter().collect();
    einsum(g, &refs, &g.output)
}

/// Réordonne les axes de `a` selon `order` (même ensemble d'indices).
pub fn reorder(g: &Hypergraph, a: &Dense, order: &[usize]) -> Dense {
    einsum(g, &[a], order)
}

/// Erreur relative max (|a-b|max / |b|max) après alignement sur `order`.
/// INFINIE si les ensembles d'indices diffèrent.
pub fn rel_diff(g: &Hypergraph, a: &Dense, b: &Dense, order: &[usize]) -> f64 {
    let mut sa = a.inds.clone();
    let mut sb = b.inds.clone();
    let mut so = order.to_vec();
    sa.sort_unstable();
    sb.sort_unstable();
    so.sort_unstable();
    if sa != sb || sa != so {
        return f64::INFINITY;
    }
    let (a, b) = (reorder(g, a, order), reorder(g, b, order));
    let scale = b.data.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-300);
    a.data.iter().zip(&b.data).fold(0.0f64, |m, (x, y)| m.max((x - y).abs())) / scale
}
