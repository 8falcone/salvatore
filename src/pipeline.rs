//! Cycle 2 : pipeline à budget de temps réel unique.
//! Étape 1 : multi-start glouton (cycle 1) pendant `frac * budget`, on garde les `ntop` meilleurs arbres.
//! Étape 2 : reconfiguration locale (k feuilles) de ces `ntop` arbres en parallèle (rayon, un arbre par
//! tâche) jusqu'à l'échéance `budget` ; on rend le meilleur. Le partage `frac` se règle sur
//! l'entraînement seulement ; aucune constante propre à un graphe.

use crate::cost::cost;
use crate::graph::Hypergraph;
use crate::randgreedy::{multistart_top, SplitMix};
use crate::reconf::reconfigure;
use crate::tree::Tree;
use rayon::prelude::*;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub frac: f64,
    pub ntop: usize,
    pub k: usize,
    /// mode RAM : plafond = largeur du meilleur arbre de l'étape 1, jamais dépassée ; seuls les arbres
    /// qui la respectent sont retenus au final
    pub ram_cap: bool,
}

pub const DEFAULT: Params = Params { frac: 0.3, ntop: 8, k: 8, ram_cap: true };

pub struct PipeResult {
    pub path: Vec<(usize, usize)>,
    pub flops: f64,
    /// meilleur coût de l'étape 1 (glouton seul, sur `frac * budget`)
    pub flops_stage1: f64,
    pub draws: u64,
    pub elapsed: Duration,
}

pub fn pipeline(g: &Hypergraph, budget: Duration, seed: u64, p: &Params) -> PipeResult {
    let t0 = Instant::now();
    let deadline = t0 + budget;
    let (top, draws) = multistart_top(g, budget.mul_f64(p.frac), seed, p.ntop);
    let flops_stage1 = top[0].flops;
    let n = g.n_tensors();
    let width0 = cost(g, &Tree::from_ssa(g, &top[0].path).unwrap()).log2_width;
    let max_size = if p.ram_cap { (width0 + 1e-9).exp2() } else { f64::INFINITY };
    let res: Vec<(f64, f64, Vec<(usize, usize)>)> = top
        .par_iter()
        .enumerate()
        .map(|(i, d)| {
            let mut t = Tree::from_ssa(g, &d.path).expect("chemin du glouton");
            let mut rng = SplitMix(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ (i as u64 + 1).wrapping_mul(0xA24BAED4963EE407));
            reconfigure(g, &mut t, p.k, max_size, Some(deadline), &mut rng, usize::MAX);
            { let c = cost(g, &t); (c.flops, c.log2_width, t.to_ssa(n)) }
        })
        .collect();
    let (flops, _, path) = res.into_iter().filter(|r| !p.ram_cap || r.1 <= width0 + 1e-9).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    PipeResult { path, flops, flops_stage1, draws, elapsed: t0.elapsed() }
}
