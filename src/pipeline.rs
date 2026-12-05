//! Pipeline à budget de temps réel unique (cycle 2, étendu au cycle 3).
//! Étape 1 : portfolio de squelettes pendant `frac * budget`. Cycle 2 : multi-start glouton seul, on garde
//! les `ntop` meilleurs. Cycle 3 (`part = true`) : les tirages de rang pair sont gloutons, ceux de rang
//! impair sont des squelettes par bisection récursive (`partition.rs`) ; on garde les `ntop / 2` meilleurs
//! de chaque origine. Étape 2 : reconfiguration locale (k feuilles) de ces arbres en parallèle (rayon, un
//! arbre par tâche) jusqu'à l'échéance `budget` ; on rend le meilleur. Plafond de RAM (mode RAM) : largeur
//! du meilleur squelette, quelle qu'en soit l'origine (cycle 2 : celle du meilleur glouton, identique quand
//! `part = false`). Aucune constante propre à un graphe.

use crate::cost::cost;
use crate::graph::Hypergraph;
use crate::partition::{part_params, partition_path};
use crate::randgreedy::{draw_params, greedy_draw, Prep, SplitMix};
use crate::reconf::reconfigure;
use crate::tree::Tree;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub frac: f64,
    pub ntop: usize,
    pub k: usize,
    /// mode RAM : plafond = largeur du meilleur squelette, jamais dépassée ; seuls les arbres
    /// qui la respectent sont retenus au final
    pub ram_cap: bool,
    /// cycle 3 : portfolio glouton + partition
    pub part: bool,
    /// 0 : plafond = largeur du meilleur squelette (règle écrite avant mesure) ; 1 : maximum, sur les deux origines, de la largeur du meilleur squelette de chaque origine
    pub cap_mode: u8,
}

pub const DEFAULT: Params = Params { frac: 0.3, ntop: 8, k: 8, ram_cap: true, part: true, cap_mode: 1 };

pub struct PipeResult {
    pub path: Vec<(usize, usize)>,
    pub flops: f64,
    /// meilleur coût de l'étape 1 (squelette seul, sur `frac * budget`)
    pub flops_stage1: f64,
    pub draws: u64,
    pub elapsed: Duration,
}

/// Diagnostic d'un appel de `pipeline`, vidé par le banc.
#[derive(Clone, Debug)]
pub struct Diag {
    /// le meilleur arbre final vient d'un squelette de partition
    pub final_from_part: bool,
    /// le meilleur squelette (avant reconfiguration) est une partition
    pub best_skel_part: bool,
    pub skel_greedy_l10: f64,
    pub skel_part_l10: f64,
    pub width0: f64,
    pub final_width: f64,
    pub final_l10: f64,
    pub n_skel_greedy: u64,
    pub n_skel_part: u64,
    pub skipped_128: u64,
    pub tried_nodes: u64,
}

pub static DIAGS: Mutex<Vec<Diag>> = Mutex::new(Vec::new());

struct Skel {
    path: Vec<(usize, usize)>,
    flops: f64,
    width: f64,
    part: bool,
}

pub fn pipeline(g: &Hypergraph, budget: Duration, seed: u64, p: &Params) -> PipeResult {
    let t0 = Instant::now();
    let deadline = t0 + budget;
    crate::dp::SKIPPED_128.store(0, Ordering::Relaxed);
    crate::dp::TRIED_NODES.store(0, Ordering::Relaxed);
    let n = g.n_tensors();
    let prep = Prep::new(g);
    let stage1 = budget.mul_f64(p.frac);
    let (cap_g, cap_p) = if p.part { (p.ntop / 2, p.ntop - p.ntop / 2) } else { (p.ntop, 0) };
    let bound_bits = AtomicU64::new(f64::INFINITY.to_bits());
    let top_g: Mutex<Vec<Skel>> = Mutex::new(Vec::new());
    let top_p: Mutex<Vec<Skel>> = Mutex::new(Vec::new());
    let next = AtomicU64::new(0);
    let (cnt_g, cnt_p) = (AtomicU64::new(0), AtomicU64::new(0));
    rayon::scope(|s| {
        for _ in 0..rayon::current_num_threads() {
            s.spawn(|_| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx > 0 && t0.elapsed() >= stage1 {
                    break;
                }
                if !p.part || idx % 2 == 0 {
                    let gi = if p.part { idx / 2 } else { idx };
                    let (alpha, temp, mut rng) = draw_params(seed, gi);
                    let bound = f64::from_bits(bound_bits.load(Ordering::Relaxed));
                    if let Some(d) = greedy_draw(&prep, alpha, temp, &mut rng, bound) {
                        cnt_g.fetch_add(1, Ordering::Relaxed);
                        let width = cost(g, &Tree::from_ssa(g, &d.path).unwrap()).log2_width;
                        let mut v = top_g.lock().unwrap();
                        v.push(Skel { path: d.path, flops: d.flops, width, part: false });
                        v.sort_by(|a, b| a.flops.total_cmp(&b.flops));
                        v.truncate(cap_g);
                        if v.len() == cap_g {
                            bound_bits.store(v[cap_g - 1].flops.to_bits(), Ordering::Relaxed);
                        }
                    }
                } else {
                    let (pp, rng) = part_params(seed, idx / 2);
                    let path = partition_path(g, pp, rng);
                    let c = cost(g, &Tree::from_ssa(g, &path).expect("squelette de partition"));
                    cnt_p.fetch_add(1, Ordering::Relaxed);
                    let mut v = top_p.lock().unwrap();
                    v.push(Skel { path, flops: c.flops, width: c.log2_width, part: true });
                    v.sort_by(|a, b| a.flops.total_cmp(&b.flops));
                    v.truncate(cap_p);
                }
            });
        }
    });
    let mut skels: Vec<Skel> = top_g.into_inner().unwrap();
    skels.extend(top_p.into_inner().unwrap());
    skels.sort_by(|a, b| a.flops.total_cmp(&b.flops));
    let flops_stage1 = skels[0].flops;
    let width0 = if p.cap_mode == 1 {
        let wo = |part: bool| skels.iter().find(|s| s.part == part).map(|s| s.width);
        wo(false).into_iter().chain(wo(true)).fold(f64::NEG_INFINITY, f64::max)
    } else {
        skels[0].width
    };
    let best_skel_part = skels[0].part;
    let l10_of = |part: bool| skels.iter().filter(|s| s.part == part).map(|s| s.flops).fold(f64::INFINITY, f64::min).log10();
    let (skel_greedy_l10, skel_part_l10) = (l10_of(false), l10_of(true));
    let max_size = if p.ram_cap { (width0 + 1e-9).exp2() } else { f64::INFINITY };
    let res: Vec<(f64, f64, Vec<(usize, usize)>, bool)> = skels
        .par_iter()
        .enumerate()
        .map(|(i, d)| {
            let mut t = Tree::from_ssa(g, &d.path).expect("chemin du squelette");
            let mut rng = SplitMix(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ (i as u64 + 1).wrapping_mul(0xA24BAED4963EE407));
            reconfigure(g, &mut t, p.k, max_size, Some(deadline), &mut rng, usize::MAX);
            { let c = cost(g, &t); (c.flops, c.log2_width, t.to_ssa(n), d.part) }
        })
        .collect();
    let (flops, fw, path, fpart) =
        res.into_iter().filter(|r| !p.ram_cap || r.1 <= width0 + 1e-9).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    DIAGS.lock().unwrap().push(Diag {
        final_from_part: fpart,
        best_skel_part,
        skel_greedy_l10,
        skel_part_l10,
        width0,
        final_width: fw,
        final_l10: flops.log10(),
        n_skel_greedy: cnt_g.load(Ordering::Relaxed),
        n_skel_part: cnt_p.load(Ordering::Relaxed),
        skipped_128: crate::dp::SKIPPED_128.load(Ordering::Relaxed),
        tried_nodes: crate::dp::TRIED_NODES.load(Ordering::Relaxed),
    });
    PipeResult { path, flops, flops_stage1, draws: next.load(Ordering::Relaxed), elapsed: t0.elapsed() }
}
