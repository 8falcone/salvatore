//! Pipeline à budget de temps réel unique (cycle 2, cycle 3, cycle 4).
//!
//! Cycle 4 : le budget est coupé en `W = max(1, round(budget / wave_len))` vagues. À chaque vague :
//! (1) tirage de squelettes pendant `frac` de la tranche (rangs pairs : glouton aléatoire, rangs impairs :
//! partition récursive) ; on garde les `ntop/2` meilleurs de chaque origine, et seuls ceux dont la largeur
//! respecte le plafond sont gardés ; (2) raffinement parallèle (un départ par cœur, rayon) de ces squelettes
//! et, à partir de la vague 2, de `cont` copies du meilleur arbre courant (graine de recuit différente) :
//! reconfiguration déterministe jusqu'à convergence, puis `rounds` alternances recuit / reconfiguration,
//! puis reconfiguration aléatoire jusqu'à l'échéance de la vague. Le meilleur arbre de TOUTES les vagues
//! est conservé STRICTEMENT (remplacé seulement par un arbre de coût strictement plus bas qui respecte le
//! plafond).
//!
//! Plafond de RAM : `Params.max_width = Some(w)` (log2 de la taille d'un intermédiaire), contrainte dure
//! pour les squelettes, la reconfiguration, le recuit et l'arbre final. Si aucun squelette de la vague 1 ne
//! tient, repli : le plafond est relevé à la largeur du squelette le plus étroit vu (signalé dans `Diag`).
//! `None` (défaut du cycle 3) : plafond = maximum, sur les deux origines, de la largeur du meilleur squelette
//! de chaque origine de la vague 1. Aucune constante propre à un graphe, l'optimiseur ne lit rien de cotengra.

use crate::anneal::{anneal, SaParams, Stop};
use crate::cost::cost;
use crate::graph::Hypergraph;
use crate::partition::{part_params, partition_path};
use crate::randgreedy::{draw_params, greedy_draw, Prep, SplitMix};
use crate::reconf::reconfigure;
use crate::tree::Tree;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// part de chaque vague consacrée au tirage de squelettes
    pub frac: f64,
    /// nombre de squelettes raffinés par vague (moitié par origine)
    pub ntop: usize,
    pub k: usize,
    /// plafond de RAM dur, log2 de la taille d'un intermédiaire ; None = règle par défaut du cycle 3
    pub max_width: Option<f64>,
    /// squelettes de partition dans le portfolio
    pub part: bool,
    /// recuit : température de départ et d'arrivée (unités de ln(flops))
    pub t0: f64,
    pub t1: f64,
    /// part de la tranche de raffinement consacrée au recuit (0 = pas de recuit)
    pub sa_frac: f64,
    /// nombre d'alternances recuit / reconfiguration
    pub rounds: usize,
    /// durée visée d'une vague en secondes
    pub wave_len: f64,
    /// départs qui reprennent le meilleur arbre courant à chaque vague à partir de la 2e
    pub cont: usize,
}

/// Défaut du cycle 4 : valeurs retenues sur l'entraînement, voir RESEARCH_LOG.md.
pub const DEFAULT: Params = Params {
    frac: 0.3, ntop: 8, k: 8, max_width: None, part: true,
    t0: 0.2, t1: 0.005, sa_frac: 0.3, rounds: 3, wave_len: 0.25, cont: 2,
};

pub struct PipeResult {
    pub path: Vec<(usize, usize)>,
    pub flops: f64,
    /// meilleur coût de squelette de la vague 1 (squelette seul)
    pub flops_stage1: f64,
    pub draws: u64,
    pub elapsed: Duration,
}

/// Diagnostic d'un appel de `pipeline`, vidé par le banc.
#[derive(Clone, Debug)]
pub struct Diag {
    /// origine du meilleur arbre final : 0 glouton, 1 partition
    pub final_from_part: bool,
    pub best_skel_part: bool,
    pub skel_greedy_l10: f64,
    pub skel_part_l10: f64,
    /// plafond effectivement appliqué (log2)
    pub width0: f64,
    pub fallback_cap: bool,
    pub final_width: f64,
    pub final_l10: f64,
    pub n_skel_greedy: u64,
    pub n_skel_part: u64,
    pub skipped_128: u64,
    pub tried_nodes: u64,
    pub waves: usize,
    /// vague (à partir de 0) qui a produit le meilleur arbre final
    pub best_wave: usize,
    pub sa_moves: u64,
    pub sa_accepted: u64,
}

pub static DIAGS: Mutex<Vec<Diag>> = Mutex::new(Vec::new());

struct Skel {
    path: Vec<(usize, usize)>,
    flops: f64,
    width: f64,
    part: bool,
}

/// Raffine un arbre jusqu'à `deadline` : reconfiguration déterministe, `rounds` alternances
/// recuit / reconfiguration, puis reconfiguration aléatoire. Ne dégrade jamais l'arbre.
pub fn refine(g: &Hypergraph, t: &mut Tree, cap_bits: f64, p: &Params, deadline: Instant, rng: &mut SplitMix) -> (u64, u64) {
    let max_size = if cap_bits.is_finite() { (cap_bits + 1e-9).exp2() } else { f64::INFINITY };
    let (mut mv, mut ac) = (0u64, 0u64);
    reconfigure(g, t, p.k, max_size, Some(deadline), rng, 0);
    let feasible = cost(g, t).log2_width <= cap_bits + 1e-9;
    if feasible && p.sa_frac > 0.0 && p.rounds > 0 {
        let now = Instant::now();
        if deadline > now {
            let per = (deadline - now).mul_f64(p.sa_frac) / p.rounds as u32;
            for _ in 0..p.rounds {
                let ts = Instant::now();
                if ts >= deadline {
                    break;
                }
                let before = cost(g, t).flops;
                let saved = t.nodes.clone();
                let st = anneal(g, t, cap_bits, &SaParams { t0: p.t0, t1: p.t1 }, Stop::Until(ts, (ts + per).min(deadline)), rng);
                mv += st.moves;
                ac += st.accepted;
                if cost(g, t).flops > before {
                    t.nodes = saved;
                }
                reconfigure(g, t, p.k, max_size, Some(deadline), rng, 0);
            }
        }
    }
    reconfigure(g, t, p.k, max_size, Some(deadline), rng, usize::MAX);
    (mv, ac)
}

pub fn pipeline(g: &Hypergraph, budget: Duration, seed: u64, p: &Params) -> PipeResult {
    let t0 = Instant::now();
    let snap0 = crate::prof::snap();
    let n = g.n_tensors();
    let prep = Prep::new(g);
    let waves = ((budget.as_secs_f64() / p.wave_len).round() as usize).max(1);
    let cont = p.cont.min(p.ntop.saturating_sub(2));
    // meilleur global : (flops, width, path, origine partition, vague)
    let mut best: Option<(f64, f64, Vec<(usize, usize)>, bool, usize)> = None;
    // plafond effectif (log2), INFINITY tant que non fixé
    let mut cap_bits: f64 = p.max_width.unwrap_or(f64::INFINITY);
    let mut cap_fixed = p.max_width.is_some();
    let (mut fallback_cap, mut flops_stage1) = (false, f64::NAN);
    let (mut best_skel_part, mut skel_greedy_l10, mut skel_part_l10) = (false, f64::NAN, f64::NAN);
    let (mut tot_g, mut tot_p, mut draws_total) = (0u64, 0u64, 0u64);
    let (mut sa_moves, mut sa_acc) = (0u64, 0u64);
    for w in 0..waves {
        let w_start = t0 + budget.mul_f64(w as f64 / waves as f64);
        let w_end = if w + 1 == waves { t0 + budget } else { t0 + budget.mul_f64((w + 1) as f64 / waves as f64) };
        let stage1_end = w_start + (w_end - w_start).mul_f64(p.frac);
        let fresh = if w == 0 { p.ntop } else { p.ntop - cont };
        let (cap_g, cap_p) = if p.part { (fresh.div_ceil(2), fresh / 2) } else { (fresh, 0) };
        let bound_bits = AtomicU64::new(f64::INFINITY.to_bits());
        let top_g: Mutex<Vec<Skel>> = Mutex::new(Vec::new());
        let top_p: Mutex<Vec<Skel>> = Mutex::new(Vec::new());
        let narrowest: Mutex<Vec<Skel>> = Mutex::new(Vec::new());
        let next = AtomicU64::new(0);
        let (cnt_g, cnt_p) = (AtomicU64::new(0), AtomicU64::new(0));
        let off = (w as u64) << 32;
        let filter = cap_bits;
        rayon::scope(|s| {
            for _ in 0..rayon::current_num_threads() {
                s.spawn(|_| loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx > 0 && Instant::now() >= stage1_end {
                        break;
                    }
                    let skel = if !p.part || idx % 2 == 0 {
                        let gi = off + if p.part { idx / 2 } else { idx };
                        let (alpha, temp, mut rng) = draw_params(seed, gi);
                        let bound = f64::from_bits(bound_bits.load(Ordering::Relaxed));
                        let t_in = Instant::now();
                        let gd = greedy_draw(&prep, alpha, temp, &mut rng, bound);
                        let gd = gd.map(|d| {
                            let width = cost(g, &Tree::from_ssa(g, &d.path).unwrap()).log2_width;
                            (d, width)
                        });
                        crate::prof::add(&crate::prof::GREEDY_NS, crate::prof::since_ns(t_in));
                        crate::prof::add(if gd.is_some() { &crate::prof::GREEDY_DONE } else { &crate::prof::GREEDY_ABORT }, 1);
                        match gd {
                            Some((d, width)) => {
                                cnt_g.fetch_add(1, Ordering::Relaxed);
                                Skel { path: d.path, flops: d.flops, width, part: false }
                            }
                            None => continue,
                        }
                    } else {
                        let (pp, rng) = part_params(seed, off + idx / 2);
                        let t_in = Instant::now();
                        let path = partition_path(g, pp, rng);
                        let c = cost(g, &Tree::from_ssa(g, &path).expect("squelette de partition"));
                        crate::prof::add(&crate::prof::PART_NS, crate::prof::since_ns(t_in));
                        crate::prof::add(&crate::prof::PART_N, 1);
                        cnt_p.fetch_add(1, Ordering::Relaxed);
                        Skel { path, flops: c.flops, width: c.log2_width, part: true }
                    };
                    {
                        let mut nw = narrowest.lock().unwrap();
                        if nw.len() < p.ntop || nw[nw.len() - 1].width > skel.width {
                            nw.push(Skel { path: skel.path.clone(), flops: skel.flops, width: skel.width, part: skel.part });
                            nw.sort_by(|a, b| a.width.total_cmp(&b.width).then(a.flops.total_cmp(&b.flops)));
                            nw.truncate(p.ntop);
                        }
                    }
                    if skel.width > filter + 1e-9 {
                        continue;
                    }
                    if !skel.part {
                        let mut v = top_g.lock().unwrap();
                        v.push(skel);
                        v.sort_by(|a, b| a.flops.total_cmp(&b.flops));
                        v.truncate(cap_g.max(1));
                        if v.len() == cap_g.max(1) {
                            bound_bits.store(v[v.len() - 1].flops.to_bits(), Ordering::Relaxed);
                        }
                    } else {
                        let mut v = top_p.lock().unwrap();
                        v.push(skel);
                        v.sort_by(|a, b| a.flops.total_cmp(&b.flops));
                        v.truncate(cap_p.max(1));
                    }
                });
            }
        });
        draws_total += next.load(Ordering::Relaxed);
        tot_g += cnt_g.load(Ordering::Relaxed);
        tot_p += cnt_p.load(Ordering::Relaxed);
        let mut skels: Vec<Skel> = top_g.into_inner().unwrap();
        skels.extend(top_p.into_inner().unwrap());
        skels.sort_by(|a, b| a.flops.total_cmp(&b.flops));
        if w == 0 {
            if skels.is_empty() {
                // repli : aucun squelette ne tient sous le plafond, on part des plus étroits ; le plafond reste dur
                // pour tout nouvel intermédiaire et la reconfiguration répare la largeur (voir reconf.rs)
                skels = narrowest.into_inner().unwrap();
                assert!(!skels.is_empty(), "aucun squelette tiré");
                fallback_cap = true;
            }
            skels.sort_by(|a, b| a.flops.total_cmp(&b.flops));
            flops_stage1 = skels[0].flops;
            best_skel_part = skels[0].part;
            let l10_of = |part: bool| skels.iter().filter(|s| s.part == part).map(|s| s.flops).fold(f64::INFINITY, f64::min).log10();
            skel_greedy_l10 = l10_of(false);
            skel_part_l10 = l10_of(true);
            if !cap_fixed {
                let wo = |part: bool| skels.iter().find(|s| s.part == part).map(|s| s.width);
                cap_bits = wo(false).into_iter().chain(wo(true)).fold(f64::NEG_INFINITY, f64::max);
                cap_fixed = true;
            }
        }
        // départs : squelettes frais, puis continuations du meilleur courant
        let mut tasks: Vec<(Vec<(usize, usize)>, bool)> = skels.iter().map(|s| (s.path.clone(), s.part)).collect();
        if let Some(b) = &best {
            let want = if w == 0 { 0 } else { (p.ntop).saturating_sub(tasks.len()).max(cont) };
            for _ in 0..want {
                tasks.push((b.2.clone(), b.3));
            }
        }
        if tasks.is_empty() {
            continue;
        }
        let results: Mutex<Vec<(f64, f64, Vec<(usize, usize)>, bool, u64, u64)>> = Mutex::new(Vec::new());
        rayon::scope(|s| {
            for (i, (path, from_part)) in tasks.iter().enumerate() {
                let results = &results;
                let cb = cap_bits;
                s.spawn(move |_| {
                    let mut t = Tree::from_ssa(g, path).expect("chemin de départ");
                    let mut rng = SplitMix(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ ((w as u64) << 20 | (i as u64 + 1)).wrapping_mul(0xA24BAED4963EE407));
                    let (mv, ac) = refine(g, &mut t, cb, p, w_end, &mut rng);
                    let c = cost(g, &t);
                    results.lock().unwrap().push((c.flops, c.log2_width, t.to_ssa(n), *from_part, mv, ac));
                });
            }
        });
        for (flops, width, path, fp, mv, ac) in results.into_inner().unwrap() {
            sa_moves += mv;
            sa_acc += ac;
            // ordre strict : un arbre qui respecte le plafond bat tout arbre qui ne le respecte pas ; à
            // respect égal, flops strictement plus bas (hors plafond : largeur plus étroite d'abord)
            let ok = width <= cap_bits + 1e-9;
            let better = match &best {
                None => true,
                Some(b) => {
                    let bok = b.1 <= cap_bits + 1e-9;
                    if ok != bok { ok } else if ok { flops < b.0 } else { width < b.1 - 1e-9 || (width <= b.1 + 1e-9 && flops < b.0) }
                }
            };
            if better {
                best = Some((flops, width, path, fp, w));
            }
        }
    }
    let (flops, fw, path, fpart, bw) = best.expect("aucun arbre");
    fallback_cap = fw > cap_bits + 1e-9;
    DIAGS.lock().unwrap().push(Diag {
        final_from_part: fpart,
        best_skel_part,
        skel_greedy_l10,
        skel_part_l10,
        width0: cap_bits,
        fallback_cap,
        final_width: fw,
        final_l10: flops.log10(),
        n_skel_greedy: tot_g,
        n_skel_part: tot_p,
        skipped_128: crate::prof::snap().since(&snap0).SKIPPED_128,
        tried_nodes: crate::prof::snap().since(&snap0).TRIED,
        waves,
        best_wave: bw,
        sa_moves,
        sa_accepted: sa_acc,
    });
    PipeResult { path, flops, flops_stage1, draws: draws_total, elapsed: t0.elapsed() }
}
