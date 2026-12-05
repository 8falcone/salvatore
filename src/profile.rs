//! Cycle 5 : sous-commandes `profile` (débits du pipeline réel, instrumentation de `prof.rs`) et `micro`
//! (travail FIXE et mono-fil par étape, chronométré, avec empreintes des résultats pour la non-régression).
//! `golden_run` est aussi la base du test de non-régression (`tests.rs`) : les empreintes ne dépendent
//! que de nombres d'itérations fixes, jamais d'un budget de temps.

use crate::anneal::{anneal, SaParams, Stop};
use crate::cost::cost;
use crate::generators::all_graphs;
use crate::graph::Hypergraph;
use crate::partition::{part_params, partition_path};
use crate::pipeline::{pipeline, Params, DEFAULT};
use crate::prof;
use crate::randgreedy::{draw_params, greedy_draw, Prep, SplitMix};
use crate::reconf::reconfigure;
use crate::tree::Tree;
use std::time::{Duration, Instant};

fn fnv(h: &mut u64, x: u64) {
    *h ^= x;
    *h = h.wrapping_mul(0x100000001b3);
}

fn hash_path(h: &mut u64, p: &[(usize, usize)]) {
    for &(a, b) in p {
        fnv(h, a as u64);
        fnv(h, b as u64);
    }
}

pub fn hash_tree(t: &Tree) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    fnv(&mut h, t.root as u64);
    for nd in &t.nodes {
        fnv(&mut h, nd.left.map_or(u64::MAX, |x| x as u64));
        fnv(&mut h, nd.right.map_or(u64::MAX, |x| x as u64));
        fnv(&mut h, nd.leaf.map_or(u64::MAX, |x| x as u64));
        for &i in &nd.inds {
            fnv(&mut h, i as u64);
        }
        fnv(&mut h, 0xffff);
    }
    h
}

/// Résultat d'un `golden_run` : (nom de l'étape, empreinte, secondes, unités de travail).
pub struct Stage {
    pub name: &'static str,
    pub hash: u64,
    pub secs: f64,
    pub units: u64,
}

/// Travail fixe, mono-fil, déterministe : `scale` multiplie les nombres d'itérations.
/// Étapes : tirages gloutons, squelettes de partition, reconfiguration (départ partition, plafond = sa
/// largeur), reconfiguration en mode réparation (départ glouton, plafond = largeur de la partition),
/// recuit à nombre de coups fixe.
pub fn golden_run(g: &Hypergraph, scale: u64) -> Vec<Stage> {
    let n = g.n_tensors();
    let mut out = Vec::new();
    // 1. glouton
    let t = Instant::now();
    let prep = Prep::new(g);
    let (mut h, mut best): (u64, Option<(f64, Vec<(usize, usize)>)>) = (0xcbf29ce484222325, None);
    let ndraw = 20 * scale;
    for idx in 0..ndraw {
        let (alpha, temp, mut rng) = draw_params(1, idx);
        let d = greedy_draw(&prep, alpha, temp, &mut rng, f64::INFINITY).unwrap();
        hash_path(&mut h, &d.path);
        fnv(&mut h, d.flops.to_bits());
        if best.as_ref().is_none_or(|b| d.flops < b.0) {
            best = Some((d.flops, d.path));
        }
    }
    out.push(Stage { name: "glouton", hash: h, secs: t.elapsed().as_secs_f64(), units: ndraw });
    let greedy_path = best.unwrap().1;
    // 2. partition
    let t = Instant::now();
    let mut h = 0xcbf29ce484222325u64;
    let mut bestp: Option<(f64, Vec<(usize, usize)>)> = None;
    let npart = 2 * scale;
    for idx in 0..npart {
        let (pp, rng) = part_params(7, idx);
        let path = partition_path(g, pp, rng);
        hash_path(&mut h, &path);
        let c = cost(g, &Tree::from_ssa(g, &path).unwrap());
        if bestp.as_ref().is_none_or(|b| c.flops < b.0) {
            bestp = Some((c.flops, path));
        }
    }
    out.push(Stage { name: "partition", hash: h, secs: t.elapsed().as_secs_f64(), units: npart });
    let part_path = bestp.unwrap().1;
    let tp = Tree::from_ssa(g, &part_path).unwrap();
    let cap = cost(g, &tp).log2_width;
    let max_size = (cap + 1e-9).exp2();
    // 3. reconfiguration depuis la partition (une passe déterministe jusqu'à convergence + 1 passe aléatoire)
    let t = Instant::now();
    let mut tr = tp.clone();
    let mut rng = SplitMix(5);
    let st = reconfigure(g, &mut tr, 8, max_size, None, &mut rng, 4);
    out.push(Stage { name: "reconf", hash: hash_tree(&tr), secs: t.elapsed().as_secs_f64(), units: st.tried as u64 });
    // 3b. réparation : départ glouton, plafond de la partition
    let t = Instant::now();
    let mut tg = Tree::from_ssa(g, &greedy_path).unwrap();
    let mut rng = SplitMix(6);
    let st = reconfigure(g, &mut tg, 8, max_size, None, &mut rng, 1);
    out.push(Stage { name: "reconf_rep", hash: hash_tree(&tg), secs: t.elapsed().as_secs_f64(), units: st.tried as u64 });
    // 4. recuit à nombre de coups fixe, départ = arbre reconfiguré
    let t = Instant::now();
    let mut ta = tr.clone();
    let mut rng = SplitMix(9);
    let moves = 20000 * scale;
    let sa = anneal(g, &mut ta, cap, &SaParams { t0: 0.2, t1: 0.005 }, Stop::Moves(moves), &mut rng);
    let mut h = hash_tree(&ta);
    fnv(&mut h, sa.accepted);
    fnv(&mut h, sa.best_flops.to_bits());
    out.push(Stage { name: "recuit", hash: h, secs: t.elapsed().as_secs_f64(), units: moves });
    let _ = n;
    out
}

fn graph_cap(name: &str) -> Option<f64> {
    let s = std::fs::read_to_string("bench/cotengra_full_seeds.json").ok()?;
    let v: serde_json::Value = serde_json::from_str(&s).ok()?;
    v["graphs"][name]["median_log2_size"].as_f64()
}

/// `micro [--scale N]` : débit mono-fil par étape et empreintes.
pub fn run_micro(args: &[String]) {
    let scale = args.iter().position(|a| a == "--scale").and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<u64>().ok()).unwrap_or(5);
    if args.iter().any(|a| a == "--sans-memo") {
        crate::reconf::MEMO_ON.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    println!("MICRO (mono-fil, travail fixe, scale {scale}) : étape, unités, secondes, unités/s, empreinte");
    for (name, g, _) in all_graphs() {
        for s in golden_run(&g, scale) {
            println!("{name:<14} {:<11} {:>9} {:>9.4} s {:>14.1}/s  {:016x}", s.name, s.units, s.secs, s.units as f64 / s.secs, s.hash);
        }
    }
}

/// `golden` : empreintes à scale 1, une ligne par graphe et étape (format du fichier de référence).
pub fn run_golden() {
    for (name, g, _) in all_graphs() {
        for s in golden_run(&g, 1) {
            println!("{name} {} {:016x}", s.name, s.hash);
        }
    }
}

/// `profile [--seeds N] [--budget S]` : débits et répartition du temps du pipeline réel, plafond cotengra.
pub fn run_profile(args: &[String]) {
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<f64>().ok());
    let nseeds = opt("--seeds").unwrap_or(3.0) as u64;
    let budget = opt("--budget").unwrap_or(1.0);
    let threads = rayon::current_num_threads() as f64;
    println!("PROFIL du pipeline réel, budget {budget} s, {nseeds} graines, {threads} fils, plafond cotengra");
    println!("débits : par seconde de mur (tous fils) ; entre crochets, par seconde-fil passée dans l'étape");
    for (name, g, _) in all_graphs() {
        let p = Params { max_width: graph_cap(&name), ..DEFAULT };
        let s0 = prof::snap();
        let t0 = Instant::now();
        for seed in 0..nseeds {
            pipeline(&g, Duration::from_secs_f64(budget), seed, &p);
        }
        let wall = t0.elapsed().as_secs_f64();
        let d = prof::snap().since(&s0);
        let fil = wall * threads;
        let sec = |ns: u64| ns as f64 * 1e-9;
        let pct = |ns: u64| 100.0 * sec(ns) / fil;
        let rate = |n: u64, ns: u64| format!("{:>10.0} [{:>10.0}]", n as f64 / wall, n as f64 / sec(ns).max(1e-9));
        println!("{name}");
        println!("  glouton   tirages terminés {} abandonnés {}  {} /s   part {:5.1} %", d.GREEDY_DONE, d.GREEDY_ABORT, rate(d.GREEDY_DONE + d.GREEDY_ABORT, d.GREEDY_NS), pct(d.GREEDY_NS));
        println!("  partition squelettes {}  {} /s   part {:5.1} %", d.PART_N, rate(d.PART_N, d.PART_NS), pct(d.PART_NS));
        println!("     dont bisections {}  {} /s   part {:5.1} %   groupes {}  {} /s   part {:5.1} %", d.BISECT_N, rate(d.BISECT_N, d.BISECT_NS), pct(d.BISECT_NS), d.GROUP_N, rate(d.GROUP_N, d.GROUP_NS), pct(d.GROUP_NS));
        println!("       bisection : coarsening {:5.1} %  init {:5.1} %  FM par niveau {:5.1} %  sous-graphes {:5.1} %", pct(d.COARSEN_NS), pct(d.INIT_NS), pct(d.REFINE_NS), pct(d.SUBG_NS));
        println!("  reconf    essais de nœud {} (remplacés {})  {} /s   part {:5.1} %   dont DP {} plans {:5.1} %  mémo {} ", d.TRIED, d.IMPROVED, rate(d.TRIED, d.RECONF_NS), pct(d.RECONF_NS), d.DP_N, pct(d.DP_NS), d.MEMO_HIT);
        println!("  recuit    coups {} (acceptés {})  {} /s   part {:5.1} %", d.SA_MOVES, d.SA_ACCEPTED, rate(d.SA_MOVES, d.ANNEAL_NS), pct(d.ANNEAL_NS));
        let tot = d.GREEDY_NS + d.PART_NS + d.RECONF_NS + d.ANNEAL_NS;
        println!("  total étapes {:5.1} % du temps-fil, reste (cost, tri, verrous, attente) {:5.1} %, ignorés>128 {}", pct(tot), 100.0 - pct(tot), d.SKIPPED_128);
    }
}
