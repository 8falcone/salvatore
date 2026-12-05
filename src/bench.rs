//! Banc : Rust (greedy phase 1 et glouton aléatoire à budget de temps, 5 graines) contre
//! cotengra Rapide / Lourd / pleine puissance, lus dans `bench/cotengra_ref.json`.
//! Usage : `bench [--rapide] [--train]` (réduit le banc pendant le réglage ; le banc complet
//! n'a aucune option). Chaque arbre Rust passe le vérificateur strict avant d'être compté.

use crate::cost::cost;
use crate::generators::all_graphs;
use crate::graph::Hypergraph;
use crate::optimizer::greedy_ssa;
use crate::pipeline::{pipeline, Params, DEFAULT};
use crate::randgreedy::multistart;
use crate::tree::Tree;
use serde_json::json;
use std::time::{Duration, Instant};

pub const SEEDS: [u64; 5] = [0, 1, 2, 3, 4];

#[derive(Clone)]
pub struct Stat {
    pub graph: String,
    pub holdout: bool,
    pub label: String,
    pub l10_med: f64,
    pub l10_best: f64,
    pub l2_med: f64,
    pub l2_best: f64,
    pub ms_med: f64,
    /// tirages par seconde (médiane des graines), méthodes à tirages seulement
    pub draws_per_s: Option<f64>,
    /// cycle 2 : médiane du log10(flops) du glouton seul (étape 1), sinon None
    pub stage1_l10: Option<f64>,
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

fn fmin(v: &[f64]) -> f64 {
    v.iter().cloned().fold(f64::INFINITY, f64::min)
}

/// Une méthode à budget : (graphe, budget, graine) -> (chemin SSA, tirages, temps réel).
type Method<'a> = &'a dyn Fn(&Hypergraph, Duration, u64) -> (Vec<(usize, usize)>, u64, Duration, Option<f64>);

fn m_randgreedy(g: &Hypergraph, budget: Duration, seed: u64) -> (Vec<(usize, usize)>, u64, Duration, Option<f64>) {
    let r = multistart(g, budget, seed);
    (r.path, r.draws, r.elapsed, None)
}

fn m_pipeline(p: Params) -> impl Fn(&Hypergraph, Duration, u64) -> (Vec<(usize, usize)>, u64, Duration, Option<f64>) {
    move |g, budget, seed| {
        let r = pipeline(g, budget, seed, &p);
        (r.path, r.draws, r.elapsed, Some(r.flops_stage1.log10()))
    }
}

/// Médianes Rapide du cycle 1, recopiées de RESEARCH_LOG.md (référence du record, fixée avant le cycle 2) :
/// (graphe, log10(flops), log2(RAM)).
const CYCLE1_REF: [(&str, f64, f64); 9] = [
    ("qaoa40_p2", 8.354, 20.0), ("qaoa60_p2", 10.078, 24.0), ("syc5x5_d12", 9.820, 25.0),
    ("syc6x6_d12", 13.138, 32.0), ("chem1", 9.471, 24.75), ("chem2", 12.862, 31.17),
    ("qaoa50_hold", 9.742, 22.0), ("syc5x6_hold", 10.892, 26.0), ("chem_hold", 9.766, 23.75),
];

fn checked_cost(g: &Hypergraph, path: &[(usize, usize)], what: &str) -> (f64, f64) {
    let tree = Tree::from_ssa(g, path).unwrap_or_else(|e| panic!("{what} : chemin invalide : {e}"));
    tree.verify(g).unwrap_or_else(|e| panic!("{what} : arbre rejeté : {e}"));
    let c = cost(g, &tree);
    (c.log10_flops, c.log2_width)
}

/// Lance `method` sur 5 graines au budget donné. Renvoie la statistique et le meilleur chemin.
fn run_method(
    name: &str, g: &Hypergraph, hold: bool, label: &str, method: Method, budget: Duration,
) -> (Stat, Vec<(usize, usize)>) {
    let (mut l10, mut l2, mut ms, mut dps) = (vec![], vec![], vec![], vec![]);
    let mut best: Option<(f64, Vec<(usize, usize)>)> = None;
    let mut st1: Vec<f64> = vec![];
    for &seed in &SEEDS {
        let (path, draws, el, s1) = method(g, budget, seed);
        if let Some(x) = s1 { st1.push(x); }
        let (a, b) = checked_cost(g, &path, &format!("{label} sur {name}"));
        l10.push(a);
        l2.push(b);
        ms.push(el.as_secs_f64() * 1e3);
        dps.push(draws as f64 / el.as_secs_f64());
        if best.as_ref().is_none_or(|x| a < x.0) {
            best = Some((a, path));
        }
    }
    let st = Stat {
        graph: name.into(),
        holdout: hold,
        label: label.into(),
        l10_med: median(&mut l10.clone()),
        l10_best: fmin(&l10),
        l2_med: median(&mut l2.clone()),
        l2_best: fmin(&l2),
        ms_med: median(&mut ms),
        draws_per_s: Some(median(&mut dps)),
        stage1_l10: if st1.is_empty() { None } else { Some(median(&mut st1)) },
    };
    (st, best.unwrap().1)
}

fn print_header() {
    println!(
        "{:<12} {:<30} {:>9} {:>9} {:>8} {:>8} {:>10} {:>11}",
        "graphe", "méthode", "l10 méd", "l10 best", "l2 méd", "l2 best", "temps ms", "tirages/s"
    );
}

fn print_stat(s: &Stat) {
    let d = s.draws_per_s.map(|x| format!("{x:.0}")).unwrap_or_else(|| "-".into());
    println!(
        "{:<12} {:<30} {:>9.3} {:>9.3} {:>8.2} {:>8.2} {:>10.1} {:>11}",
        if s.holdout { format!("{}*", s.graph) } else { s.graph.clone() },
        s.label, s.l10_med, s.l10_best, s.l2_med, s.l2_best, s.ms_med, d
    );
}

pub fn run_bench(args: &[String]) {
    let rapide_only = args.iter().any(|a| a == "--rapide");
    let train_only = args.iter().any(|a| a == "--train");
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<f64>().ok());
    let params = Params {
        frac: opt("--frac").unwrap_or(DEFAULT.frac),
        ntop: opt("--ntop").map(|x| x as usize).unwrap_or(DEFAULT.ntop),
        k: opt("--k").map(|x| x as usize).unwrap_or(DEFAULT.k),
        ram_cap: opt("--ram").map(|x| x != 0.0).unwrap_or(DEFAULT.ram_cap),
    };
    println!("paramètres du pipeline cycle 2 : {params:?}");
    let skip_c1 = args.iter().any(|a| a == "--sans-cycle1");
    let refs: Option<serde_json::Value> = std::fs::read_to_string("bench/cotengra_ref.json")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    println!("(* = holdout ; l10 = log10(flops), l2 = log2(taille du plus grand intermédiaire) ; 5 graines, médiane et meilleur)");
    print_header();
    let mut stats: Vec<Stat> = Vec::new();
    let mut checks: Vec<String> = Vec::new();
    let mut rapide_paths = serde_json::Map::new();
    let mut debit: Vec<(String, u64, u64, f64)> = Vec::new();
    for (name, g, hold) in all_graphs() {
        if train_only && hold {
            continue;
        }
        let mut rows: Vec<Stat> = Vec::new();
        // greedy de la phase 1 : déterministe, une seule exécution
        let t0 = Instant::now();
        let path = greedy_ssa(&g);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let (a, b) = checked_cost(&g, &path, "greedy phase 1");
        rows.push(Stat { graph: name.clone(), holdout: hold, label: "rust greedy min-flops (ph.1)".into(),
            l10_med: a, l10_best: a, l2_med: b, l2_best: b, ms_med: ms, draws_per_s: None, stage1_l10: None });
        let budgets: Vec<(&str, f64)> = if rapide_only { vec![("Rapide", 1.0)] } else { vec![("Rapide", 1.0), ("Lourd", 10.0)] };
        for (bn, secs) in budgets {
            if !skip_c1 {
                let label = format!("rust randgreedy {bn}");
                let (st, _) = run_method(&name, &g, hold, &label, &m_randgreedy, Duration::from_secs_f64(secs));
                rows.push(st);
            }
            let label = format!("rust cycle2 {bn}");
            let (st, best_path) = run_method(&name, &g, hold, &label, &m_pipeline(params), Duration::from_secs_f64(secs));
            if bn == "Rapide" {
                let (a, b) = checked_cost(&g, &best_path, "meilleur Rapide cycle 2");
                rapide_paths.insert(name.clone(), json!({"graph": name, "ssa_path": best_path, "log10_flops": a, "log2_width": b}));
            }
            rows.push(st);
        }
        if let Some(&(_, a, b)) = CYCLE1_REF.iter().find(|r| r.0 == name) {
            rows.push(Stat { graph: name.clone(), holdout: hold, label: "rust cycle 1 Rapide (log)".into(), l10_med: a, l10_best: a,
                l2_med: b, l2_best: b, ms_med: 1000.0, draws_per_s: None, stage1_l10: None });
        }
        if let Some(v) = &refs {
            let list = |key: &str| v[key].as_array().cloned().unwrap_or_default();
            for (mode, lab) in [("rapide", "cotengra Rapide"), ("lourd", "cotengra Lourd")] {
                if rapide_only && mode == "lourd" {
                    continue;
                }
                let rs: Vec<_> = list("budget").into_iter()
                    .filter(|r| r["graph"].as_str() == Some(&name) && r["mode"].as_str() == Some(mode)).collect();
                if rs.is_empty() {
                    continue;
                }
                let f = |k: &str| rs.iter().map(|r| r[k].as_f64().unwrap()).collect::<Vec<f64>>();
                let (l10, l2, ms) = (f("log10_flops"), f("log2_size"), f("time_ms"));
                for r in &rs {
                    checks.push(recheck(&g, &format!("{name} / {lab} graine {}", r["seed"]), r));
                }
                rows.push(Stat { graph: name.clone(), holdout: hold, label: lab.into(),
                    l10_med: median(&mut l10.clone()), l10_best: fmin(&l10), l2_med: median(&mut l2.clone()),
                    l2_best: fmin(&l2), ms_med: median(&mut ms.clone()), draws_per_s: None, stage1_l10: None });
            }
            for r in list("results").into_iter().filter(|r| r["graph"].as_str() == Some(&name)) {
                let lab = if r["label"].as_str().unwrap_or("").starts_with("cotengra hyper") { "cotengra pleine puissance" } else { "opt_einsum greedy" };
                if rapide_only && lab == "opt_einsum greedy" { continue; }
                let (a, b, t) = (r["log10_flops"].as_f64().unwrap(), r["log2_size"].as_f64().unwrap(), r["time_ms"].as_f64().unwrap());
                checks.push(recheck(&g, &format!("{name} / {lab}"), &r));
                rows.push(Stat { graph: name.clone(), holdout: hold, label: lab.into(), l10_med: a, l10_best: a,
                    l2_med: b, l2_best: b, ms_med: t, draws_per_s: None, stage1_l10: None });
            }
        }
        for r in &rows {
            print_stat(r);
        }
        println!();
        stats.extend(rows);
    }
    // moyennes de log10(flops) par méthode, entraînement et holdout séparés
    println!("Moyennes de log10(flops) par méthode (médiane des graines ; entre parenthèses, meilleur des graines)");
    let mut labels: Vec<String> = Vec::new();
    for s in &stats {
        if !labels.contains(&s.label) {
            labels.push(s.label.clone());
        }
    }
    println!("{:<30} {:>30} {:>30}", "méthode", "entraînement (6)", "holdout (3)");
    for l in &labels {
        let fm = |h: bool| {
            let v: Vec<&Stat> = stats.iter().filter(|s| &s.label == l && s.holdout == h).collect();
            if v.is_empty() { "-".to_string() } else {
                let n = v.len() as f64;
                format!("{:.3} ({:.3}) l2 {:.2} n={}", v.iter().map(|s| s.l10_med).sum::<f64>() / n, v.iter().map(|s| s.l10_best).sum::<f64>() / n, v.iter().map(|s| s.l2_med).sum::<f64>() / n, v.len())
            }
        };
        println!("{:<30} {:>30} {:>30}", l, fm(false), fm(true));
    }
    println!("\nGain par étape du pipeline cycle 2 (log10 flops, médiane des 5 graines) : glouton seul sur frac*budget, puis après reconfiguration");
    for s in stats.iter().filter(|s| s.stage1_l10.is_some()) {
        println!("  {:<12} {:<20} glouton seul {:.3} -> final {:.3} (gain {:+.3})", s.graph, s.label, s.stage1_l10.unwrap(), s.l10_med, s.l10_med - s.stage1_l10.unwrap());
    }
    let _ = &debit;
    verdict(&stats, "rust cycle2 Rapide", "rust cycle 1 Rapide (log)");
    if stats.iter().any(|s| s.label == "rust randgreedy Rapide") {
        println!("\n(information : même verdict contre le rejeu du cycle 1 dans cette session)");
        verdict(&stats, "rust cycle2 Rapide", "rust randgreedy Rapide");
    }
    if !checks.is_empty() {
        let bad: Vec<&String> = checks.iter().filter(|c| !c.ends_with("OK")).collect();
        println!("\nRecalcul par Rust (vérificateur + coût) des arbres cotengra : {} arbres, {} divergents", checks.len(), bad.len());
        for b in bad {
            println!("  {b}");
        }
    }
    if !train_only && !rapide_only {
        let _ = std::fs::write("bench/rust_paths/cycle2_rapide.json", serde_json::to_string(&rapide_paths).unwrap());
    }
}

/// Critère de record de PHASE2-REGLES.md, calculé : candidat = randgreedy Rapide (médiane des 5 graines),
/// référence = greedy min-flops de la phase 1, sur les 6 graphes d'entraînement.
fn verdict(stats: &[Stat], cand: &str, base: &str) {
    let get = |l: &str, hold: bool| -> Vec<&Stat> { stats.iter().filter(|s| s.label == l && s.holdout == hold).collect() };
    println!("\nVERDICT (calculé) : {cand} contre {base}, au budget Rapide, médiane des 5 graines");
    for hold in [false, true] {
        let (c, b) = (get(cand, hold), get(base, hold));
        if c.is_empty() || b.len() != c.len() {
            continue;
        }
        let n = c.len() as f64;
        let mean_delta = c.iter().zip(&b).map(|(x, y)| x.l10_med - y.l10_med).sum::<f64>() / n;
        let worst_l10 = c.iter().zip(&b).map(|(x, y)| x.l10_med - y.l10_med).fold(f64::NEG_INFINITY, f64::max);
        let worst_l2 = c.iter().zip(&b).map(|(x, y)| x.l2_med - y.l2_med).fold(f64::NEG_INFINITY, f64::max);
        let k1 = mean_delta <= -0.05;
        let k2 = worst_l10 <= 0.10;
        let k3 = worst_l2 <= 1.0;
        let nom = if hold { "holdout (information, ne règle rien)" } else { "ENTRAINEMENT" };
        println!("  {nom} ({} graphes)", c.len());
        println!("    1. variation moyenne de log10(flops) = {mean_delta:+.4} (exigé <= -0.05) : {}", if k1 { "OK" } else { "ECHEC" });
        println!("    2. pire recul d'un graphe en log10(flops) = {worst_l10:+.4} (exigé <= +0.10) : {}", if k2 { "OK" } else { "ECHEC" });
        println!("    3. pire recul de log2(RAM) = {worst_l2:+.3} bit (exigé <= +1) : {}", if k3 { "OK" } else { "ECHEC" });
        for (x, y) in c.iter().zip(&b) {
            println!("       {:<12} dlog10 {:+.3}  dlog2 {:+.2}", x.graph, x.l10_med - y.l10_med, x.l2_med - y.l2_med);
        }
        if !hold {
            println!("  => {}", if k1 && k2 && k3 { "RECORD BATTU" } else { "RECORD NON BATTU (cycle consigné comme échec ou neutre)" });
        } else {
            let tr_ok = {
                let (ct, bt) = (get(cand, false), get(base, false));
                !ct.is_empty() && ct.iter().zip(&bt).map(|(x, y)| x.l10_med - y.l10_med).sum::<f64>() / ct.len() as f64 <= -0.05
            };
            if tr_ok && mean_delta > 0.0 {
                println!("  => SIGNAL DE SUR-AJUSTEMENT : gain à l'entraînement, perte sur le holdout");
            } else {
                println!("  => pas de signal de sur-ajustement détecté par ce test (gain moyen holdout {mean_delta:+.4})");
            }
        }
    }
}

fn recheck(g: &Hypergraph, what: &str, r: &serde_json::Value) -> String {
    let path: Vec<(usize, usize)> = r["ssa_path"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize))
                .collect()
        })
        .unwrap_or_default();
    match Tree::from_ssa(g, &path).and_then(|t| t.verify(g).map(|_| t)) {
        Err(e) => format!("{what} : arbre cotengra REJETE par le vérificateur : {e}"),
        Ok(t) => {
            let c = cost(g, &t);
            let (l10, l2) = (r["log10_flops"].as_f64().unwrap(), r["log2_size"].as_f64().unwrap());
            let ok = (c.log10_flops - l10).abs() < 1e-6 && (c.log2_width - l2).abs() < 1e-6;
            format!("{what} : rust {:.4} {:.3} contre cotengra {:.4} {:.3} : {}", c.log10_flops, c.log2_width, l10, l2, if ok { "OK" } else { "DIFFERENT" })
        }
    }
}
