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

/// (cycle 3 : médianes Rapide du CYCLE 2, bench/bench_output_cycle2.txt, fixées avant le cycle 3.) Anciennement : médianes Rapide du cycle 1, recopiées de RESEARCH_LOG.md (référence du record, fixée avant le cycle 2) :
/// (graphe, log10(flops), log2(RAM)).
const CYCLE1_REF: [(&str, f64, f64); 9] = [
    ("qaoa40_p2", 7.613, 19.0), ("qaoa60_p2", 9.412, 24.0), ("syc5x5_d12", 9.240, 23.0),
    ("syc6x6_d12", 11.912, 32.0), ("chem1", 9.060, 23.17), ("chem2", 12.815, 31.17),
    ("qaoa50_hold", 9.034, 23.0), ("syc5x6_hold", 10.098, 26.0), ("chem_hold", 9.694, 23.75),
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
        part: opt("--part").map(|x| x != 0.0).unwrap_or(DEFAULT.part),
        cap_mode: opt("--capmode").map(|x| x as u8).unwrap_or(DEFAULT.cap_mode),
    };
    let params_c2 = Params { part: false, ..params };
    let mut diag_all: Vec<(String, String, bool, Vec<crate::pipeline::Diag>)> = Vec::new();
    println!("paramètres du pipeline cycle 3 : {params:?}");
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
        if let Some(i) = args.iter().position(|a| a == "--only") {
            if args.get(i + 1).map(|s| s.as_str()) != Some(name.as_str()) {
                continue;
            }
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
            let label = format!("rust cycle3 {bn}");
            crate::pipeline::DIAGS.lock().unwrap().clear();
            let (st, best_path) = run_method(&name, &g, hold, &label, &m_pipeline(params), Duration::from_secs_f64(secs));
            diag_all.push((name.clone(), label.clone(), hold, std::mem::take(&mut *crate::pipeline::DIAGS.lock().unwrap())));
            if bn == "Rapide" {
                let (a, b) = checked_cost(&g, &best_path, "meilleur Rapide cycle 3");
                rapide_paths.insert(name.clone(), json!({"graph": name, "ssa_path": best_path, "log10_flops": a, "log2_width": b}));
            }
            rows.push(st);
            if bn == "Rapide" {
                let label = "rust cycle2 Rapide (rejeu)".to_string();
                let (st, _) = run_method(&name, &g, hold, &label, &m_pipeline(params_c2), Duration::from_secs_f64(secs));
                let ds = std::mem::take(&mut *crate::pipeline::DIAGS.lock().unwrap());
                diag_all.push((name.clone(), label, hold, ds));
                rows.push(st);
            }
        }
        if let Some(&(_, a, b)) = CYCLE1_REF.iter().find(|r| r.0 == name) {
            rows.push(Stat { graph: name.clone(), holdout: hold, label: "rust cycle 2 Rapide (log)".into(), l10_med: a, l10_best: a,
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
    verdict(&stats, "rust cycle3 Rapide", "rust cycle 2 Rapide (log)");
    if stats.iter().any(|s| s.label == "rust cycle2 Rapide (rejeu)") {
        println!("\n(information : même verdict contre le rejeu du cycle 2 dans cette session)");
        verdict(&stats, "rust cycle3 Rapide", "rust cycle2 Rapide (rejeu)");
    }
    println!("\nDIAGNOSTIC du pipeline (par graphe et budget, sur 5 graines) : part des meilleurs arbres finaux issus de la partition, squelette seul, largeur, sous-arbres ignorés (> 128 indices) sur essais de nœud");
    let mut tot: std::collections::BTreeMap<String, (usize, usize, usize, u64, u64)> = Default::default();
    for (name, label, hold, ds) in &diag_all {
        if ds.is_empty() { continue; }
        let n = ds.len();
        let fp = ds.iter().filter(|d| d.final_from_part).count();
        let bp = ds.iter().filter(|d| d.best_skel_part).count();
        let sk: u64 = ds.iter().map(|d| d.skipped_128).sum();
        let tr: u64 = ds.iter().map(|d| d.tried_nodes).sum();
        let med = |f: &dyn Fn(&crate::pipeline::Diag) -> f64| median(&mut ds.iter().map(f).collect::<Vec<f64>>());
        println!("  {:<12} {:<28} final-partition {fp}/{n}  squelette-partition {bp}/{n}  skel l10 glouton {:.3} partition {:.3}  largeur0 {:.2} -> finale {:.2}  nb squelettes g {:.0} p {:.0}  ignores128 {sk}/{tr} essais",
            if *hold { format!("{name}*") } else { name.clone() }, label, med(&|d| d.skel_greedy_l10), med(&|d| d.skel_part_l10), med(&|d| d.width0), med(&|d| d.final_width), med(&|d| d.n_skel_greedy as f64), med(&|d| d.n_skel_part as f64));
        if args.iter().any(|a| a == "--diag-seeds") {
            for (i, d) in ds.iter().enumerate() {
                println!("      graine {i} : largeur0 {:.2} finale {:.2} final l10 {:.3} final-partition {} skel l10 g {:.3} p {:.3} ignores128 {}/{}", d.width0, d.final_width, d.final_l10, d.final_from_part, d.skel_greedy_l10, d.skel_part_l10, d.skipped_128, d.tried_nodes);
            }
        }
        let e = tot.entry(format!("{label} {}", if *hold { "holdout" } else { "entrainement" })).or_default();
        e.0 += n; e.1 += fp; e.2 += bp; e.3 += sk; e.4 += tr;
    }
    for (k, (n, fp, bp, sk, tr)) in &tot {
        println!("  TOTAL {k} : meilleur arbre final issu de la partition {fp}/{n} ({:.0} %), glouton {}/{n} ; meilleur squelette issu de la partition {bp}/{n} ; sous-arbres ignorés pour > 128 indices : {sk} sur {tr} essais de nœud", 100.0 * *fp as f64 / *n as f64, n - fp);
    }
    if !checks.is_empty() {
        let bad: Vec<&String> = checks.iter().filter(|c| !c.ends_with("OK")).collect();
        println!("\nRecalcul par Rust (vérificateur + coût) des arbres cotengra : {} arbres, {} divergents", checks.len(), bad.len());
        for b in bad {
            println!("  {b}");
        }
    }
    if args.iter().any(|a| a == "--write-paths") {
        let _ = std::fs::write("bench/rust_paths/cycle3_rapide.json", serde_json::to_string(&rapide_paths).unwrap());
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
