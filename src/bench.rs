//! Banc du cycle 4 : 11 graines, budgets Rapide (1 s) et Lourd (10 s), plafond de RAM = médiane log2 de
//! cotengra pleine puissance (lu dans `bench/cotengra_full_seeds.json` PAR LE BANC seulement, passé à
//! l'optimiseur comme `max_width`). Les références du cycle 2 rejoué (défaut et plafond cotengra) viennent de
//! fichiers JSON écrits par le binaire du cycle 2 (voir `bench/cycle2_rejeu.patch`).
//! Le banc calcule et imprime : verdict de record (sous-critère RAM réécrit), tableau d'objectif, monotonie.

use crate::cost::cost;
use crate::generators::all_graphs;
use crate::graph::Hypergraph;
use crate::pipeline::{pipeline, Params, DEFAULT};
use crate::tree::Tree;
use serde_json::json;
use std::collections::BTreeMap;
use std::time::Duration;

pub const NSEEDS: usize = 11;

fn median(v: &[f64]) -> f64 {
    let mut w = v.to_vec();
    w.sort_by(|a, b| a.total_cmp(b));
    let n = w.len();
    if n % 2 == 1 { w[n / 2] } else { 0.5 * (w[n / 2 - 1] + w[n / 2]) }
}

fn fmin(v: &[f64]) -> f64 {
    v.iter().cloned().fold(f64::INFINITY, f64::min)
}

#[derive(Clone)]
pub struct Row {
    pub graph: String,
    pub hold: bool,
    pub label: String,
    pub l10: Vec<f64>,
    pub l2: Vec<f64>,
    pub ms: Vec<f64>,
}

impl Row {
    fn med(&self) -> f64 { median(&self.l10) }
    fn best(&self) -> f64 { fmin(&self.l10) }
    fn l2med(&self) -> f64 { median(&self.l2) }
}

fn checked_cost(g: &Hypergraph, path: &[(usize, usize)], what: &str) -> (f64, f64) {
    let tree = Tree::from_ssa(g, path).unwrap_or_else(|e| panic!("{what} : chemin invalide : {e}"));
    tree.verify(g).unwrap_or_else(|e| panic!("{what} : arbre rejeté : {e}"));
    let c = cost(g, &tree);
    (c.log10_flops, c.log2_width)
}

/// Propreté CPU : aucun autre processus ne doit consommer de CPU avant un banc chronométré.
fn cpu_propre(force: bool) {
    let out = std::process::Command::new("ps").args(["-eo", "pid,pcpu,comm", "--sort=-pcpu"]).output().expect("ps");
    let txt = String::from_utf8_lossy(&out.stdout).to_string();
    let me = std::process::id().to_string();
    let mut conso: Vec<String> = Vec::new();
    for l in txt.lines().skip(1) {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() < 3 || f[0] == me || f[2] == "ps" || f[2] == "claude" {
            continue;
        }
        if f[1].parse::<f64>().unwrap_or(0.0) >= 3.0 {
            conso.push(l.trim().to_string());
        }
    }
    println!("PROPRETE CPU (ps -eo pid,pcpu,comm --sort=-pcpu, seuil 3 %, hors banc, ps et le processus claude de l agent, mesuré à 2,5 % instantané par top) : {}", if conso.is_empty() { "OK, aucun processus consommateur".to_string() } else { format!("{} processus consommateurs", conso.len()) });
    for l in txt.lines().take(4) {
        println!("    ps : {l}");
    }
    if !conso.is_empty() {
        for l in &conso { println!("    consommateur : {l}"); }
        if !force {
            eprintln!("banc refusé : CPU pas propre (--force pour passer outre)");
            std::process::exit(2);
        }
    }
}

type SeedRes = (Vec<(usize, usize)>, std::time::Duration);

fn run_label(name: &str, g: &Hypergraph, hold: bool, label: &str, budget: f64, nseeds: usize, p: &Params,
             best_paths: &mut serde_json::Map<String, serde_json::Value>) -> Row {
    let (mut l10, mut l2, mut ms) = (vec![], vec![], vec![]);
    let mut best: Option<(f64, f64, Vec<(usize, usize)>)> = None;
    for seed in 0..nseeds as u64 {
        let r = pipeline(g, Duration::from_secs_f64(budget), seed, p);
        let _: Option<SeedRes> = None;
        let (a, b) = checked_cost(g, &r.path, &format!("{label} sur {name}"));
        if let Some(w) = p.max_width {
            if b > w + 1e-9 {
                println!("    ATTENTION {label} sur {name} graine {seed} : largeur {b:.2} > plafond {w:.2} (repli documenté du plafond)");
            }
        }
        l10.push(a);
        l2.push(b);
        ms.push(r.elapsed.as_secs_f64() * 1e3);
        if best.as_ref().is_none_or(|x| a < x.0) {
            best = Some((a, b, r.path));
        }
    }
    let (a, b, path) = best.unwrap();
    best_paths.insert(name.to_string(), json!({"graph": name, "ssa_path": path, "log10_flops": a, "log2_width": b}));
    Row { graph: name.into(), hold, label: label.into(), l10, l2, ms }
}

fn load_ref(path: &str, label: &str, graphs: &[(String, bool)]) -> Vec<Row> {
    let Ok(s) = std::fs::read_to_string(path) else { return vec![] };
    let v: serde_json::Value = serde_json::from_str(&s).expect("json de référence");
    let f = |x: &serde_json::Value| x.as_array().map(|a| a.iter().map(|y| y.as_f64().unwrap()).collect::<Vec<f64>>()).unwrap_or_default();
    graphs.iter().filter(|(n, _)| v.get(n).is_some()).map(|(n, h)| Row {
        graph: n.clone(), hold: *h, label: label.into(), l10: f(&v[n]["l10"]), l2: f(&v[n]["l2"]), ms: f(&v[n]["ms"]),
    }).collect()
}

/// Charge un fichier `--write-seeds` (clés « graphe|étiquette »).
fn load_pipe(path: &str, label_in: &str, label_out: &str, graphs: &[(String, bool)]) -> Vec<Row> {
    let Ok(s) = std::fs::read_to_string(path) else { return vec![] };
    let v: serde_json::Value = serde_json::from_str(&s).expect("json de référence");
    let f = |x: &serde_json::Value| x.as_array().map(|a| a.iter().map(|y| y.as_f64().unwrap()).collect::<Vec<f64>>()).unwrap_or_default();
    graphs.iter().filter_map(|(n, h)| {
        let e = v.get(format!("{n}|{label_in}"))?;
        Some(Row { graph: n.clone(), hold: *h, label: label_out.into(), l10: f(&e["l10"]), l2: f(&e["l2"]), ms: f(&e["ms"]) })
    }).collect()
}

pub fn run_bench(args: &[String]) {
    let flag = |name: &str| args.iter().any(|a| a == name);
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<f64>().ok());
    let sopt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let nseeds = opt("--seeds").map(|x| x as usize).unwrap_or(NSEEDS);
    let params = Params {
        frac: opt("--frac").unwrap_or(DEFAULT.frac),
        ntop: opt("--ntop").map(|x| x as usize).unwrap_or(DEFAULT.ntop),
        k: opt("--k").map(|x| x as usize).unwrap_or(DEFAULT.k),
        max_width: None,
        part: opt("--part").map(|x| x != 0.0).unwrap_or(DEFAULT.part),
        t0: opt("--t0").unwrap_or(DEFAULT.t0),
        t1: opt("--t1").unwrap_or(DEFAULT.t1),
        sa_frac: opt("--sa").unwrap_or(DEFAULT.sa_frac),
        rounds: opt("--rounds").map(|x| x as usize).unwrap_or(DEFAULT.rounds),
        wave_len: opt("--wave").unwrap_or(DEFAULT.wave_len),
        cont: opt("--cont").map(|x| x as usize).unwrap_or(DEFAULT.cont),
    };
    println!("paramètres du pipeline cycle 5 (hors max_width, passé par graphe) : {params:?}, {nseeds} graines");
    cpu_propre(flag("--force"));
    let no_cap = flag("--no-cap");
    let cap_file = sopt("--cap-file").unwrap_or_else(|| "bench/cotengra_full_seeds.json".into());
    let cot: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cap_file).expect("fichier cotengra pleine puissance")).unwrap();
    let target = |n: &str| cot["graphs"][n]["median_log10_flops"].as_f64().unwrap();
    let capof = |n: &str| cot["graphs"][n]["median_log2_size"].as_f64().unwrap();
    let train_only = flag("--train");
    let rapide_only = flag("--rapide");
    let lourd_only = flag("--lourd");
    let mut rows: Vec<Row> = Vec::new();
    let mut gnames: Vec<(String, bool)> = Vec::new();
    let mut paths_r = serde_json::Map::new();
    let mut paths_l = serde_json::Map::new();
    let mut diag_all: Vec<(String, String, bool, Vec<crate::pipeline::Diag>)> = Vec::new();
    for (name, g, hold) in all_graphs() {
        if train_only && hold { continue; }
        if let Some(only) = sopt("--only") { if only != name { continue; } }
        gnames.push((name.clone(), hold));
        let cap = if let Some(c) = opt("--max-width") { Some(c) } else if no_cap { None } else { Some(capof(&name)) };
        let p = Params { max_width: cap, ..params };
        println!("[{name}] plafond max_width = {cap:?}, cible cotengra {:.3}", target(&name));
        for (bn, secs, paths) in [("Rapide", 1.0, &mut paths_r), ("Lourd", 10.0, &mut paths_l)] {
            if (bn == "Lourd" && rapide_only) || (bn == "Rapide" && lourd_only) { continue; }
            let label = format!("rust cycle5 {bn}");
            crate::pipeline::DIAGS.lock().unwrap().clear();
            let r = run_label(&name, &g, hold, &label, secs, nseeds, &p, paths);
            println!("  {label:<22} l10 méd {:.3} (best {:.3}) l2 méd {:.2}  temps méd {:.1} ms", r.med(), r.best(), r.l2med(), median(&r.ms));
            diag_all.push((name.clone(), label.clone(), hold, std::mem::take(&mut *crate::pipeline::DIAGS.lock().unwrap())));
            rows.push(r);
        }
    }
    let ref4 = sopt("--ref-c4").unwrap_or_else(|| "bench/cycle4_rejeu_session5.json".into());
    for bn in ["Rapide", "Lourd"] {
        rows.extend(load_pipe(&ref4, &format!("rust cycle4 {bn}"), &format!("cycle4 rejeu {bn}"), &gnames));
    }
    for (name, hold) in &gnames {
        rows.push(Row { graph: name.clone(), hold: *hold, label: "cotengra pleine puissance".into(), l10: vec![target(name)], l2: vec![capof(name)], ms: vec![] });
    }
    // ----- tableau par graphe -----
    println!("\nTABLEAU par graphe : médiane (meilleur) de log10(flops) sur {nseeds} graines, log2(RAM) médian");
    let labels: Vec<String> = ["cotengra pleine puissance", "cycle4 rejeu Rapide", "rust cycle5 Rapide", "cycle4 rejeu Lourd", "rust cycle5 Lourd"].iter().map(|s| s.to_string()).collect();
    print!("{:<14}", "graphe");
    for l in &labels { print!(" {:>34}", l); }
    println!();
    for (name, hold) in &gnames {
        print!("{:<14}", if *hold { format!("{name}*") } else { name.clone() });
        for l in &labels {
            match rows.iter().find(|r| &r.graph == name && &r.label == l) {
                Some(r) => print!(" {:>34}", format!("{:.3} ({:.3}) l2 {:.2}", r.med(), r.best(), r.l2med())),
                None => print!(" {:>34}", "-"),
            }
        }
        println!();
    }
    println!("\nMOYENNES de log10(flops) par méthode (médiane des graines, meilleur entre parenthèses, log2 RAM moyen)");
    println!("{:<34} {:>34} {:>34}", "méthode", "entraînement", "holdout");
    let _ = 0;
    for l in &labels {
        let fm = |h: bool| {
            let v: Vec<&Row> = rows.iter().filter(|r| &r.label == l && r.hold == h).collect();
            if v.is_empty() { "-".to_string() } else {
                let n = v.len() as f64;
                format!("{:.3} ({:.3}) l2 {:.2} n={}", v.iter().map(|r| r.med()).sum::<f64>() / n, v.iter().map(|r| r.best()).sum::<f64>() / n, v.iter().map(|r| r.l2med()).sum::<f64>() / n, v.len())
            }
        };
        println!("{:<34} {:>34} {:>34}", l, fm(false), fm(true));
    }
    // ----- verdict de record -----
    verdict(&rows, "rust cycle5 Rapide", "cycle4 rejeu Rapide", &|n| capof(n));
    println!("\n(le verdict suivant, au Lourd, est donné pour information : le critère officiel de record est au Rapide)");
    verdict(&rows, "rust cycle5 Lourd", "cycle4 rejeu Lourd", &|n| capof(n));
    // ----- tableau d'objectif -----
    println!("\nTABLEAU D'OBJECTIF : médiane Rust <= cible cotengra + 0,05 (circuits au Lourd, chimie au Rapide)");
    for hold in [false, true] {
        let (mut ok, mut tot) = (0, 0);
        println!("  {}", if hold { "HOLDOUT" } else { "ENTRAINEMENT" });
        for (name, h) in gnames.iter().filter(|(_, h)| *h == hold) {
            let _ = h;
            let chem = name.starts_with("chem");
            let lab = if chem { "rust cycle5 Rapide" } else { "rust cycle5 Lourd" };
            let Some(r) = rows.iter().find(|r| &r.graph == name && r.label == lab) else { continue };
            let gap = r.med() - target(name);
            let atteint = gap <= 0.05 + 1e-12;
            tot += 1;
            if atteint { ok += 1; }
            println!("    {:<14} {:<18} médiane {:.3} cible {:.3} écart {:+.3} : {}", name, lab, r.med(), target(name), gap, if atteint { "ATTEINT" } else { "NON ATTEINT" });
        }
        println!("    => {ok} atteints sur {tot}");
    }
    // ----- monotonie -----
    println!("\nMONOTONIE (règle de PHASE2-REGLES) : médiane Lourd <= médiane Rapide + 0,02, graphes d'entraînement");
    let mut mono_ok = 0; let mut mono_n = 0;
    for (name, hold) in &gnames {
        let (r, l) = (rows.iter().find(|r| &r.graph == name && r.label == "rust cycle5 Rapide"), rows.iter().find(|r| &r.graph == name && r.label == "rust cycle5 Lourd"));
        let (Some(r), Some(l)) = (r, l) else { continue };
        let d = l.med() - r.med();
        let ok = d <= 0.02 + 1e-12;
        if !hold { mono_n += 1; if ok { mono_ok += 1; } }
        println!("    {:<14}{} Rapide {:.3} Lourd {:.3} écart {:+.3} : {}", name, if *hold { "*" } else { " " }, r.med(), l.med(), d, if ok { "OK" } else { "ECHEC" });
    }
    if mono_n > 0 { println!("  => monotonie sur l'entraînement : {mono_ok}/{mono_n} OK : {}", if mono_ok == mono_n { "TENUE" } else { "NON TENUE" }); }
    // ----- diagnostics -----
    println!("\nDIAGNOSTIC (par graphe et budget, sur {nseeds} graines)");
    for (name, label, hold, ds) in &diag_all {
        if ds.is_empty() { continue; }
        let n = ds.len();
        let fp = ds.iter().filter(|d| d.final_from_part).count();
        let fb = ds.iter().filter(|d| d.fallback_cap).count();
        let sk: u64 = ds.iter().map(|d| d.skipped_128).sum();
        let tr: u64 = ds.iter().map(|d| d.tried_nodes).sum();
        let med = |f: &dyn Fn(&crate::pipeline::Diag) -> f64| median(&ds.iter().map(f).collect::<Vec<f64>>());
        let mut hist: BTreeMap<usize, usize> = BTreeMap::new();
        for d in ds { *hist.entry(d.best_wave).or_default() += 1; }
        println!("  {:<13} {:<18} vagues {} meilleur-de-vague {:?} origine-partition {fp}/{n} repli-plafond {fb}/{n} plafond {:.2} -> largeur finale méd {:.2}  skel l10 g {:.3} p {:.3}  squelettes g {:.0} p {:.0}  recuit coups {:.2e} acceptés {:.2e}  ignores128 {sk}/{tr}",
            if *hold { format!("{name}*") } else { name.clone() }, label, ds[0].waves, hist, med(&|d| d.width0), med(&|d| d.final_width), med(&|d| d.skel_greedy_l10), med(&|d| d.skel_part_l10), med(&|d| d.n_skel_greedy as f64), med(&|d| d.n_skel_part as f64), med(&|d| d.sa_moves as f64), med(&|d| d.sa_accepted as f64));
    }
    let tmax = rows.iter().filter(|r| r.label.starts_with("rust")).flat_map(|r| r.ms.iter().cloned()).fold(0.0, f64::max);
    println!("\nTemps réel max d'un appel Rust : {tmax:.1} ms");
    if let Some(f) = sopt("--write-seeds") {
        let mut m = serde_json::Map::new();
        for r in rows.iter().filter(|r| r.label.starts_with("rust")) {
            m.insert(format!("{}|{}", r.graph, r.label), json!({"l10": r.l10, "l2": r.l2, "ms": r.ms}));
        }
        std::fs::write(f, serde_json::to_string(&m).unwrap()).unwrap();
    }
    if flag("--write-paths") {
        if !paths_r.is_empty() { std::fs::write("bench/rust_paths/cycle5_rapide.json", serde_json::to_string(&paths_r).unwrap()).unwrap(); }
        if !paths_l.is_empty() { std::fs::write("bench/rust_paths/cycle5_lourd.json", serde_json::to_string(&paths_l).unwrap()).unwrap(); }
    }
}

/// Critère de record de PHASE2-REGLES.md, calculé. Sous-critère RAM réécrit (cycle 4) : pour chaque graphe
/// d'entraînement, log2(RAM) du candidat <= max(log2(RAM) de la référence + 1, max_width).
fn verdict(rows: &[Row], cand: &str, base: &str, cap: &dyn Fn(&str) -> f64) {
    let get = |l: &str, hold: bool| -> Vec<&Row> { rows.iter().filter(|r| r.label == l && r.hold == hold).collect() };
    println!("\nVERDICT DE RECORD (calculé) : {cand} contre {base}, médiane de {NSEEDS} graines");
    for hold in [false, true] {
        let (c, b) = (get(cand, hold), get(base, hold));
        if c.is_empty() || b.len() != c.len() { continue; }
        let n = c.len() as f64;
        let d10: Vec<f64> = c.iter().zip(&b).map(|(x, y)| x.med() - y.med()).collect();
        let mean = d10.iter().sum::<f64>() / n;
        let worst = d10.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ram_ok: Vec<bool> = c.iter().zip(&b).map(|(x, y)| x.l2med() <= (y.l2med() + 1.0).max(cap(&x.graph)) + 1e-9).collect();
        let (k1, k2, k3) = (mean <= -0.05, worst <= 0.10, ram_ok.iter().all(|&x| x));
        let k3_strict = c.iter().zip(&b).all(|(x, y)| x.l2med() <= y.l2med() + 1.0 + 1e-9);
        println!("  {} ({} graphes)", if hold { "holdout (information, ne règle rien)" } else { "ENTRAINEMENT" }, c.len());
        println!("    1. variation moyenne de log10(flops) = {mean:+.4} (exigé <= -0.05) : {}", if k1 { "OK" } else { "ECHEC" });
        println!("    2. pire recul d'un graphe = {worst:+.4} (exigé <= +0.10) : {}", if k2 { "OK" } else { "ECHEC" });
        println!("    3. RAM réécrite : log2 RAM <= max(RAM référence + 1, max_width) sur chaque graphe : {}", if k3 { "OK" } else { "ECHEC" });
        println!("    3 bis. RAM, règle d'origine sans réécriture : log2 RAM <= référence + 1 sur chaque graphe : {}", if k3_strict { "OK" } else { "ECHEC" });
        for (i, (x, y)) in c.iter().zip(&b).enumerate() {
            println!("       {:<14} dlog10 {:+.3}  l2 {:.2} contre référence {:.2}, borne {:.2} : {}", x.graph, d10[i], x.l2med(), y.l2med(), (y.l2med() + 1.0).max(cap(&x.graph)), if ram_ok[i] { "ok" } else { "DEPASSE" });
        }
        if !hold {
            println!("  => {}", if k1 && k2 && k3 { "RECORD BATTU" } else { "RECORD NON BATTU" });
        }
    }
}
