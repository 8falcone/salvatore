#![allow(dead_code)]
mod anneal;
mod bench;
mod dp;
mod randgreedy;
mod reconf;
mod partition;
mod prof;
mod profile;
mod pipeline;
mod cost;
mod dense;
mod generators;
mod graph;
mod optimizer;
mod tree;
#[cfg(test)]
mod tests;

use std::path::Path;

fn export(dir: &str) {
    let d = Path::new(dir);
    std::fs::create_dir_all(d).unwrap();
    let pdir = d.parent().unwrap_or(Path::new(".")).join("rust_paths");
    std::fs::create_dir_all(&pdir).unwrap();
    for (name, g, _) in generators::all_graphs() {
        std::fs::write(d.join(format!("{name}.json")), g.to_json_string()).unwrap();
        let path = optimizer::greedy_ssa(&g);
        let t = tree::Tree::from_ssa(&g, &path).unwrap();
        t.verify(&g).unwrap();
        let c = cost::cost(&g, &t);
        let j = serde_json::json!({
            "graph": name, "ssa_path": path,
            "log10_flops": c.log10_flops, "log2_width": c.log2_width,
            "log2_width_with_inputs": c.log2_width_with_inputs, "flops": c.flops,
        });
        std::fs::write(pdir.join(format!("{name}.json")), serde_json::to_string_pretty(&j).unwrap()).unwrap();
        println!("exporté {name} ({} tenseurs, {} indices)", g.n_tensors(), g.n_indices());
    }
}

/// `solve graphe.json [--budget secondes] [--seed n] [--max-width log2]` : écrit le chemin SSA et ses coûts en JSON.
/// Sans `--max-width`, plafond par défaut documenté dans `pipeline.rs` (largeur des meilleurs squelettes).
fn solve(args: &[String]) {
    let file = args.first().expect("fichier de graphe JSON attendu");
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<f64>().ok());
    let g = graph::Hypergraph::from_json_str(&std::fs::read_to_string(file).expect("lecture du graphe")).expect("graphe invalide");
    let p = pipeline::Params { max_width: opt("--max-width"), ..pipeline::DEFAULT };
    let r = pipeline::pipeline(&g, std::time::Duration::from_secs_f64(opt("--budget").unwrap_or(1.0)), opt("--seed").unwrap_or(0.0) as u64, &p);
    let t = tree::Tree::from_ssa(&g, &r.path).unwrap();
    t.verify(&g).expect("arbre rejeté");
    let c = cost::cost(&g, &t);
    println!("{}", serde_json::json!({"ssa_path": r.path, "log10_flops": c.log10_flops, "log2_width": c.log2_width, "elapsed_ms": r.elapsed.as_secs_f64() * 1e3}));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("export") => export(args.get(2).map(|s| s.as_str()).unwrap_or("bench/graphs")),
        Some("bench") => bench::run_bench(&args[2..]),
        Some("solve") => solve(&args[2..]),
        Some("profile") => profile::run_profile(&args[2..]),
        Some("micro") => profile::run_micro(&args[2..]),
        Some("golden") => profile::run_golden(),
        _ => eprintln!("usage : tensor-opt export <dossier> | bench [--rapide] [--train] ... | solve <graphe.json> [--budget S] [--seed N] [--max-width W]"),
    }
}
