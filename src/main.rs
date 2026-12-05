#![allow(dead_code)]
mod bench;
mod dp;
mod randgreedy;
mod reconf;
mod partition;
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("export") => export(args.get(2).map(|s| s.as_str()).unwrap_or("bench/graphs")),
        Some("bench") => bench::run_bench(&args[2..]),
        _ => eprintln!("usage : tensor-opt export <dossier> | bench [--rapide] [--train]"),
    }
}
