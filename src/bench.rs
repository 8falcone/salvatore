//! Banc : tableau greedy Rust (+ lignes cotengra si `bench/cotengra_ref.json` existe).

use crate::cost::cost;
use crate::generators::bench_graphs;
use crate::graph::Hypergraph;
use crate::optimizer::greedy_ssa;
use crate::tree::Tree;
use std::time::Instant;

pub struct Row {
    pub graph: String,
    pub n_t: usize,
    pub n_i: usize,
    pub method: String,
    pub l10: f64,
    pub l2: f64,
    pub ms: f64,
}

fn print_row(r: &Row) {
    println!(
        "{:<12} {:>7} {:>8}  {:<26} {:>12.3} {:>10.2} {:>12.2}",
        r.graph, r.n_t, r.n_i, r.method, r.l10, r.l2, r.ms
    );
}

pub fn run_bench() {
    println!(
        "{:<12} {:>7} {:>8}  {:<26} {:>12} {:>10} {:>12}",
        "graphe", "tenseurs", "indices", "méthode", "log10(flops)", "log2(RAM)", "temps (ms)"
    );
    let refs: Option<serde_json::Value> = std::fs::read_to_string("bench/cotengra_ref.json")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let mut checks: Vec<String> = Vec::new();
    for (name, g) in bench_graphs() {
        let t0 = Instant::now();
        let path = greedy_ssa(&g);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let tree = Tree::from_ssa(&g, &path).expect("arbre greedy");
        tree.verify(&g).unwrap_or_else(|e| panic!("arbre greedy rejeté sur {name} : {e}"));
        let c = cost(&g, &tree);
        print_row(&Row {
            graph: name.clone(),
            n_t: g.n_tensors(),
            n_i: g.n_indices(),
            method: "rust greedy min-flops".into(),
            l10: c.log10_flops,
            l2: c.log2_width,
            ms,
        });
        if let Some(v) = &refs {
            for r in v["results"].as_array().into_iter().flatten() {
                if r["graph"].as_str() != Some(&name) {
                    continue;
                }
                let row = Row {
                    graph: name.clone(),
                    n_t: g.n_tensors(),
                    n_i: g.n_indices(),
                    method: r["label"].as_str().unwrap_or("cotengra").to_string(),
                    l10: r["log10_flops"].as_f64().unwrap_or(f64::NAN),
                    l2: r["log2_size"].as_f64().unwrap_or(f64::NAN),
                    ms: r["time_ms"].as_f64().unwrap_or(f64::NAN),
                };
                print_row(&row);
                checks.push(recheck(&g, &row, r));
            }
        }
    }
    if !checks.is_empty() {
        println!("\nRecalcul par Rust (vérificateur + coût) de chaque arbre cotengra :");
        for c in checks {
            println!("  {c}");
        }
    }
}

fn recheck(g: &Hypergraph, row: &Row, r: &serde_json::Value) -> String {
    let path: Vec<(usize, usize)> = r["ssa_path"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize))
                .collect()
        })
        .unwrap_or_default();
    match Tree::from_ssa(g, &path).and_then(|t| t.verify(g).map(|_| t)) {
        Err(e) => format!("{} / {} : arbre cotengra REJETE par le vérificateur : {e}", row.graph, row.method),
        Ok(t) => {
            let c = cost(g, &t);
            let ok = (c.log10_flops - row.l10).abs() < 1e-6 && (c.log2_width - row.l2).abs() < 1e-6;
            format!(
                "{} / {} : rust log10={:.4} log2={:.3} contre cotengra {:.4} {:.3} : {}",
                row.graph, row.method, c.log10_flops, c.log2_width, row.l10, row.l2,
                if ok { "OK" } else { "DIFFERENT" }
            )
        }
    }
}
