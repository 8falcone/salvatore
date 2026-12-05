//! Coût exact d'un arbre, convention `ContractionTree.contraction_cost()` de cotengra :
//! somme, sur chaque contraction, du produit des dimensions de l'UNION des indices
//! des deux enfants. Pic mémoire : log2 de la plus grande taille d'un intermédiaire.

use crate::graph::Hypergraph;
use crate::tree::Tree;

#[derive(Clone, Debug)]
pub struct Cost {
    pub flops: f64,
    pub log10_flops: f64,
    /// log2 de la plus grande taille parmi les nœuds internes (racine comprise), entrées exclues.
    pub log2_width: f64,
    /// Idem mais en comptant aussi les tenseurs d'entrée (feuilles).
    pub log2_width_with_inputs: f64,
}

pub fn log2_size(g: &Hypergraph, inds: &[usize]) -> f64 {
    inds.iter().map(|&i| (g.dims[i] as f64).log2()).sum()
}

pub fn cost(g: &Hypergraph, t: &Tree) -> Cost {
    let mut flops = 0.0f64;
    let mut w = f64::NEG_INFINITY;
    let mut w_in = f64::NEG_INFINITY;
    for (v, nd) in t.nodes.iter().enumerate() {
        let s = log2_size(g, &nd.inds);
        w_in = w_in.max(s);
        if nd.leaf.is_none() {
            w = w.max(s);
            let u = t.child_union(v);
            flops += u.iter().map(|&i| g.dims[i] as f64).product::<f64>();
        }
    }
    Cost { flops, log10_flops: flops.log10(), log2_width: w, log2_width_with_inputs: w_in }
}
