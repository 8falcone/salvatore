//! salvatore : optimiseur de chemin de contraction de réseaux de tenseurs.
//!
//! Point d'entrée public : [`optimize`] (et [`path_cost`] pour recalculer le coût d'un chemin).
//! Les autres modules sont exposés pour le binaire et le banc ; leur API n'est pas stabilisée.
#![allow(dead_code)]

#[doc(hidden)]
pub mod anneal;
#[doc(hidden)]
pub mod bench;
pub mod cost;
#[doc(hidden)]
pub mod dense;
#[doc(hidden)]
pub mod dp;
#[doc(hidden)]
pub mod generators;
pub mod graph;
#[doc(hidden)]
pub mod optimizer;
#[doc(hidden)]
pub mod partition;
pub mod pipeline;
#[doc(hidden)]
pub mod prof;
#[doc(hidden)]
pub mod profile;
#[doc(hidden)]
pub mod randgreedy;
#[doc(hidden)]
pub mod reconf;
pub mod tree;
#[cfg(test)]
mod tests;

pub use cost::Cost;
pub use graph::Hypergraph;

use std::time::Duration;

/// Résultat de [`optimize`] : chemin SSA vérifié et ses coûts recalculés sur l'arbre.
#[derive(Clone, Debug)]
pub struct Solution {
    /// Chemin au format SSA (cotengra) : les entrées sont 0..n, chaque contraction crée l'id suivant.
    pub path: Vec<(usize, usize)>,
    /// Somme sur les contractions du produit des dimensions de l'union des indices des deux enfants.
    pub flops: f64,
    pub log10_flops: f64,
    /// log2 de la plus grande taille d'un intermédiaire (racine comprise, entrées exclues).
    pub log2_width: f64,
    /// Temps réel passé dans l'optimiseur.
    pub elapsed: Duration,
}

/// Cherche un arbre de contraction de coût minimal en flops, en `budget` de temps réel.
/// `max_width` (log2 d'un nombre d'éléments) plafonne la taille des intermédiaires ; si aucun arbre
/// trouvé ne tient sous le plafond, l'arbre rendu peut le dépasser (comparer `log2_width`).
/// Un réseau d'un seul tenseur rend un chemin vide.
pub fn optimize(g: &Hypergraph, budget: Duration, seed: u64, max_width: Option<f64>) -> Result<Solution, String> {
    g.validate()?;
    let g = &g.without_dangling();
    if g.n_tensors() == 0 {
        return Err("réseau vide".into());
    }
    if g.n_tensors() == 1 {
        return Ok(Solution { path: vec![], flops: 0.0, log10_flops: f64::NEG_INFINITY, log2_width: f64::NEG_INFINITY, elapsed: Duration::ZERO });
    }
    let p = pipeline::Params { max_width, ..pipeline::DEFAULT };
    let r = pipeline::pipeline(g, budget, seed, &p);
    // le pipeline consigne un diagnostic par appel pour le banc ; on retire le sien pour ne pas accumuler
    pipeline::DIAGS.lock().map(|mut d| d.pop()).ok();
    let c = path_cost(g, &r.path)?;
    Ok(Solution { path: r.path, flops: c.flops, log10_flops: c.log10_flops, log2_width: c.log2_width, elapsed: r.elapsed })
}

/// Vérifie un chemin SSA complet et rend son coût (même convention que `cotengra.ContractionTree` :
/// les indices portés par un seul tenseur et fermés sont sommés avant, sans coût).
pub fn path_cost(g: &Hypergraph, path: &[(usize, usize)]) -> Result<Cost, String> {
    g.validate()?;
    let g = &g.without_dangling();
    let t = tree::Tree::from_ssa(g, path)?;
    t.verify(g)?;
    Ok(cost::cost(g, &t))
}
