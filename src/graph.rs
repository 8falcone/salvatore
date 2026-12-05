//! Hypergraphe de réseau de tenseurs, sérialisation JSON au format einsum de cotengra.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Réseau de tenseurs : un tenseur = liste d'indices (ids denses), un indice
/// peut toucher 1, 2 ou plus de 2 tenseurs (hyperarête). `output` = indices ouverts.
#[derive(Clone, Debug, PartialEq)]
pub struct Hypergraph {
    pub labels: Vec<String>,
    pub dims: Vec<usize>,
    pub inputs: Vec<Vec<usize>>,
    pub output: Vec<usize>,
}

/// Format JSON : identique à `cotengra.einsum` (inputs, output, size_dict).
#[derive(Serialize, Deserialize, Debug)]
pub struct GraphJson {
    pub inputs: Vec<Vec<String>>,
    pub output: Vec<String>,
    pub size_dict: BTreeMap<String, usize>,
}

impl Hypergraph {
    /// Construit et valide : ids dans la plage, pas d'indice répété dans un tenseur,
    /// chaque indice utilisé au moins une fois, indices ouverts présents dans un tenseur.
    pub fn new(
        labels: Vec<String>,
        dims: Vec<usize>,
        inputs: Vec<Vec<usize>>,
        output: Vec<usize>,
    ) -> Result<Self, String> {
        let g = Hypergraph { labels, dims, inputs, output };
        g.validate()?;
        Ok(g)
    }

    pub fn n_tensors(&self) -> usize {
        self.inputs.len()
    }
    pub fn n_indices(&self) -> usize {
        self.dims.len()
    }

    /// Nombre de tenseurs portant chaque indice.
    pub fn counts(&self) -> Vec<usize> {
        let mut c = vec![0usize; self.dims.len()];
        for t in &self.inputs {
            for &i in t {
                c[i] += 1;
            }
        }
        c
    }

    pub fn validate(&self) -> Result<(), String> {
        let ni = self.dims.len();
        if self.labels.len() != ni {
            return Err("labels et dims de longueurs différentes".into());
        }
        if self.dims.contains(&0) {
            return Err("dimension nulle".into());
        }
        for (k, t) in self.inputs.iter().enumerate() {
            let mut s = t.clone();
            s.sort_unstable();
            if s.windows(2).any(|w| w[0] == w[1]) {
                return Err(format!("indice répété dans le tenseur {k}"));
            }
            if t.iter().any(|&i| i >= ni) {
                return Err(format!("indice hors plage dans le tenseur {k}"));
            }
        }
        let c = self.counts();
        if let Some(i) = c.iter().position(|&x| x == 0) {
            return Err(format!("indice orphelin {}", self.labels[i]));
        }
        let mut o = self.output.clone();
        o.sort_unstable();
        if o.windows(2).any(|w| w[0] == w[1]) || o.iter().any(|&i| i >= ni) {
            return Err("sortie invalide".into());
        }
        Ok(())
    }

    /// Retire les indices « pendants » : portés par un seul tenseur et absents de la sortie. Ils sont
    /// sommés dans leur tenseur avant toute contraction, sans coût de contraction (convention de
    /// cotengra). Un chemin SSA du réseau réduit vaut pour le réseau d'origine (mêmes tenseurs).
    pub fn without_dangling(&self) -> Hypergraph {
        let c = self.counts();
        let mut keep = vec![true; self.dims.len()];
        let mut is_open = vec![false; self.dims.len()];
        for &o in &self.output {
            is_open[o] = true;
        }
        for i in 0..self.dims.len() {
            keep[i] = is_open[i] || c[i] > 1;
        }
        if keep.iter().all(|&k| k) {
            return self.clone();
        }
        let mut new_id = vec![usize::MAX; self.dims.len()];
        let (mut labels, mut dims) = (Vec::new(), Vec::new());
        for i in (0..self.dims.len()).filter(|&i| keep[i]) {
            new_id[i] = labels.len();
            labels.push(self.labels[i].clone());
            dims.push(self.dims[i]);
        }
        let inputs = self.inputs.iter().map(|t| t.iter().filter(|&&i| keep[i]).map(|&i| new_id[i]).collect()).collect();
        let output = self.output.iter().map(|&i| new_id[i]).collect();
        Hypergraph { labels, dims, inputs, output }
    }

    pub fn to_json(&self) -> GraphJson {
        let name = |i: &usize| self.labels[*i].clone();
        GraphJson {
            inputs: self.inputs.iter().map(|t| t.iter().map(name).collect()).collect(),
            output: self.output.iter().map(name).collect(),
            size_dict: self
                .labels
                .iter()
                .cloned()
                .zip(self.dims.iter().cloned())
                .collect(),
        }
    }

    pub fn from_json(j: &GraphJson) -> Result<Self, String> {
        let mut id: BTreeMap<String, usize> = BTreeMap::new();
        let mut labels = Vec::new();
        let mut dims = Vec::new();
        let mut get = |l: &String| -> Result<usize, String> {
            if let Some(&i) = id.get(l) {
                return Ok(i);
            }
            let d = *j
                .size_dict
                .get(l)
                .ok_or_else(|| format!("indice {l} absent de size_dict"))?;
            id.insert(l.clone(), labels.len());
            labels.push(l.clone());
            dims.push(d);
            Ok(labels.len() - 1)
        };
        let mut inputs = Vec::new();
        for t in &j.inputs {
            inputs.push(t.iter().map(&mut get).collect::<Result<Vec<_>, _>>()?);
        }
        let output = j.output.iter().map(&mut get).collect::<Result<Vec<_>, _>>()?;
        Hypergraph::new(labels, dims, inputs, output)
    }

    pub fn to_json_string(&self) -> String {
        serde_json::to_string(&self.to_json()).unwrap()
    }
    pub fn from_json_str(s: &str) -> Result<Self, String> {
        let j: GraphJson = serde_json::from_str(s).map_err(|e| e.to_string())?;
        Self::from_json(&j)
    }
}
