//! Arbre de contraction binaire et vérificateur strict.

use crate::graph::Hypergraph;

#[derive(Clone, Debug)]
pub struct Node {
    pub left: Option<usize>,
    pub right: Option<usize>,
    /// Some(k) si feuille = tenseur d'entrée k.
    pub leaf: Option<usize>,
    /// Indices portés par le nœud (triés), tels que déclarés par le constructeur.
    pub inds: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Tree {
    pub nodes: Vec<Node>,
    pub root: usize,
}

fn union_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut v = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && a[i] < b[j]) {
            v.push(a[i]);
            i += 1;
        } else if i == a.len() || b[j] < a[i] {
            v.push(b[j]);
            j += 1;
        } else {
            v.push(a[i]);
            i += 1;
            j += 1;
        }
    }
    v
}

/// Produit des dimensions de l'union de deux listes triées d'indices, sans allocation (même ordre de
/// multiplication que `Tree::child_union` suivi d'un produit).
pub fn union_prod(dimf: &[f64], a: &[usize], b: &[usize]) -> f64 {
    let (mut i, mut j) = (0, 0);
    let mut p = 1.0f64;
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && a[i] < b[j]) {
            p *= dimf[a[i]];
            i += 1;
        } else if i == a.len() || b[j] < a[i] {
            p *= dimf[b[j]];
            j += 1;
        } else {
            p *= dimf[a[i]];
            i += 1;
            j += 1;
        }
    }
    p
}

impl Tree {
    /// Construit l'arbre depuis un chemin SSA : les feuilles sont 0..n, la k-ième
    /// contraction crée l'id n+k. Le chemin doit consommer tous les tenseurs.
    pub fn from_ssa(g: &Hypergraph, path: &[(usize, usize)]) -> Result<Tree, String> {
        let n = g.n_tensors();
        if n == 0 || path.len() != n - 1 {
            return Err(format!("chemin de {} pas pour {n} tenseurs", path.len()));
        }
        let total = g.counts();
        let mut is_open = vec![false; g.n_indices()];
        for &o in &g.output {
            is_open[o] = true;
        }
        let mut nodes: Vec<Node> = Vec::with_capacity(2 * n - 1);
        // comptes par sous-arbre (paires (indice, nb de feuilles le portant)), triés
        let mut cnt: Vec<Vec<(usize, usize)>> = Vec::with_capacity(2 * n - 1);
        for (k, t) in g.inputs.iter().enumerate() {
            // indices pendants (un seul tenseur, fermés) sommés dans la feuille, comme `verify` et cotengra
            let mut s: Vec<usize> = t.iter().cloned().filter(|&i| is_open[i] || total[i] > 1).collect();
            s.sort_unstable();
            cnt.push(s.iter().map(|&i| (i, 1)).collect());
            nodes.push(Node { left: None, right: None, leaf: Some(k), inds: s });
        }
        let mut used = vec![false; 2 * n - 1];
        for &(a, b) in path {
            let id = nodes.len();
            if a >= id || b >= id || a == b || used[a] || used[b] {
                return Err(format!("contraction ({a},{b}) invalide à l'étape {id}"));
            }
            used[a] = true;
            used[b] = true;
            let (ca, cb) = (&cnt[a], &cnt[b]);
            let mut m: Vec<(usize, usize)> = Vec::with_capacity(ca.len() + cb.len());
            let (mut i, mut j) = (0, 0);
            while i < ca.len() || j < cb.len() {
                if j == cb.len() || (i < ca.len() && ca[i].0 < cb[j].0) {
                    m.push(ca[i]);
                    i += 1;
                } else if i == ca.len() || cb[j].0 < ca[i].0 {
                    m.push(cb[j]);
                    j += 1;
                } else {
                    m.push((ca[i].0, ca[i].1 + cb[j].1));
                    i += 1;
                    j += 1;
                }
            }
            let inds: Vec<usize> = m
                .iter()
                .filter(|&&(i, c)| is_open[i] || c < total[i])
                .map(|&(i, _)| i)
                .collect();
            nodes.push(Node { left: Some(a), right: Some(b), leaf: None, inds });
            cnt.push(m);
        }
        let root = nodes.len() - 1;
        Ok(Tree { nodes, root })
    }

    /// Chemin SSA (ordre postfixe, feuille k = id k).
    pub fn to_ssa(&self, n_leaves: usize) -> Vec<(usize, usize)> {
        let mut id = vec![usize::MAX; self.nodes.len()];
        let mut path = Vec::new();
        let mut stack = vec![(self.root, false)];
        while let Some((v, done)) = stack.pop() {
            let nd = &self.nodes[v];
            if let Some(k) = nd.leaf {
                id[v] = k;
            } else if done {
                path.push((id[nd.left.unwrap()], id[nd.right.unwrap()]));
                id[v] = n_leaves + path.len() - 1;
            } else {
                stack.push((v, true));
                stack.push((nd.right.unwrap(), false));
                stack.push((nd.left.unwrap(), false));
            }
        }
        path
    }

    /// Vérificateur strict, indépendant du constructeur (recalcule tout depuis les feuilles).
    pub fn verify(&self, g: &Hypergraph) -> Result<(), String> {
        let n = g.n_tensors();
        let m = self.nodes.len();
        if self.root >= m {
            return Err("racine hors plage".into());
        }
        let mut visited = vec![false; m];
        let mut leaf_seen = vec![0usize; n];
        let mut leaves_of: Vec<Vec<usize>> = vec![Vec::new(); m];
        // parcours itératif postfixe
        let mut stack = vec![(self.root, false)];
        while let Some((v, done)) = stack.pop() {
            let nd = &self.nodes[v];
            if !done {
                if visited[v] {
                    return Err(format!("nœud {v} atteint deux fois (cycle ou sous-arbre partagé)"));
                }
                visited[v] = true;
                match (nd.leaf, nd.left, nd.right) {
                    (Some(k), None, None) => {
                        if k >= n {
                            return Err(format!("feuille {k} hors plage"));
                        }
                        leaf_seen[k] += 1;
                        leaves_of[v] = vec![k];
                    }
                    (None, Some(l), Some(r)) => {
                        if l >= m || r >= m {
                            return Err(format!("enfant hors plage au nœud {v}"));
                        }
                        stack.push((v, true));
                        stack.push((r, false));
                        stack.push((l, false));
                    }
                    _ => return Err(format!("nœud {v} ni feuille ni binaire")),
                }
            } else {
                let (l, r) = (nd.left.unwrap(), nd.right.unwrap());
                let mut lv = leaves_of[l].clone();
                lv.extend_from_slice(&leaves_of[r]);
                leaves_of[v] = lv;
            }
        }
        if let Some(v) = visited.iter().position(|&x| !x) {
            return Err(format!("nœud orphelin {v} (plusieurs racines ou nœud non rattaché)"));
        }
        for (k, &c) in leaf_seen.iter().enumerate() {
            if c == 0 {
                return Err(format!("feuille {k} manquante"));
            }
            if c > 1 {
                return Err(format!("feuille {k} dupliquée ({c} fois)"));
            }
        }
        // indices : recalcul indépendant
        let total = g.counts();
        let mut is_open = vec![false; g.n_indices()];
        for &o in &g.output {
            is_open[o] = true;
        }
        let mut c = vec![0usize; g.n_indices()];
        for v in 0..m {
            let mut touched: Vec<usize> = Vec::new();
            for &k in &leaves_of[v] {
                for &i in &g.inputs[k] {
                    if c[i] == 0 {
                        touched.push(i);
                    }
                    c[i] += 1;
                }
            }
            touched.sort_unstable();
            let expect: Vec<usize> = touched
                .iter()
                .cloned()
                .filter(|&i| is_open[i] || c[i] < total[i])
                .collect();
            for &i in &touched {
                c[i] = 0;
            }
            if self.nodes[v].inds != expect {
                return Err(format!(
                    "indices du nœud {v} faux : déclaré {:?}, attendu {:?}",
                    self.nodes[v].inds, expect
                ));
            }
        }
        let mut o = g.output.clone();
        o.sort_unstable();
        if self.nodes[self.root].inds != o {
            return Err("la racine ne porte pas exactement les indices ouverts".into());
        }
        Ok(())
    }

    /// Union des indices des deux enfants d'un nœud interne.
    pub fn child_union(&self, v: usize) -> Vec<usize> {
        let nd = &self.nodes[v];
        union_sorted(&self.nodes[nd.left.unwrap()].inds, &self.nodes[nd.right.unwrap()].inds)
    }
}
