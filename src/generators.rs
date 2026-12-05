//! Générateurs reproductibles (seed fixe) des six graphes de banc et de réseaux de test.

use crate::graph::Hypergraph;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[derive(Default)]
struct Builder {
    labels: Vec<String>,
    dims: Vec<usize>,
    inputs: Vec<Vec<usize>>,
    output: Vec<usize>,
}

impl Builder {
    fn index(&mut self, dim: usize) -> usize {
        self.labels.push(format!("i{}", self.dims.len()));
        self.dims.push(dim);
        self.dims.len() - 1
    }
    fn tensor(&mut self, inds: Vec<usize>) {
        self.inputs.push(inds);
    }
    fn finish(self) -> Hypergraph {
        Hypergraph::new(self.labels, self.dims, self.inputs, self.output).expect("graphe généré invalide")
    }
}

/// Circuit : fils de qubits, chaque porte crée de nouveaux indices de sortie.
struct Circuit {
    b: Builder,
    wire: Vec<usize>,
}

impl Circuit {
    /// États initiaux |0> (tenseurs de rang 1).
    fn new(nq: usize) -> Self {
        let mut b = Builder::default();
        let wire = (0..nq)
            .map(|_| {
                let i = b.index(2);
                b.tensor(vec![i]);
                i
            })
            .collect();
        Circuit { b, wire }
    }
    fn gate1(&mut self, q: usize) {
        let o = self.b.index(2);
        self.b.tensor(vec![self.wire[q], o]);
        self.wire[q] = o;
    }
    fn gate2(&mut self, p: usize, q: usize) {
        let (op, oq) = (self.b.index(2), self.b.index(2));
        self.b.tensor(vec![self.wire[p], self.wire[q], op, oq]);
        self.wire[p] = op;
        self.wire[q] = oq;
    }
    /// Projection finale <x| (rang 1), amplitude fermée.
    fn close(mut self) -> Hypergraph {
        for q in 0..self.wire.len() {
            let w = self.wire[q];
            self.b.tensor(vec![w]);
        }
        self.b.finish()
    }
}

/// Graphe 3-régulier simple aléatoire (modèle d'appariement avec reprise).
pub fn random_regular3(n: usize, seed: u64) -> Vec<(usize, usize)> {
    assert!(n.is_multiple_of(2) && n >= 4);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    loop {
        let mut stubs: Vec<usize> = (0..n).flat_map(|v| [v, v, v]).collect();
        stubs.shuffle(&mut rng);
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut ok = true;
        for c in stubs.chunks(2) {
            let (a, b) = (c[0].min(c[1]), c[0].max(c[1]));
            if a == b || edges.contains(&(a, b)) {
                ok = false;
                break;
            }
            edges.push((a, b));
        }
        if ok {
            edges.sort_unstable();
            return edges;
        }
    }
}

/// Amplitude <0..0| U |0..0> d'un QAOA de profondeur p sur un graphe 3-régulier :
/// H, puis p fois (RZZ par arête en rang 4, RX par qubit), puis projection.
pub fn qaoa(n: usize, p: usize, seed: u64) -> Hypergraph {
    let edges = random_regular3(n, seed);
    let mut c = Circuit::new(n);
    for q in 0..n {
        c.gate1(q); // H
    }
    for _ in 0..p {
        for &(a, b) in &edges {
            c.gate2(a, b); // RZZ
        }
        for q in 0..n {
            c.gate1(q); // RX
        }
    }
    c.close()
}

/// Circuit aléatoire 2D type Sycamore : par cycle, une porte 1 qubit sur chaque qubit,
/// puis des portes 2 qubits sur un des motifs A,B,C,D (séquence ABCDCDAB répétée).
pub fn sycamore(rows: usize, cols: usize, depth: usize) -> Hypergraph {
    let nq = rows * cols;
    let id = |r: usize, c: usize| r * cols + c;
    let mut circ = Circuit::new(nq);
    let seq = [0usize, 1, 2, 3, 2, 3, 0, 1];
    for cycle in 0..depth {
        for q in 0..nq {
            circ.gate1(q);
        }
        let pat = seq[cycle % 8];
        for r in 0..rows {
            for c in 0..cols {
                match pat {
                    0 | 1 if c + 1 < cols && c % 2 == pat => circ.gate2(id(r, c), id(r, c + 1)),
                    2 | 3 if r + 1 < rows && r % 2 == pat - 2 => circ.gate2(id(r, c), id(r + 1, c)),
                    _ => {}
                }
            }
        }
    }
    for q in 0..nq {
        circ.gate1(q);
    }
    circ.close()
}

/// Réseau synthétique « type chimie quantique » : n tenseurs de degré moyen élevé,
/// dimensions de liaison tirées dans `dim_choices`, `n_hyper` indices partagés par
/// 3 tenseurs, `n_open` indices ouverts (un par tenseur tiré au hasard).
pub fn chem_like(
    n: usize,
    avg_deg: usize,
    n_hyper: usize,
    n_open: usize,
    dim_choices: &[usize],
    seed: u64,
) -> Hypergraph {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut b = Builder::default();
    let mut ts: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 1..n {
        pairs.push((rng.gen_range(0..i), i));
    }
    let n_bonds = n * avg_deg / 2;
    while pairs.len() < n_bonds {
        let (x, y) = (rng.gen_range(0..n), rng.gen_range(0..n));
        let (x, y) = (x.min(y), x.max(y));
        if x != y && !pairs.contains(&(x, y)) {
            pairs.push((x, y));
        }
    }
    for (x, y) in pairs {
        let d = dim_choices[rng.gen_range(0..dim_choices.len())];
        let i = b.index(d);
        ts[x].push(i);
        ts[y].push(i);
    }
    for _ in 0..n_hyper {
        let mut pick: Vec<usize> = (0..n).collect();
        pick.shuffle(&mut rng);
        let d = dim_choices[rng.gen_range(0..dim_choices.len())];
        let i = b.index(d);
        for &t in &pick[..3] {
            ts[t].push(i);
        }
    }
    for _ in 0..n_open {
        let d = dim_choices[rng.gen_range(0..dim_choices.len())];
        let i = b.index(d);
        ts[rng.gen_range(0..n)].push(i);
        b.output.push(i);
    }
    b.inputs = ts;
    b.finish()
}

/// Les six graphes du banc (nom, graphe). Paramètres documentés dans RESEARCH_LOG.md.
pub fn bench_graphs() -> Vec<(String, Hypergraph)> {
    vec![
        ("qaoa40_p2".into(), qaoa(40, QAOA_P, 4001)),
        ("qaoa60_p2".into(), qaoa(60, QAOA_P, 6001)),
        ("syc5x5_d12".into(), sycamore(5, 5, 12)),
        ("syc6x6_d12".into(), sycamore(6, 6, 12)),
        ("chem1".into(), chem_like(CHEM1.0, CHEM1.1, CHEM1.2, CHEM1.3, CHEM_DIMS, 7001)),
        ("chem2".into(), chem_like(CHEM2.0, CHEM2.1, CHEM2.2, CHEM2.3, CHEM_DIMS, 7002)),
    ]
}

pub const QAOA_P: usize = 2;
pub const CHEM_DIMS: &[usize] = &[2, 2, 3, 4, 4, 8, 16];
/// (n tenseurs, degré moyen, hyperarêtes, indices ouverts)
pub const CHEM1: (usize, usize, usize, usize) = (20, 4, 3, 3);
pub const CHEM2: (usize, usize, usize, usize) = (30, 4, 4, 3);

/// Holdout (PHASE2-REGLES.md) : paramètres fixés avant toute mesure, jamais utilisés pour régler.
pub const HOLD_QAOA_N: usize = 50;
pub const HOLD_QAOA_SEED: u64 = 5001;
pub const HOLD_CHEM: (usize, usize, usize, usize) = (25, 4, 3, 3);
pub const HOLD_CHEM_SEED: u64 = 7003;

pub fn holdout_graphs() -> Vec<(String, Hypergraph)> {
    vec![
        ("qaoa50_hold".into(), qaoa(HOLD_QAOA_N, QAOA_P, HOLD_QAOA_SEED)),
        ("syc5x6_hold".into(), sycamore(5, 6, 12)),
        ("chem_hold".into(), chem_like(HOLD_CHEM.0, HOLD_CHEM.1, HOLD_CHEM.2, HOLD_CHEM.3, CHEM_DIMS, HOLD_CHEM_SEED)),
    ]
}

/// Entraînement puis holdout, avec le drapeau holdout.
pub fn all_graphs() -> Vec<(String, Hypergraph, bool)> {
    let mut v: Vec<_> = bench_graphs().into_iter().map(|(n, g)| (n, g, false)).collect();
    v.extend(holdout_graphs().into_iter().map(|(n, g)| (n, g, true)));
    v
}
