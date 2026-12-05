//! Cycle 1 : glouton aléatoire à critère de réduction de taille, multi-start parallèle.
//!
//! Critère (cotengra, opt_einsum) : pour une paire (A,B) voisine,
//!   score = size(AB) - alpha * (size(A) + size(B)),
//! où size(AB) est la taille du RESULTAT (indices sommés retirés, hyperarêtes et indices
//! ouverts gérés par un compteur de porteurs vivants par indice).
//! Bruit de Boltzmann/Gumbel : on minimise  f(score) - T * ln(-ln u),  u uniforme dans (0,1),
//! tiré une fois par paire au moment où elle entre dans la file (comme cotengra), avec
//! f(x) = signe(x) * ln(1 + |x|). f est monotone : à T = 0 l'ordre est exactement celui du
//! critère brut ; elle met le bruit à l'échelle des tailles (sans elle, T de l'ordre de 1 ne
//! changerait rien devant des tailles de 1e6). Les scores de paires déjà en file ne sont pas
//! recalculés si un indice d'hyperarête change de nombre de porteurs (approximation de cotengra
//! aussi) ; sans hyperarête le score d'une paire vivante ne change jamais.
//! Tout est déterministe en (alpha, T, graine) ; le multi-start tire (alpha, T) dans des plages fixes.

use crate::graph::Hypergraph;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Plages fixes de tirage (alpha uniforme, T log-uniforme). Valeurs initiales, voir RESEARCH_LOG.md.
pub const ALPHA_RANGE: (f64, f64) = (0.5, 2.0);
pub const TEMP_RANGE: (f64, f64) = (0.02, 1.0);

pub struct SplitMix(pub u64);
impl SplitMix {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// Uniforme dans (0,1) ouvert.
    pub fn unif(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

#[derive(PartialEq)]
struct Key(f64, usize, usize);
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1)).then(self.2.cmp(&o.2))
    }
}

/// Données précalculées, partagées entre tirages.
pub struct Prep<'a> {
    pub g: &'a Hypergraph,
    inds0: Vec<Vec<usize>>,
    owners0: Vec<Vec<usize>>,
    cnt0: Vec<u32>,
    is_open: Vec<bool>,
    dims: Vec<f64>,
}

impl<'a> Prep<'a> {
    pub fn new(g: &'a Hypergraph) -> Self {
        let n = g.n_tensors();
        let mut inds0 = Vec::with_capacity(2 * n);
        for t in &g.inputs {
            let mut s = t.clone();
            s.sort_unstable();
            inds0.push(s);
        }
        let mut owners0 = vec![Vec::new(); g.n_indices()];
        let mut cnt0 = vec![0u32; g.n_indices()];
        for (k, t) in inds0.iter().enumerate() {
            for &i in t {
                owners0[i].push(k);
                cnt0[i] += 1;
            }
        }
        let mut is_open = vec![false; g.n_indices()];
        for &o in &g.output {
            is_open[o] = true;
        }
        Prep { g, inds0, owners0, cnt0, is_open, dims: g.dims.iter().map(|&d| d as f64).collect() }
    }
}

#[inline]
fn slog(x: f64) -> f64 {
    x.signum() * x.abs().ln_1p()
}

/// (taille du résultat, produit des dimensions de l'union) pour la paire (a,b).
#[inline]
fn pair_sizes(p: &Prep, cnt: &[u32], a: &[usize], b: &[usize]) -> (f64, f64) {
    let (mut res, mut uni) = (1.0f64, 1.0f64);
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let (x, carriers) = if j == b.len() || (i < a.len() && a[i] < b[j]) {
            i += 1;
            (a[i - 1], 1)
        } else if i == a.len() || b[j] < a[i] {
            j += 1;
            (b[j - 1], 1)
        } else {
            i += 1;
            j += 1;
            (a[i - 1], 2)
        };
        uni *= p.dims[x];
        if p.is_open[x] || cnt[x] > carriers {
            res *= p.dims[x];
        }
    }
    (res, uni)
}

pub struct Draw {
    pub path: Vec<(usize, usize)>,
    pub flops: f64,
}

/// Un tirage du glouton. Renvoie None si le coût cumulé dépasse `bound` (abandon sûr :
/// le coût cumulé ne fait que croître).
pub fn greedy_draw(p: &Prep, alpha: f64, temp: f64, rng: &mut SplitMix, bound: f64) -> Option<Draw> {
    let g = p.g;
    let n = g.n_tensors();
    let mut inds = p.inds0.clone();
    inds.reserve(n);
    let mut owners = p.owners0.clone();
    let mut cnt = p.cnt0.clone();
    let mut alive = vec![true; n];
    alive.reserve(n);
    let mut sz: Vec<f64> = inds.iter().map(|t| t.iter().map(|&i| p.dims[i]).product()).collect();
    let mut heap: BinaryHeap<Reverse<Key>> = BinaryHeap::new();

    let noise = |rng: &mut SplitMix| -> f64 {
        if temp == 0.0 {
            0.0
        } else {
            -temp * (-rng.unif().ln()).ln()
        }
    };
    let score = |rng: &mut SplitMix, cnt: &[u32], inds: &[Vec<usize>], sz: &[f64], a: usize, b: usize| -> f64 {
        let (res, _) = pair_sizes(p, cnt, &inds[a], &inds[b]);
        slog(res - alpha * (sz[a] + sz[b])) + noise(rng)
    };
    for k in 0..n {
        let mut nb: Vec<usize> = Vec::new();
        for &i in &inds[k] {
            for &d in &owners[i] {
                if d > k {
                    nb.push(d);
                }
            }
        }
        nb.sort_unstable();
        nb.dedup();
        for d in nb {
            let s = score(rng, &cnt, &inds, &sz, k, d);
            heap.push(Reverse(Key(s, k, d)));
        }
    }
    let mut path = Vec::with_capacity(n.saturating_sub(1));
    let mut flops = 0.0f64;
    let mut n_alive = n;
    let mut nb: Vec<usize> = Vec::new();
    while let Some(Reverse(Key(_, a, b))) = heap.pop() {
        if !alive[a] || !alive[b] {
            continue;
        }
        let c = inds.len();
        let (res_size, uni) = pair_sizes(p, &cnt, &inds[a], &inds[b]);
        flops += uni;
        if flops > bound {
            return None;
        }
        alive[a] = false;
        alive[b] = false;
        // indices du résultat et mise à jour des compteurs de porteurs
        let mut r: Vec<usize> = Vec::with_capacity(inds[a].len() + inds[b].len());
        let (mut i, mut j) = (0, 0);
        {
            let (ia, ib) = (&inds[a], &inds[b]);
            while i < ia.len() || j < ib.len() {
                let (x, carriers) = if j == ib.len() || (i < ia.len() && ia[i] < ib[j]) {
                    i += 1;
                    (ia[i - 1], 1)
                } else if i == ia.len() || ib[j] < ia[i] {
                    j += 1;
                    (ib[j - 1], 1)
                } else {
                    i += 1;
                    j += 1;
                    (ia[i - 1], 2)
                };
                if p.is_open[x] || cnt[x] > carriers {
                    cnt[x] = cnt[x] - carriers + 1;
                    r.push(x);
                } else {
                    cnt[x] -= carriers;
                }
            }
        }
        for &x in &r {
            owners[x].push(c);
        }
        inds.push(r);
        alive.push(true);
        sz.push(res_size);
        path.push((a, b));
        n_alive -= 1;
        nb.clear();
        for &x in &inds[c] {
            for &d in &owners[x] {
                if d != c && alive[d] {
                    nb.push(d);
                }
            }
        }
        nb.sort_unstable();
        nb.dedup();
        for &d in &nb {
            let s = score(rng, &cnt, &inds, &sz, c, d);
            let (u, v) = if c < d { (c, d) } else { (d, c) };
            heap.push(Reverse(Key(s, u, v)));
        }
    }
    // composantes disjointes : produits extérieurs, plus petits d'abord
    while n_alive > 1 {
        let mut act: Vec<usize> = (0..inds.len()).filter(|&k| alive[k]).collect();
        act.sort_by(|&x, &y| sz[x].total_cmp(&sz[y]).then(x.cmp(&y)));
        let (a, b) = (act[0], act[1]);
        let (res, uni) = pair_sizes(p, &cnt, &inds[a], &inds[b]);
        flops += uni;
        if flops > bound {
            return None;
        }
        alive[a] = false;
        alive[b] = false;
        let mut r = inds[a].clone();
        r.extend_from_slice(&inds[b]);
        r.sort_unstable();
        r.dedup();
        inds.push(r);
        alive.push(true);
        sz.push(res);
        path.push((a.min(b), a.max(b)));
        n_alive -= 1;
    }
    Some(Draw { path, flops })
}

/// Paramètres du tirage numéro `idx` pour la graine `seed` : (alpha, T, état du générateur).
pub fn draw_params(seed: u64, idx: u64) -> (f64, f64, SplitMix) {
    let mut r = SplitMix(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ idx.wrapping_mul(0xD1B54A32D192ED03));
    let alpha = ALPHA_RANGE.0 + (ALPHA_RANGE.1 - ALPHA_RANGE.0) * r.unif();
    let (lo, hi) = (TEMP_RANGE.0.ln(), TEMP_RANGE.1.ln());
    let temp = (lo + (hi - lo) * r.unif()).exp();
    (alpha, temp, r)
}

pub struct MultiResult {
    pub path: Vec<(usize, usize)>,
    pub flops: f64,
    pub draws: u64,
    pub completed: u64,
    pub elapsed: Duration,
}

/// Multi-start parallèle (rayon) jusqu'à `budget` de temps réel (au moins un tirage).
pub fn multistart(g: &Hypergraph, budget: Duration, seed: u64) -> MultiResult {
    let t0 = Instant::now();
    let prep = Prep::new(g);
    let best_bits = AtomicU64::new(f64::INFINITY.to_bits());
    let best: Mutex<Option<Draw>> = Mutex::new(None);
    let next = AtomicU64::new(0);
    let done = AtomicU64::new(0);
    let nthreads = rayon::current_num_threads();
    rayon::scope(|s| {
        for _ in 0..nthreads {
            s.spawn(|_| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx > 0 && t0.elapsed() >= budget {
                    break;
                }
                let (alpha, temp, mut rng) = draw_params(seed, idx);
                let bound = f64::from_bits(best_bits.load(Ordering::Relaxed));
                if let Some(d) = greedy_draw(&prep, alpha, temp, &mut rng, bound) {
                    done.fetch_add(1, Ordering::Relaxed);
                    let mut b = best.lock().unwrap();
                    if b.as_ref().is_none_or(|x| d.flops < x.flops) {
                        best_bits.store(d.flops.to_bits(), Ordering::Relaxed);
                        *b = Some(d);
                    }
                }
            });
        }
    });
    let d = best.into_inner().unwrap().expect("aucun tirage terminé");
    MultiResult { path: d.path, flops: d.flops, draws: next.load(Ordering::Relaxed), completed: done.load(Ordering::Relaxed), elapsed: t0.elapsed() }
}

/// Version séquentielle à nombre de tirages fixé, sans abandon : déterministe, pour les tests.
pub fn multistart_draws(g: &Hypergraph, n_draws: u64, seed: u64) -> Draw {
    let prep = Prep::new(g);
    let mut best: Option<Draw> = None;
    for idx in 0..n_draws {
        let (alpha, temp, mut rng) = draw_params(seed, idx);
        let d = greedy_draw(&prep, alpha, temp, &mut rng, f64::INFINITY).unwrap();
        if best.as_ref().is_none_or(|x| d.flops < x.flops) {
            best = Some(d);
        }
    }
    best.unwrap()
}

/// Cycle 2 : multi-start qui garde les `ntop` meilleurs tirages complets (abandon sur le n-ième
/// meilleur coût une fois la liste pleine). Trié par coût croissant. Au moins un tirage.
pub fn multistart_top(g: &Hypergraph, budget: Duration, seed: u64, ntop: usize) -> (Vec<Draw>, u64) {
    let t0 = Instant::now();
    let prep = Prep::new(g);
    let bound_bits = AtomicU64::new(f64::INFINITY.to_bits());
    let top: Mutex<Vec<Draw>> = Mutex::new(Vec::new());
    let next = AtomicU64::new(0);
    rayon::scope(|s| {
        for _ in 0..rayon::current_num_threads() {
            s.spawn(|_| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx > 0 && t0.elapsed() >= budget {
                    break;
                }
                let (alpha, temp, mut rng) = draw_params(seed, idx);
                let bound = f64::from_bits(bound_bits.load(Ordering::Relaxed));
                if let Some(d) = greedy_draw(&prep, alpha, temp, &mut rng, bound) {
                    let mut v = top.lock().unwrap();
                    v.push(d);
                    v.sort_by(|a, b| a.flops.total_cmp(&b.flops));
                    v.truncate(ntop);
                    if v.len() == ntop {
                        bound_bits.store(v[ntop - 1].flops.to_bits(), Ordering::Relaxed);
                    }
                }
            });
        }
    });
    (top.into_inner().unwrap(), next.load(Ordering::Relaxed))
}
