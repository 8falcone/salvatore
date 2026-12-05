//! Cycle 3 : bisection récursive d'hypergraphe multi-niveaux et constructeur d'arbre.
//!
//! Hypergraphe de partition `HG` : un sommet par tenseur (poids 1 au niveau fin), une arête par indice
//! (restreinte au sous-ensemble de tenseurs en cours), poids d'arête entier = round(1000 * log2 dim), pour
//! que les coûts de coupe soient exacts. Bisection : coarsening par appariement à arêtes lourdes
//! (notation heavy-edge, taux w/(|e|-1)), partition initiale par croissance de région (plusieurs essais),
//! raffinement Fiduccia-Mattheyses (tas à suppression paresseuse, gains exacts recalculés à la sortie du
//! tas) à chaque niveau, avec rééquilibrage préalable. Contrainte d'équilibre : chaque côté pèse au plus
//! max(floor((1+eps) W/2), ceil(W/2)) au niveau fin (au niveau grossier, plus la plus grosse masse de sommet).
//! Le coût de coupe est suivi incrémentalement ; `cut_cost` le recalcule indépendamment.
//! Constructeur d'arbre : bisection jusqu'à des groupes de taille <= cutoff, chaque groupe contracté par
//! le glouton du cycle 1 (meilleur de 4 tirages). Pas de k-way : bisection seulement.

use crate::graph::Hypergraph;
use crate::randgreedy::{draw_params, greedy_draw, Prep, SplitMix};
use std::collections::BinaryHeap;

pub const EPS_RANGE: (f64, f64) = (0.02, 0.25);
pub const CUTOFF_RANGE: (usize, usize) = (6, 30);
pub const GROUP_DRAWS: u64 = 4;

#[derive(Clone, Debug)]
pub struct HG {
    pub vw: Vec<i64>,
    pub ew: Vec<i64>,
    pub pins: Vec<Vec<u32>>,
    pub vedges: Vec<Vec<u32>>,
}

impl HG {
    pub fn new(vw: Vec<i64>, ew: Vec<i64>, pins: Vec<Vec<u32>>) -> HG {
        let mut vedges = vec![Vec::new(); vw.len()];
        for (e, p) in pins.iter().enumerate() {
            for &v in p {
                vedges[v as usize].push(e as u32);
            }
        }
        HG { vw, ew, pins, vedges }
    }
    pub fn nv(&self) -> usize {
        self.vw.len()
    }
    pub fn total(&self) -> i64 {
        self.vw.iter().sum()
    }
}

/// Coût de coupe recalculé depuis zéro : somme des poids des arêtes ayant des pins des deux côtés.
pub fn cut_cost(hg: &HG, side: &[u8]) -> i64 {
    let mut c = 0;
    for (e, p) in hg.pins.iter().enumerate() {
        let s0 = side[p[0] as usize];
        if p.iter().any(|&v| side[v as usize] != s0) {
            c += hg.ew[e];
        }
    }
    c
}

/// Hypergraphe de partition des tenseurs `subset` (sommets dans l'ordre de `subset`).
pub fn subgraph(g: &Hypergraph, subset: &[usize]) -> HG {
    let mut pairs: Vec<(usize, u32)> = Vec::new();
    for (v, &t) in subset.iter().enumerate() {
        for &i in &g.inputs[t] {
            pairs.push((i, v as u32));
        }
    }
    pairs.sort_unstable();
    let (mut ew, mut pins) = (Vec::new(), Vec::new());
    let mut k = 0;
    while k < pairs.len() {
        let mut j = k;
        while j < pairs.len() && pairs[j].0 == pairs[k].0 {
            j += 1;
        }
        if j - k >= 2 {
            ew.push((1000.0 * (g.dims[pairs[k].0] as f64).log2()).round().max(1.0) as i64);
            pins.push(pairs[k..j].iter().map(|p| p.1).collect());
        }
        k = j;
    }
    HG::new(vec![1; subset.len()], ew, pins)
}

fn shuffle(v: &mut [u32], rng: &mut SplitMix) {
    for i in (1..v.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

fn coarsen(hg: &HG, rng: &mut SplitMix, maxvw: i64) -> Option<(HG, Vec<u32>)> {
    let nv = hg.nv();
    let mut order: Vec<u32> = (0..nv as u32).collect();
    shuffle(&mut order, rng);
    let mut cmap = vec![u32::MAX; nv];
    let mut rate = vec![0.0f64; nv];
    let mut touched: Vec<u32> = Vec::new();
    let mut nc = 0u32;
    for &v in &order {
        let v = v as usize;
        if cmap[v] != u32::MAX {
            continue;
        }
        for &e in &hg.vedges[v] {
            let p = &hg.pins[e as usize];
            if p.len() > 50 {
                continue;
            }
            let r = hg.ew[e as usize] as f64 / (p.len() - 1) as f64;
            for &u in p {
                let u = u as usize;
                if u != v && cmap[u] == u32::MAX && hg.vw[u] + hg.vw[v] <= maxvw {
                    if rate[u] == 0.0 {
                        touched.push(u as u32);
                    }
                    rate[u] += r;
                }
            }
        }
        let mut best: Option<(f64, usize)> = None;
        for &u in &touched {
            let u = u as usize;
            if best.is_none_or(|(b, _)| rate[u] > b) {
                best = Some((rate[u], u));
            }
            rate[u] = 0.0;
        }
        touched.clear();
        cmap[v] = nc;
        if let Some((_, u)) = best {
            cmap[u] = nc;
        }
        nc += 1;
    }
    if nc as f64 > 0.95 * nv as f64 {
        return None;
    }
    let mut vw = vec![0i64; nc as usize];
    for v in 0..nv {
        vw[cmap[v] as usize] += hg.vw[v];
    }
    let (mut ew, mut pins) = (Vec::new(), Vec::new());
    for (e, p) in hg.pins.iter().enumerate() {
        let mut q: Vec<u32> = p.iter().map(|&v| cmap[v as usize]).collect();
        q.sort_unstable();
        q.dedup();
        if q.len() >= 2 {
            ew.push(hg.ew[e]);
            pins.push(q);
        }
    }
    Some((HG::new(vw, ew, pins), cmap))
}

struct State<'a> {
    hg: &'a HG,
    side: Vec<u8>,
    cnt: Vec<[u32; 2]>,
    wt: [i64; 2],
}

impl<'a> State<'a> {
    fn new(hg: &'a HG, side: Vec<u8>) -> Self {
        let mut cnt = vec![[0u32; 2]; hg.pins.len()];
        for (e, p) in hg.pins.iter().enumerate() {
            for &v in p {
                cnt[e][side[v as usize] as usize] += 1;
            }
        }
        let mut wt = [0i64; 2];
        for v in 0..hg.nv() {
            wt[side[v] as usize] += hg.vw[v];
        }
        State { hg, side, cnt, wt }
    }
    fn gain(&self, v: usize) -> i64 {
        let s = self.side[v] as usize;
        let t = 1 - s;
        let mut g = 0;
        for &e in &self.hg.vedges[v] {
            let e = e as usize;
            if self.cnt[e][s] == 1 {
                g += self.hg.ew[e];
            }
            if self.cnt[e][t] == 0 {
                g -= self.hg.ew[e];
            }
        }
        g
    }
    fn do_move(&mut self, v: usize) {
        let s = self.side[v] as usize;
        let t = 1 - s;
        for &e in &self.hg.vedges[v] {
            self.cnt[e as usize][s] -= 1;
            self.cnt[e as usize][t] += 1;
        }
        self.side[v] = t as u8;
        self.wt[s] -= self.hg.vw[v];
        self.wt[t] += self.hg.vw[v];
    }
}

/// Rééquilibrage : déplace le sommet de meilleur gain du côté trop lourd. Met à jour `cut`.
fn rebalance(st: &mut State, bound: i64, cut: &mut i64) {
    loop {
        let s = if st.wt[0] > bound { 0 } else if st.wt[1] > bound { 1 } else { return };
        let t = 1 - s;
        let mut best: Option<(i64, usize)> = None;
        for v in 0..st.hg.nv() {
            if st.side[v] as usize == s && st.wt[t] + st.hg.vw[v] <= bound {
                let g = st.gain(v);
                if best.is_none_or(|(b, _)| g > b) {
                    best = Some((g, v));
                }
            }
        }
        let Some((g, v)) = best else { return };
        st.do_move(v);
        *cut -= g;
    }
}

/// Clé de tas FM : (gain biaisé, aléa << 32 | sommet) ; même ordre total que le triplet (gain, aléa, sommet).
#[inline]
fn hkey(g: i64, r: u32, v: u32) -> (u64, u64) {
    ((g as u64) ^ (1 << 63), ((r as u64) << 32) | v as u64)
}

/// Une série de passes FM. `cut` est le coût de coupe courant, mis à jour par les gains exacts.
/// Cycle 5 : tampons hors de la boucle des passes, clés de tas en deux u64, tas initial par heapify
/// (l'ordre de sortie du tas ne dépend que de l'ordre total des clés, qui sont toutes distinctes par le sommet,
/// et les tirages de l'aléa se font dans le même ordre : résultats identiques).
fn fm(st: &mut State, bound: i64, cut: &mut i64, rng: &mut SplitMix) {
    let nv = st.hg.nv();
    let limit = 100usize.max(nv / 8);
    let mut locked = vec![false; nv];
    let mut heap: BinaryHeap<(u64, u64)> = BinaryHeap::new();
    let mut moves: Vec<u32> = Vec::new();
    let mut deferred: Vec<u32> = Vec::new();
    let mut init: Vec<(u64, u64)> = Vec::with_capacity(nv);
    for _pass in 0..10 {
        let start_cut = *cut;
        locked.iter_mut().for_each(|x| *x = false);
        init.clear();
        for v in 0..nv {
            init.push(hkey(st.gain(v), rng.next_u64() as u32, v as u32));
        }
        heap = BinaryHeap::from(std::mem::take(&mut init));
        moves.clear();
        deferred.clear();
        let mut cur = *cut;
        let (mut best_cut, mut best_len) = (cur, 0usize);
        let mut best_imb = (st.wt[0] - st.wt[1]).abs();
        while let Some((k1, k2)) = heap.pop() {
            let gs = (k1 ^ (1 << 63)) as i64;
            let v = (k2 & 0xffff_ffff) as usize;
            if locked[v] {
                continue;
            }
            let g = st.gain(v);
            if g != gs {
                heap.push(hkey(g, rng.next_u64() as u32, v as u32));
                continue;
            }
            let t = 1 - st.side[v] as usize;
            if st.wt[t] + st.hg.vw[v] > bound {
                deferred.push(v as u32);
                continue;
            }
            st.do_move(v);
            locked[v] = true;
            cur -= g;
            moves.push(v as u32);
            for &e in &st.hg.vedges[v] {
                let p = &st.hg.pins[e as usize];
                if p.len() > 200 {
                    continue;
                }
                for &u in p {
                    if !locked[u as usize] {
                        heap.push(hkey(st.gain(u as usize), rng.next_u64() as u32, u));
                    }
                }
            }
            for u in deferred.drain(..) {
                if !locked[u as usize] {
                    heap.push(hkey(st.gain(u as usize), rng.next_u64() as u32, u));
                }
            }
            let imb = (st.wt[0] - st.wt[1]).abs();
            if cur < best_cut || (cur == best_cut && imb < best_imb) {
                best_cut = cur;
                best_imb = imb;
                best_len = moves.len();
            }
            if moves.len() - best_len > limit {
                break;
            }
        }
        init = heap.into_vec();
        init.clear();
        for &v in moves[best_len..].iter().rev() {
            st.do_move(v as usize);
        }
        *cut = best_cut;
        if best_cut >= start_cut {
            break;
        }
    }
}

/// Croissance de région depuis un sommet aléatoire jusqu'à la moitié du poids (côté 0).
fn grow(hg: &HG, rng: &mut SplitMix, bound: i64) -> Vec<u8> {
    let nv = hg.nv();
    let target = (hg.total() + 1) / 2;
    let mut side = vec![1u8; nv];
    let mut seen = vec![false; nv];
    let mut w0 = 0i64;
    let mut queue = std::collections::VecDeque::new();
    let mut order: Vec<u32> = (0..nv as u32).collect();
    shuffle(&mut order, rng);
    let mut oi = 0;
    while w0 < target {
        if queue.is_empty() {
            while oi < nv && seen[order[oi] as usize] {
                oi += 1;
            }
            if oi == nv {
                break;
            }
            seen[order[oi] as usize] = true;
            queue.push_back(order[oi] as usize);
        }
        let v = queue.pop_front().unwrap();
        if w0 + hg.vw[v] > bound {
            continue;
        }
        side[v] = 0;
        w0 += hg.vw[v];
        for &e in &hg.vedges[v] {
            let p = &hg.pins[e as usize];
            if p.len() > 50 {
                continue;
            }
            for &u in p {
                if !seen[u as usize] {
                    seen[u as usize] = true;
                    queue.push_back(u as usize);
                }
            }
        }
    }
    side
}

pub struct Bisection {
    pub side: Vec<u8>,
    /// coût de coupe suivi incrémentalement par FM, à travers tous les niveaux
    pub cut_fm: i64,
}

/// Bornes d'équilibre : au plus max(floor((1+eps) W/2), ceil(W/2)) par côté.
pub fn balance_bound(w: i64, eps: f64) -> i64 {
    (((1.0 + eps) * w as f64 / 2.0).floor() as i64).max((w + 1) / 2)
}

/// Bisection multi-niveaux de `hg0` (au moins 2 sommets).
pub fn bisect(hg0: &HG, eps: f64, rng: &mut SplitMix) -> Bisection {
    let t_in = std::time::Instant::now();
    let r = bisect_inner(hg0, eps, rng);
    crate::prof::add(&crate::prof::BISECT_NS, crate::prof::since_ns(t_in));
    crate::prof::add(&crate::prof::BISECT_N, 1);
    r
}

fn bisect_inner(hg0: &HG, eps: f64, rng: &mut SplitMix) -> Bisection {
    let nv0 = hg0.nv();
    assert!(nv0 >= 2);
    let w = hg0.total();
    let bound_fine = balance_bound(w, eps);
    let maxvw0 = ((w + 19) / 20).max(2);
    let t_c = std::time::Instant::now();
    let mut levels: Vec<HG> = vec![hg0.clone()];
    let mut maps: Vec<Vec<u32>> = Vec::new();
    while levels.last().unwrap().nv() > 40 {
        match coarsen(levels.last().unwrap(), rng, maxvw0) {
            Some((c, m)) => {
                levels.push(c);
                maps.push(m);
            }
            None => break,
        }
    }
    crate::prof::add(&crate::prof::COARSEN_NS, crate::prof::since_ns(t_c));
    let t_i = std::time::Instant::now();
    let lmax = |l: usize| -> i64 { levels[l].vw.iter().cloned().max().unwrap() };
    let bound_at = |l: usize| if l == 0 { bound_fine } else { bound_fine + lmax(l) - 1 };
    let top = levels.len() - 1;
    // partition initiale au niveau le plus grossier
    let hg = &levels[top];
    let b = bound_at(top);
    let mut best: Option<(i64, Vec<u8>, i64)> = None; // (cut final, side, cut suivi)
    for _ in 0..8 {
        let side = grow(hg, rng, b);
        let mut cut = cut_cost(hg, &side);
        let mut st = State::new(hg, side);
        rebalance(&mut st, b, &mut cut);
        fm(&mut st, b, &mut cut, rng);
        if st.wt[0] <= b && st.wt[1] <= b && best.as_ref().is_none_or(|x| cut < x.0) {
            best = Some((cut, st.side.clone(), cut));
        }
    }
    let (mut cut, mut side) = match best {
        Some((c, s, _)) => (c, s),
        None => {
            let s = grow(hg, rng, b);
            (cut_cost(hg, &s), s)
        }
    };
    crate::prof::add(&crate::prof::INIT_NS, crate::prof::since_ns(t_i));
    let t_r = std::time::Instant::now();
    for l in (0..top).rev() {
        let m = &maps[l];
        let proj: Vec<u8> = (0..levels[l].nv()).map(|v| side[m[v] as usize]).collect();
        let hgl = &levels[l];
        let b = bound_at(l);
        let mut st = State::new(hgl, proj);
        rebalance(&mut st, b, &mut cut);
        fm(&mut st, b, &mut cut, rng);
        side = st.side;
    }
    crate::prof::add(&crate::prof::REFINE_NS, crate::prof::since_ns(t_r));
    Bisection { side, cut_fm: cut }
}

#[derive(Clone, Copy, Debug)]
pub struct PartParams {
    pub eps: f64,
    pub cutoff: usize,
}

/// Paramètres et générateur du squelette numéro `idx` pour la graine `seed`.
pub fn part_params(seed: u64, idx: u64) -> (PartParams, SplitMix) {
    let mut r = SplitMix(seed.wrapping_mul(0xC2B2AE3D27D4EB4F) ^ idx.wrapping_mul(0x165667B19E3779F9) ^ 0x5851F42D4C957F2D);
    let eps = EPS_RANGE.0 + (EPS_RANGE.1 - EPS_RANGE.0) * r.unif();
    let span = (CUTOFF_RANGE.1 - CUTOFF_RANGE.0 + 1) as f64;
    let cutoff = CUTOFF_RANGE.0 + (r.unif() * span) as usize;
    (PartParams { eps, cutoff: cutoff.min(CUTOFF_RANGE.1) }, r)
}

struct Builder<'a> {
    g: &'a Hypergraph,
    n: usize,
    counts: Vec<usize>,
    is_open: Vec<bool>,
    path: Vec<(usize, usize)>,
    p: PartParams,
    rng: SplitMix,
}

impl Builder<'_> {
    fn push(&mut self, a: usize, b: usize) -> usize {
        self.path.push((a, b));
        self.n + self.path.len() - 1
    }

    fn group(&mut self, subset: &[usize]) -> usize {
        let m = subset.len();
        if m == 1 {
            return subset[0];
        }
        if m == 2 {
            return self.push(subset[0], subset[1]);
        }
        let t_in = std::time::Instant::now();
        let r = self.group_inner(subset);
        crate::prof::add(&crate::prof::GROUP_NS, crate::prof::since_ns(t_in));
        crate::prof::add(&crate::prof::GROUP_N, 1);
        r
    }

    fn group_inner(&mut self, subset: &[usize]) -> usize {
        let m = subset.len();
        let mut idx: Vec<usize> = subset.iter().flat_map(|&t| self.g.inputs[t].iter().cloned()).collect();
        idx.sort_unstable();
        let mut loc_cnt: Vec<usize> = Vec::new();
        let mut uniq: Vec<usize> = Vec::new();
        for &i in &idx {
            if uniq.last() == Some(&i) {
                *loc_cnt.last_mut().unwrap() += 1;
            } else {
                uniq.push(i);
                loc_cnt.push(1);
            }
        }
        let pos = |i: usize| uniq.binary_search(&i).unwrap();
        let inputs: Vec<Vec<usize>> = subset.iter().map(|&t| self.g.inputs[t].iter().map(|&i| pos(i)).collect()).collect();
        let output: Vec<usize> =
            (0..uniq.len()).filter(|&p| self.is_open[uniq[p]] || self.counts[uniq[p]] > loc_cnt[p]).collect();
        let sub = Hypergraph {
            labels: vec![String::new(); uniq.len()],
            dims: uniq.iter().map(|&i| self.g.dims[i]).collect(),
            inputs,
            output,
        };
        let prep = Prep::new(&sub);
        let mut best: Option<(f64, Vec<(usize, usize)>)> = None;
        for j in 0..GROUP_DRAWS {
            let (alpha, temp, mut r) = draw_params(self.rng.next_u64(), j);
            let d = greedy_draw(&prep, alpha, temp, &mut r, f64::INFINITY).unwrap();
            if best.as_ref().is_none_or(|b| d.flops < b.0) {
                best = Some((d.flops, d.path));
            }
        }
        let local = best.unwrap().1;
        assert_eq!(local.len(), m - 1);
        let mut map: Vec<usize> = subset.to_vec();
        for (a, b) in local {
            let id = self.push(map[a], map[b]);
            map.push(id);
        }
        *map.last().unwrap()
    }

    fn rec(&mut self, subset: Vec<usize>) -> usize {
        if subset.len() <= self.p.cutoff.max(2) {
            return self.group(&subset);
        }
        let t_s = std::time::Instant::now();
        let hg = subgraph(self.g, &subset);
        crate::prof::add(&crate::prof::SUBG_NS, crate::prof::since_ns(t_s));
        let b = bisect(&hg, self.p.eps, &mut self.rng);
        let (mut a, mut c) = (Vec::new(), Vec::new());
        for (v, &s) in b.side.iter().enumerate() {
            if s == 0 { a.push(subset[v]) } else { c.push(subset[v]) }
        }
        if a.is_empty() || c.is_empty() {
            let half = subset.len() / 2;
            a = subset[..half].to_vec();
            c = subset[half..].to_vec();
        }
        let ia = self.rec(a);
        let ic = self.rec(c);
        self.push(ia, ic)
    }
}

/// Squelette d'arbre par bisection récursive, chemin SSA complet (n - 1 contractions).
pub fn partition_path(g: &Hypergraph, p: PartParams, rng: SplitMix) -> Vec<(usize, usize)> {
    let n = g.n_tensors();
    let mut is_open = vec![false; g.n_indices()];
    for &o in &g.output {
        is_open[o] = true;
    }
    let mut b = Builder { g, n, counts: g.counts(), is_open, path: Vec::with_capacity(n), p, rng };
    b.rec((0..n).collect());
    b.path
}
