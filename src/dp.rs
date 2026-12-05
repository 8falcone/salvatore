//! Optimum exhaustif par programmation dynamique sur les sous-ensembles (petits réseaux, n <= 16).
//! Même convention de coût que `cost.rs` : somme, sur chaque contraction, du produit des
//! dimensions de l'union des indices des deux enfants. Les produits extérieurs sont permis.

use crate::graph::Hypergraph;

/// Indices du sous-ensemble `s` de tenseurs : ouverts ou présents hors de `s`.
fn subset_inds(g: &Hypergraph, s: u32, total: &[usize], in_s_count: &mut [usize]) -> Vec<usize> {
    in_s_count.iter_mut().for_each(|c| *c = 0);
    for (k, t) in g.inputs.iter().enumerate() {
        if s >> k & 1 == 1 {
            for &i in t {
                in_s_count[i] += 1;
            }
        }
    }
    let mut open = vec![false; g.n_indices()];
    for &o in &g.output {
        open[o] = true;
    }
    (0..g.n_indices()).filter(|&i| in_s_count[i] > 0 && (open[i] || total[i] > in_s_count[i])).collect()
}

/// (coût optimal en flops, chemin SSA correspondant).
pub fn optimal(g: &Hypergraph) -> (f64, Vec<(usize, usize)>) {
    let n = g.n_tensors();
    assert!((2..=16).contains(&n));
    let total = g.counts();
    let full: u32 = ((1u64 << n) - 1) as u32;
    let mut inds: Vec<Vec<usize>> = vec![Vec::new(); full as usize + 1];
    let mut buf = vec![0usize; g.n_indices()];
    for s in 1..=full {
        inds[s as usize] = subset_inds(g, s, &total, &mut buf);
    }
    let dsz = |v: &[usize]| -> f64 { v.iter().map(|&i| g.dims[i] as f64).product() };
    let mut best = vec![f64::INFINITY; full as usize + 1];
    let mut split = vec![0u32; full as usize + 1];
    for k in 0..n {
        best[1 << k] = 0.0;
    }
    for s in 1..=full {
        if s.count_ones() < 2 {
            continue;
        }
        let low = s & s.wrapping_neg();
        // sous-ensembles a contenant le bit le plus bas, b = reste non vide
        let mut a = (s - 1) & s;
        while a > 0 {
            if a & low != 0 {
                let b = s ^ a;
                if b != 0 {
                    let mut u: Vec<usize> = inds[a as usize].iter().chain(inds[b as usize].iter()).cloned().collect();
                    u.sort_unstable();
                    u.dedup();
                    let c = best[a as usize] + best[b as usize] + dsz(&u);
                    if c < best[s as usize] {
                        best[s as usize] = c;
                        split[s as usize] = a;
                    }
                }
            }
            a = (a - 1) & s;
        }
    }
    // reconstruction SSA
    let mut path = Vec::new();
    let mut next = n;
    fn rec(s: u32, split: &[u32], path: &mut Vec<(usize, usize)>, next: &mut usize) -> usize {
        if s.count_ones() == 1 {
            return s.trailing_zeros() as usize;
        }
        let a = split[s as usize];
        let x = rec(a, split, path, next);
        let y = rec(s ^ a, split, path, next);
        path.push((x, y));
        *next += 1;
        *next - 1
    }
    rec(full, &split, &mut path, &mut next);
    (best[full as usize], path)
}

/// Plan de la DP généralisée (cycle 2). CYCLE 5 : version de RÉFÉRENCE (code du cycle 4, inchangé), gardée pour
/// le test qui la compare bit à bit à la version rapide `optimal_sub_cap_work`. : coût optimal, découpe par sous-ensemble, indices conservés.
pub struct RefPlan {
    pub cost: f64,
    /// `split[s]` = sous-ensemble `a` (contenant le bit le plus bas de `s`) du dernier produit de `s`.
    pub split: Vec<u32>,
    masks: Vec<u128>,
    loc: Vec<usize>,
}

impl RefPlan {
    /// Indices (ids globaux, triés) du résultat de la contraction des feuilles du sous-ensemble `s`.
    pub fn inds_of(&self, s: u32) -> Vec<usize> {
        let mut m = self.masks[s as usize];
        let mut v = Vec::new();
        while m != 0 {
            v.push(self.loc[m.trailing_zeros() as usize]);
            m &= m - 1;
        }
        v
    }
}

/// DP exacte sur les sous-ensembles de `leaves.len()` tenseurs quelconques (tenseurs d'entrée ou
/// intermédiaires). `leaves[i]` = indices portés par la feuille i ; `out` = indices que le résultat
/// complet doit conserver (imposés par le reste de l'arbre). Un indice est conservé pour un
/// sous-ensemble s s'il est dans `out` ou porté par une feuille hors de s. Coût = somme, sur
/// chaque produit, du produit des dimensions de l'union des indices des deux opérandes (convention
/// de `cost.rs`). Renvoie None si plus de 128 indices distincts ou plus de 16 feuilles.
pub fn optimal_sub_ref(dims: &[usize], leaves: &[Vec<usize>], out: &[usize]) -> Option<RefPlan> {
    optimal_sub_cap_ref(dims, leaves, out, f64::INFINITY)
}

/// Comme `optimal_sub`, avec un plafond de RAM : tout intermédiaire (sous-ensemble de 2 feuilles ou
/// plus) dont la taille (produit des dimensions de ses indices conservés) dépasse `max_size` est
/// interdit. Renvoie un coût infini si aucun plan ne respecte le plafond.
/// Cycle 5 : les compteurs (sous-arbres ignorés > 128 indices, essais de nœud) sont dans `prof.rs`.

pub fn optimal_sub_cap_ref(dims: &[usize], leaves: &[Vec<usize>], out: &[usize], max_size: f64) -> Option<RefPlan> {
    let k = leaves.len();
    if !(2..=16).contains(&k) {
        return None;
    }
    let mut loc: Vec<usize> = leaves.iter().flatten().cloned().collect();
    loc.sort_unstable();
    loc.dedup();
    if loc.len() > 128 {
        crate::prof::add(&crate::prof::SKIPPED_128, 1);
        return None;
    }
    let pos = |i: usize| loc.binary_search(&i).unwrap();
    let mut leaf_mask = vec![0u128; k]; // bits locaux portés par la feuille
    let mut holders = vec![0u32; loc.len()]; // feuilles portant l'indice local
    for (f, t) in leaves.iter().enumerate() {
        for &i in t {
            leaf_mask[f] |= 1u128 << pos(i);
            holders[pos(i)] |= 1 << f;
        }
    }
    let mut out_mask = 0u128;
    for &o in out {
        if let Ok(p) = loc.binary_search(&o) {
            out_mask |= 1u128 << p;
        }
    }
    let full: u32 = ((1u64 << k) - 1) as u32;
    let mut masks = vec![0u128; full as usize + 1];
    for s in 1..=full {
        if s.count_ones() == 1 {
            masks[s as usize] = leaf_mask[s.trailing_zeros() as usize];
            continue;
        }
        let mut m = 0u128;
        for (p, &h) in holders.iter().enumerate() {
            if h & s != 0 && (out_mask >> p & 1 == 1 || h & !s != 0) {
                m |= 1u128 << p;
            }
        }
        masks[s as usize] = m;
    }
    let d: Vec<f64> = loc.iter().map(|&i| dims[i] as f64).collect();
    let prod = |mut m: u128| -> f64 {
        let mut p = 1.0;
        while m != 0 {
            p *= d[m.trailing_zeros() as usize];
            m &= m - 1;
        }
        p
    };
    let mut best = vec![f64::INFINITY; full as usize + 1];
    let mut split = vec![0u32; full as usize + 1];
    for f in 0..k {
        best[1 << f] = 0.0;
    }
    for s in 1..=full {
        if s.count_ones() < 2 {
            continue;
        }
        if prod(masks[s as usize]) > max_size {
            continue;
        }
        let low = s & s.wrapping_neg();
        let mut a = (s - 1) & s;
        while a > 0 {
            if a & low != 0 {
                let b = s ^ a;
                let c = best[a as usize] + best[b as usize] + prod(masks[a as usize] | masks[b as usize]);
                if c < best[s as usize] {
                    best[s as usize] = c;
                    split[s as usize] = a;
                }
            }
            a = (a - 1) & s;
        }
    }
    Some(RefPlan { cost: best[full as usize], split, masks, loc })
}

/// Cycle 5 : plan de la DP rapide. Les indices sont regroupés en classes (même ensemble de feuilles porteuses,
/// même statut « sortie ») : une classe est conservée ou non pour un sous-ensemble de la même façon pour tous ses
/// indices, donc la DP travaille sur des masques de classes, plus petits que des masques d'indices.
#[derive(Default)]
pub struct SubPlan {
    pub cost: f64,
    /// `split[s]` = sous-ensemble `a` (contenant le bit le plus bas de `s`) du dernier produit de `s`.
    pub split: Vec<u32>,
    masks: Vec<u128>,
    cls_start: Vec<usize>,
    cls_members: Vec<usize>,
}

impl SubPlan {
    /// Indices (ids globaux, triés) du résultat de la contraction des feuilles du sous-ensemble `s`.
    pub fn inds_of(&self, s: u32) -> Vec<usize> {
        let mut m = self.masks[s as usize];
        let mut v = Vec::new();
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            v.extend_from_slice(&self.cls_members[self.cls_start[c]..self.cls_start[c + 1]]);
            m &= m - 1;
        }
        v.sort_unstable();
        v
    }
}

/// Tampons réutilisés d'un appel de DP à l'autre (un par fil), pour ne plus allouer dans la boucle chaude.
#[derive(Default)]
pub struct DpWork {
    pub plan: SubPlan,
    idx_h: Vec<u32>,
    idx_o: Vec<bool>,
    touched: Vec<usize>,
    cls_tab: Vec<u16>,
    cls_keys: Vec<usize>,
    cls_dim: Vec<f64>,
    cls_h: Vec<u32>,
    cls_o: Vec<bool>,
    leaf_mask: Vec<u128>,
    umask: Vec<u128>,
    best: Vec<f64>,
    tab: Vec<f64>,
}

/// Version rapide de la DP : mêmes résultats que `optimal_sub_cap_ref` (coût, découpes, indices), sans allocation
/// une fois les tampons chauffés. Le résultat est dans `work.plan` ; retourne faux dans les mêmes cas que la
/// référence (moins de 2 ou plus de 16 feuilles, plus de 128 indices distincts).
pub fn optimal_sub_cap_work(work: &mut DpWork, dims: &[usize], leaves: &[&[usize]], out: &[usize], max_size: f64) -> bool {
    let k = leaves.len();
    if !(2..=16).contains(&k) {
        return false;
    }
    if work.idx_h.len() < dims.len() {
        work.idx_h.resize(dims.len(), 0);
        work.idx_o.resize(dims.len(), false);
    }
    work.touched.clear();
    for (f, t) in leaves.iter().enumerate() {
        for &i in t.iter() {
            if work.idx_h[i] == 0 {
                work.touched.push(i);
            }
            work.idx_h[i] |= 1 << f;
        }
    }
    if work.touched.len() > 128 {
        crate::prof::add(&crate::prof::SKIPPED_128, 1);
        for &i in &work.touched {
            work.idx_h[i] = 0;
        }
        return false;
    }
    for &o in out {
        if work.idx_h[o] != 0 {
            work.idx_o[o] = true;
        }
    }
    // classes : clé = porteurs | (sortie << k)
    if work.cls_tab.len() < 1 << (k + 1) {
        work.cls_tab.resize(1 << (k + 1), 0);
    }
    work.cls_keys.clear();
    work.cls_dim.clear();
    work.cls_h.clear();
    work.cls_o.clear();
    let plan = &mut work.plan;
    plan.cls_start.clear();
    plan.cls_members.clear();
    // premier passage : numéroter les classes dans l'ordre des indices touchés, compter les membres
    let mut cnt: [u16; 130] = [0; 130];
    for &i in &work.touched {
        let key = work.idx_h[i] as usize | ((work.idx_o[i] as usize) << k);
        if work.cls_tab[key] == 0 {
            work.cls_keys.push(key);
            work.cls_tab[key] = work.cls_keys.len() as u16;
            work.cls_dim.push(1.0);
            work.cls_h.push(work.idx_h[i]);
            work.cls_o.push(work.idx_o[i]);
        }
        let c = work.cls_tab[key] as usize - 1;
        cnt[c] += 1;
        work.cls_dim[c] *= dims[i] as f64;
    }
    let nc = work.cls_keys.len();
    let mut acc = 0;
    for c in 0..nc {
        plan.cls_start.push(acc);
        acc += cnt[c] as usize;
    }
    plan.cls_start.push(acc);
    plan.cls_members.resize(acc, 0);
    let mut fill = [0u16; 130];
    work.leaf_mask.clear();
    work.leaf_mask.resize(k, 0);
    for (f, t) in leaves.iter().enumerate() {
        for &i in t.iter() {
            let key = work.idx_h[i] as usize | ((work.idx_o[i] as usize) << k);
            let c = work.cls_tab[key] as usize - 1;
            work.leaf_mask[f] |= 1u128 << c;
        }
    }
    for &i in &work.touched {
        let key = work.idx_h[i] as usize | ((work.idx_o[i] as usize) << k);
        let c = work.cls_tab[key] as usize - 1;
        plan.cls_members[plan.cls_start[c] + fill[c] as usize] = i;
        fill[c] += 1;
    }
    // nettoyage des tampons indexés
    for &i in &work.touched {
        work.idx_h[i] = 0;
        work.idx_o[i] = false;
    }
    for &key in &work.cls_keys {
        work.cls_tab[key] = 0;
    }
    let mut out_mask = 0u128;
    for c in 0..nc {
        if work.cls_o[c] {
            out_mask |= 1u128 << c;
        }
    }
    let full: u32 = ((1u64 << k) - 1) as u32;
    let nsub = full as usize + 1;
    work.umask.clear();
    work.umask.resize(nsub, 0);
    for s in 1..nsub {
        work.umask[s] = work.umask[s & (s - 1)] | work.leaf_mask[s.trailing_zeros() as usize];
    }
    plan.masks.clear();
    plan.masks.resize(nsub, 0);
    for s in 1..nsub {
        plan.masks[s] = if s & (s - 1) == 0 {
            work.leaf_mask[s.trailing_zeros() as usize]
        } else {
            work.umask[s] & (out_mask | work.umask[full as usize ^ s])
        };
    }
    // tables de produits par octet de masque de classes
    let nb = nc.div_ceil(8);
    work.tab.clear();
    work.tab.resize(nb * 256, 1.0);
    for b in 0..nb {
        let t = &mut work.tab[b * 256..(b + 1) * 256];
        for x in 1..256usize {
            let c = b * 8 + x.trailing_zeros() as usize;
            let d = if c < nc { work.cls_dim[c] } else { 1.0 };
            t[x] = t[x & (x - 1)] * d;
        }
    }
    let tab = &work.tab;
    let prod = |m: u128| -> f64 {
        let (lo, hi) = (m as u64, (m >> 64) as u64);
        let mut p = 1.0f64;
        for b in 0..nb {
            let w = if b < 8 { lo >> (8 * b) } else { hi >> (8 * (b - 8)) };
            p *= tab[b * 256 + (w & 255) as usize];
        }
        p
    };
    work.best.clear();
    work.best.resize(nsub, f64::INFINITY);
    plan.split.clear();
    plan.split.resize(nsub, 0);
    let best = &mut work.best;
    for f in 0..k {
        best[1 << f] = 0.0;
    }
    let capped = max_size.is_finite();
    for s in 1..=full {
        if s.count_ones() < 2 {
            continue;
        }
        if capped && prod(plan.masks[s as usize]) > max_size {
            continue;
        }
        let low = s & s.wrapping_neg();
        let mut a = (s - 1) & s;
        while a > 0 {
            if a & low != 0 {
                let b = s ^ a;
                let c = best[a as usize] + best[b as usize] + prod(plan.masks[a as usize] | plan.masks[b as usize]);
                if c < best[s as usize] {
                    best[s as usize] = c;
                    plan.split[s as usize] = a;
                }
            }
            a = (a - 1) & s;
        }
    }
    plan.cost = best[full as usize];
    true
}

/// Enveloppe pratique : alloue un `DpWork` jetable. Les tests et le code hors boucle chaude l'utilisent.
pub fn optimal_sub(dims: &[usize], leaves: &[Vec<usize>], out: &[usize]) -> Option<SubPlan> {
    optimal_sub_cap(dims, leaves, out, f64::INFINITY)
}

pub fn optimal_sub_cap(dims: &[usize], leaves: &[Vec<usize>], out: &[usize], max_size: f64) -> Option<SubPlan> {
    let refs: Vec<&[usize]> = leaves.iter().map(|v| v.as_slice()).collect();
    let mut w = DpWork::default();
    if optimal_sub_cap_work(&mut w, dims, &refs, out, max_size) { Some(std::mem::take(&mut w.plan)) } else { None }
}
