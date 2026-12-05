//! Cycle 5 : compteurs de profil, cumulatifs sur le processus (jamais remis à zéro par un appel de
//! l'optimiseur : on lit un instantané avant et après et on fait la différence). Temps en nanosecondes
//! de FIL (somme sur les fils), comptes en unités de travail. Surcoût : un `Instant::now()` et un
//! `fetch_add` Relaxed par appel d'étape (jamais par mouvement de recuit ni par essai de nœud).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

macro_rules! counters {
    ($($name:ident),*) => {
        $(pub static $name: AtomicU64 = AtomicU64::new(0);)*
        // mêmes noms que les compteurs globaux, par construction de la macro
        #[allow(non_snake_case)]
        #[derive(Clone, Copy, Debug, Default)]
        pub struct Snap { $(pub $name: u64),* }
        pub fn snap() -> Snap { Snap { $($name: $name.load(Relaxed)),* } }
        impl Snap {
            pub fn since(&self, a: &Snap) -> Snap { Snap { $($name: self.$name - a.$name),* } }
        }
    };
}

counters!(
    // tirages gloutons du portfolio (niveau pipeline) : temps, tirages terminés, tirages abandonnés par la borne
    GREEDY_NS, GREEDY_DONE, GREEDY_ABORT,
    // squelettes de partition : temps total (inclut bisections et groupes), nombre
    PART_NS, PART_N,
    // dont bisections multiniveaux (appels de `bisect`) et groupes feuilles (appels de `group` avec m >= 3)
    BISECT_NS, BISECT_N, GROUP_NS, GROUP_N,
    // sous-parties de la bisection : coarsening, partition initiale, raffinement FM par niveau ; construction du sous-graphe
    COARSEN_NS, INIT_NS, REFINE_NS, SUBG_NS,
    // reconfiguration (appels de `reconfigure`), essais de nœud (`try_node`), plans DP calculés, nœuds remplacés
    RECONF_NS, TRIED, DP_NS, DP_N, IMPROVED, MEMO_HIT,
    // sous-arbres ignorés (plus de 128 indices distincts)
    SKIPPED_128,
    // recuit : temps, coups, coups acceptés
    ANNEAL_NS, SA_MOVES, SA_ACCEPTED
);

#[inline]
pub fn add(c: &AtomicU64, n: u64) {
    c.fetch_add(n, Relaxed);
}

#[inline]
pub fn since_ns(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}
