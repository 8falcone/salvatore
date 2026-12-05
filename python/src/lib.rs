//! Bindings PyO3 de salvatore. La couche Python publique est dans `python/salvatore/__init__.py`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use salvatore::Hypergraph;
use std::time::Duration;

fn build(inputs: Vec<Vec<usize>>, output: Vec<usize>, dims: Vec<usize>) -> PyResult<Hypergraph> {
    let labels = (0..dims.len()).map(|i| i.to_string()).collect();
    Hypergraph::new(labels, dims, inputs, output).map_err(PyValueError::new_err)
}

/// Indices déjà numérotés 0..len(dims) par la couche Python. Rend (chemin SSA, flops, log10 flops,
/// log2 largeur, secondes). Le GIL est relâché pendant la recherche.
#[pyfunction]
#[pyo3(signature = (inputs, output, dims, time_budget, seed, max_width=None))]
#[allow(clippy::type_complexity)]
fn _optimize(
    py: Python<'_>,
    inputs: Vec<Vec<usize>>,
    output: Vec<usize>,
    dims: Vec<usize>,
    time_budget: f64,
    seed: u64,
    max_width: Option<f64>,
) -> PyResult<(Vec<(usize, usize)>, f64, f64, f64, f64)> {
    if !(time_budget.is_finite() && time_budget > 0.0) {
        return Err(PyValueError::new_err("time_budget must be a positive number of seconds"));
    }
    if max_width.is_some_and(|w| !w.is_finite()) {
        return Err(PyValueError::new_err("max_width must be finite"));
    }
    let g = build(inputs, output, dims)?;
    let budget = Duration::from_secs_f64(time_budget);
    let s = py
        .detach(|| salvatore::optimize(&g, budget, seed, max_width))
        .map_err(PyValueError::new_err)?;
    Ok((s.path, s.flops, s.log10_flops, s.log2_width, s.elapsed.as_secs_f64()))
}

/// Vérifie un chemin SSA et rend (flops, log10 flops, log2 largeur).
#[pyfunction]
fn _path_cost(inputs: Vec<Vec<usize>>, output: Vec<usize>, dims: Vec<usize>, path: Vec<(usize, usize)>) -> PyResult<(f64, f64, f64)> {
    let g = build(inputs, output, dims)?;
    let c = salvatore::path_cost(&g, &path).map_err(PyValueError::new_err)?;
    Ok((c.flops, c.log10_flops, c.log2_width))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(_path_cost, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
