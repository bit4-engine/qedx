#![warn(clippy::all)]

//! Browser WASM runtime (`qedx-wasm`, v0.1c) exposing stateful Bit4 `<c>...</c>` TIR execution.

pub mod api;
pub mod grad_tir;
pub mod matrix_api;
pub mod tir;

use wasm_bindgen::prelude::*;

pub use qedx_core::{Budget, ExprArena, simplify, verify_graph};
pub use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
pub use qedx_units::{convert_rat, lookup_unit};
pub use tir::{TirSession, TirValue};

#[wasm_bindgen]
pub struct WasmTirSession {
    inner: TirSession,
}

#[wasm_bindgen]
impl WasmTirSession {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: TirSession::new(),
        }
    }

    pub fn exec(&mut self, cmd: &str) -> String {
        self.inner.exec(cmd)
    }

    pub fn exec_json(&mut self, cmd: &str) -> String {
        api::tir_exec_json(&mut self.inner, cmd)
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

impl Default for WasmTirSession {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
pub fn wasm_eval(expr: &str) -> String {
    let mut sess = TirSession::new();
    sess.exec(expr)
}

#[wasm_bindgen]
pub fn wasm_is_equiv(lhs: &str, rhs: &str) -> bool {
    let mut budget = Budget::default_wasm();
    qedx_verify::is_equiv_str(lhs, rhs, &mut budget).equivalent
}

#[wasm_bindgen]
pub fn wasm_version() -> u32 {
    1
}

#[wasm_bindgen]
pub fn wasm_eval_detailed(expr: &str, verbosity: &str) -> String {
    api::eval_detailed_json(expr, verbosity)
}

#[wasm_bindgen]
pub fn wasm_equiv_detailed(lhs: &str, rhs: &str) -> String {
    api::equiv_detailed_json(lhs, rhs)
}

#[wasm_bindgen]
pub fn wasm_equiv_detailed_mode(lhs: &str, rhs: &str, strict_domain: bool) -> String {
    api::equiv_detailed_json_mode(lhs, rhs, strict_domain)
}

#[wasm_bindgen]
pub fn wasm_solve_physics(target: &str, givens: &str) -> String {
    api::solve_physics_json(target, givens)
}

#[wasm_bindgen]
pub fn wasm_solve_ode(kind: &str, params: &str) -> String {
    api::solve_ode_json(kind, params)
}

#[wasm_bindgen]
pub fn wasm_chem_eq(kind: &str, params: &str) -> String {
    api::chem_eq_json(kind, params)
}

#[wasm_bindgen]
pub fn wasm_score_prm(steps_text: &str) -> String {
    api::score_prm_json(steps_text)
}

#[wasm_bindgen]
pub fn wasm_prove(kind: &str, input: &str) -> String {
    api::prove_json(kind, input)
}

#[wasm_bindgen]
pub fn wasm_factor(poly_str: &str, var: &str) -> String {
    api::factor_json(poly_str, var)
}

#[wasm_bindgen]
pub fn wasm_matrix_op(op: &str, matrix_a: &str, extra_b: &str) -> String {
    matrix_api::matrix_op_json(op, matrix_a, extra_b)
}

#[wasm_bindgen]
pub fn wasm_expand(expr: &str) -> String {
    api::expand_json(expr)
}

#[wasm_bindgen]
pub fn wasm_partial_fractions(numer: &str, denom: &str, var: &str) -> String {
    api::partial_fractions_json(numer, denom, var)
}

#[wasm_bindgen]
pub fn wasm_solve_complex(eq_str: &str, var: &str) -> String {
    api::solve_complex_json(eq_str, var)
}

#[wasm_bindgen]
pub fn wasm_numeric(kind: &str, params: &str) -> String {
    api::numeric_json(kind, params)
}

#[wasm_bindgen]
pub fn wasm_plot_sample(
    expr: &str,
    params_str: &str,
    xmin: f64,
    xmax: f64,
    samples: usize,
) -> String {
    api::plot_sample_json(expr, params_str, xmin, xmax, samples)
}

#[wasm_bindgen]
pub fn wasm_plot_implicit(
    expr: &str,
    params_str: &str,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    grid_n: usize,
) -> String {
    api::plot_implicit_json(expr, params_str, xmin, xmax, ymin, ymax, grid_n)
}

#[wasm_bindgen]
pub fn wasm_plot_surface_3d(
    expr: &str,
    params_str: &str,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    grid_n: usize,
) -> String {
    api::plot_surface_3d_json(expr, params_str, xmin, xmax, ymin, ymax, grid_n)
}

#[wasm_bindgen]
pub fn wasm_plot_parametric(
    x_expr: &str,
    y_expr: &str,
    params_str: &str,
    tmin: f64,
    tmax: f64,
    samples: usize,
) -> String {
    api::plot_parametric_json(x_expr, y_expr, params_str, tmin, tmax, samples)
}
