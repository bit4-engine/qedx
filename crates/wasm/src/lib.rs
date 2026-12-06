#![warn(clippy::all)]

//! Browser WASM runtime (`qedx-wasm`, v0.1c) exposing stateful Bit4 `<c>...</c>` TIR execution.

pub mod api;
pub mod tir;

use wasm_bindgen::prelude::*;

pub use qedx_core::{Budget, ExprArena, simplify, verify_graph};
pub use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
pub use qedx_units::{convert_rat, lookup_unit};
pub use tir::TirSession;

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
