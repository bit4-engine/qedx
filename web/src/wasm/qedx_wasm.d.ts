/* tslint:disable */
/* eslint-disable */

export class WasmTirSession {
    free(): void;
    [Symbol.dispose](): void;
    exec(cmd: string): string;
    exec_json(cmd: string): string;
    constructor();
    reset(): void;
}

export function wasm_chem_eq(kind: string, params: string): string;

export function wasm_equiv_detailed(lhs: string, rhs: string): string;

export function wasm_equiv_detailed_mode(lhs: string, rhs: string, strict_domain: boolean): string;

export function wasm_eval(expr: string): string;

export function wasm_eval_detailed(expr: string, verbosity: string): string;

export function wasm_expand(expr: string): string;

export function wasm_factor(poly_str: string, _var: string): string;

export function wasm_is_equiv(lhs: string, rhs: string): boolean;

export function wasm_matrix_op(op: string, matrix_a: string, extra_b: string): string;

export function wasm_numeric(kind: string, params: string): string;

export function wasm_partial_fractions(numer: string, denom: string, _var: string): string;

export function wasm_plot_implicit(expr: string, params_str: string, xmin: number, xmax: number, ymin: number, ymax: number, grid_n: number): string;

export function wasm_plot_parametric(x_expr: string, y_expr: string, params_str: string, tmin: number, tmax: number, samples: number): string;

export function wasm_plot_sample(expr: string, params_str: string, xmin: number, xmax: number, samples: number): string;

export function wasm_plot_surface_3d(expr: string, params_str: string, xmin: number, xmax: number, ymin: number, ymax: number, grid_n: number): string;

export function wasm_prove(kind: string, input: string): string;

export function wasm_score_prm(steps_text: string): string;

export function wasm_solve_complex(eq_str: string, _var: string): string;

export function wasm_solve_ode(kind: string, params: string): string;

export function wasm_solve_physics(target: string, givens: string): string;

export function wasm_version(): number;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmtirsession_free: (a: number, b: number) => void;
    readonly wasm_chem_eq: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasm_equiv_detailed: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasm_equiv_detailed_mode: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly wasm_eval: (a: number, b: number) => [number, number];
    readonly wasm_eval_detailed: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasm_expand: (a: number, b: number) => [number, number];
    readonly wasm_factor: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasm_is_equiv: (a: number, b: number, c: number, d: number) => number;
    readonly wasm_matrix_op: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly wasm_numeric: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasm_partial_fractions: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly wasm_plot_implicit: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number];
    readonly wasm_plot_parametric: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number];
    readonly wasm_plot_sample: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number];
    readonly wasm_plot_surface_3d: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number];
    readonly wasm_prove: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasm_score_prm: (a: number, b: number) => [number, number];
    readonly wasm_solve_complex: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasm_solve_ode: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasm_solve_physics: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasm_version: () => number;
    readonly wasmtirsession_exec: (a: number, b: number, c: number) => [number, number];
    readonly wasmtirsession_exec_json: (a: number, b: number, c: number) => [number, number];
    readonly wasmtirsession_new: () => number;
    readonly wasmtirsession_reset: (a: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
