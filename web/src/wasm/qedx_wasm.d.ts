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

export function wasm_equiv_detailed(lhs: string, rhs: string): string;

export function wasm_eval(expr: string): string;

export function wasm_eval_detailed(expr: string, verbosity: string): string;

export function wasm_factor(poly_str: string, _var: string): string;

export function wasm_is_equiv(lhs: string, rhs: string): boolean;

export function wasm_prove(kind: string, input: string): string;

export function wasm_score_prm(steps_text: string): string;

export function wasm_version(): number;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmtirsession_free: (a: number, b: number) => void;
    readonly wasm_equiv_detailed: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly wasm_eval: (a: number, b: number, c: number) => void;
    readonly wasm_eval_detailed: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly wasm_factor: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly wasm_is_equiv: (a: number, b: number, c: number, d: number) => number;
    readonly wasm_prove: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly wasm_score_prm: (a: number, b: number, c: number) => void;
    readonly wasm_version: () => number;
    readonly wasmtirsession_exec: (a: number, b: number, c: number, d: number) => void;
    readonly wasmtirsession_exec_json: (a: number, b: number, c: number, d: number) => void;
    readonly wasmtirsession_new: () => number;
    readonly wasmtirsession_reset: (a: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_add_to_stack_pointer: (a: number) => number;
    readonly __wbindgen_export: (a: number, b: number) => number;
    readonly __wbindgen_export2: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_export3: (a: number, b: number, c: number) => void;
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
