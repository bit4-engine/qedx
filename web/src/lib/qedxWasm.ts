import init, * as wasm from '../wasm/qedx_wasm.js';
import wasmUrl from '../wasm/qedx_wasm_bg.wasm?url';

export interface StepItem {
  id: number;
  rule: string;
  before_plain: string;
  before_latex: string;
  after_plain: string;
  after_latex: string;
  note: string;
  cost: number;
}

export interface EvalDetailedResult {
  ok: boolean;
  error?: string;
  root_plain?: string;
  root_latex?: string;
  final_plain?: string;
  final_latex?: string;
  verified?: boolean;
  verify_error?: string | null;
  total_steps?: number;
  steps?: StepItem[];
  constraints?: string[];
}

export interface EquivDetailedResult {
  equivalent: boolean;
  method: string;
  status: 'Equivalent' | 'NotEquivalent' | 'Indeterminate';
  detail: string;
  lhs_latex: string;
  rhs_latex: string;
}

export interface PrmStepResult {
  step_index: number;
  from: string;
  to: string;
  soundness: number;
  progress: number;
  bridgeability: number;
  error_kind: string;
  note: string;
}

export interface PrmReportResult {
  overall_score: number;
  first_error_step: number | null;
  steps: PrmStepResult[];
}

export type ProveResult =
  | {
      ok: true;
      kind: 'prop';
      valid: boolean;
      steps: string[];
      atoms: string[];
      counterexample: [string, boolean][];
      note: string;
    }
  | {
      ok: true;
      kind: 'sos';
      valid: boolean;
      explanation: string;
      certificate: string | null;
      counterexample: string | null;
      value: string | null;
    }
  | {
      ok: true;
      kind: 'induction';
      valid: boolean;
      base_case_note: string;
      inductive_step_note: string;
      counterexample_n: number | null;
    }
  | {
      ok: false;
      error: string;
    };

export interface TirExecResult {
  ok: boolean;
  raw: string;
  value: string;
  error_code: string | null;
  latex: string | null;
  bindings: [string, string][];
}

export interface QedxRuntime {
  initMs: number;
  version: number;
  wasm: typeof wasm;
}

let runtimePromise: Promise<QedxRuntime> | null = null;

export async function loadQedxWasm(): Promise<QedxRuntime> {
  if (typeof window === 'undefined') {
    throw new Error('qedx WASM runtime can only be initialized in the browser.');
  }
  if (!runtimePromise) {
    runtimePromise = (async () => {
      const t0 = performance.now();
      await init({ module_or_path: wasmUrl });
      const initMs = performance.now() - t0;
      const version = wasm.wasm_version();
      return { initMs, version, wasm };
    })();
  }
  return runtimePromise;
}

export function timedCall<T>(fn: () => T): { data: T; elapsedMs: number } {
  const t0 = performance.now();
  const data = fn();
  return { data, elapsedMs: performance.now() - t0 };
}

export function evalDetailed(
  rt: QedxRuntime,
  expr: string,
  verbosity: 'compact' | 'standard' | 'pedagogic'
): { data: EvalDetailedResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(rt.wasm.wasm_eval_detailed(expr, verbosity)) as EvalDetailedResult);
}

export function equivDetailed(
  rt: QedxRuntime,
  lhs: string,
  rhs: string
): { data: EquivDetailedResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(rt.wasm.wasm_equiv_detailed(lhs, rhs)) as EquivDetailedResult);
}

export function scorePrm(
  rt: QedxRuntime,
  stepsText: string
): { data: PrmReportResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(rt.wasm.wasm_score_prm(stepsText)) as PrmReportResult);
}

export function proveStatement(
  rt: QedxRuntime,
  kind: 'prop' | 'sos' | 'induction',
  input: string
): { data: ProveResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(rt.wasm.wasm_prove(kind, input)) as ProveResult);
}

export function execTirJson(
  session: wasm.WasmTirSession,
  cmd: string
): { data: TirExecResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(session.exec_json(cmd)) as TirExecResult);
}
