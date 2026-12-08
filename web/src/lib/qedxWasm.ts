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
  mode?: 'StrictDomain' | 'AlgebraicGeneric';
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

export interface PhysicsStepItem {
  law: string;
  solved_var: string;
  result: string;
}

export interface PhysicsPathItem {
  laws: string[];
  value_plain: string;
  value_latex: string;
  unit: string;
  steps: PhysicsStepItem[];
}

export interface SolvePhysicsResult {
  ok: boolean;
  error?: string;
  target?: string;
  paths?: PhysicsPathItem[];
}

export type SolveOdeResult =
  | {
      ok: true;
      kind: 'rlc';
      damping: string;
      alpha: string;
      omega0_sq: string;
      discriminant: string;
    }
  | {
      ok: true;
      kind: 'rc';
      tau_s: string;
      voltage_plain: string;
      voltage_latex: string;
      current_plain: string;
      current_latex: string;
    }
  | {
      ok: true;
      kind: 'sho';
      omega_plain: string;
      period_plain: string;
      position_plain: string;
      position_latex: string;
    }
  | {
      ok: false;
      error: string;
    };

export type ChemEqResult =
  | {
      ok: true;
      kind: 'ph-weak';
      ph: number;
      poh: number;
      h_plus_m: string;
    }
  | {
      ok: true;
      kind: 'gibbs';
      delta_g_kj_mol: number;
      delta_g_exact: string;
      spontaneity: string;
      regime: string;
      crossover_temp_k: string | null;
    }
  | {
      ok: true;
      kind: 'stoich';
      balanced: string;
      limiting: string;
      extent_mol: string;
      products: string[];
    }
  | {
      ok: false;
      error: string;
    };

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
  return timedCall(
    () => JSON.parse(rt.wasm.wasm_eval_detailed(expr, verbosity)) as EvalDetailedResult
  );
}

export function equivDetailed(
  rt: QedxRuntime,
  lhs: string,
  rhs: string
): { data: EquivDetailedResult; elapsedMs: number } {
  return equivDetailedMode(rt, lhs, rhs, true);
}

export function equivDetailedMode(
  rt: QedxRuntime,
  lhs: string,
  rhs: string,
  strictDomain: boolean
): { data: EquivDetailedResult; elapsedMs: number } {
  return timedCall(
    () => JSON.parse(rt.wasm.wasm_equiv_detailed_mode(lhs, rhs, strictDomain)) as EquivDetailedResult
  );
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

export function solvePhysics(
  rt: QedxRuntime,
  target: string,
  givens: string
): { data: SolvePhysicsResult; elapsedMs: number } {
  return timedCall(
    () => JSON.parse(rt.wasm.wasm_solve_physics(target, givens)) as SolvePhysicsResult
  );
}

export function solveOde(
  rt: QedxRuntime,
  kind: 'rlc' | 'rc' | 'sho',
  params: string
): { data: SolveOdeResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(rt.wasm.wasm_solve_ode(kind, params)) as SolveOdeResult);
}

export function solveChemEq(
  rt: QedxRuntime,
  kind: 'ph-weak' | 'gibbs' | 'stoich',
  params: string
): { data: ChemEqResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(rt.wasm.wasm_chem_eq(kind, params)) as ChemEqResult);
}

export function execTirJson(
  session: wasm.WasmTirSession,
  cmd: string
): { data: TirExecResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(session.exec_json(cmd)) as TirExecResult);
}

export type MatrixOpKind =
  | 'rref'
  | 'det'
  | 'inv'
  | 'transpose'
  | 'nullspace'
  | 'eig'
  | 'lu'
  | 'qr'
  | 'svd'
  | 'lstsq'
  | 'matmul'
  | 'linsolve';

export type MatrixOpResult =
  | {
      ok: true;
      op: 'rref';
      rows: number;
      cols: number;
      plain: string;
      latex: string;
      rank: number;
      pivots: number[];
      steps: string[];
    }
  | {
      ok: true;
      op: 'det';
      plain: string;
      latex: string;
    }
  | {
      ok: true;
      op: 'inv';
      invertible: boolean;
      rows?: number;
      cols?: number;
      plain: string;
      latex: string;
    }
  | {
      ok: true;
      op: 'transpose' | 'matmul';
      rows: number;
      cols: number;
      plain: string;
      latex: string;
    }
  | {
      ok: true;
      op: 'nullspace';
      dim: number;
      basis_plain: string[];
      basis_latex: string[];
    }
  | {
      ok: true;
      op: 'linsolve';
      status: 'unique' | 'infinite' | 'none';
      particular_plain: string | null;
      particular_latex: string | null;
      basis_plain: string[];
      basis_latex: string[];
    }
  | {
      ok: true;
      op: 'eig';
      status: 'roots' | 'no_real' | 'all_reals' | 'numeric_only';
      note?: string;
      char_poly_plain: string;
      char_poly_latex: string;
      eigenvalues_plain: string[];
      eigenvalues_latex: string[];
      eigenvectors?: {
        lambda_plain: string;
        lambda_latex: string;
        basis_plain: string[];
        basis_latex: string[];
      }[];
      numeric_eigenvalues?: [number, number][];
    }
  | {
      ok: true;
      op: 'lu';
      p: number[];
      l_plain: string;
      l_latex: string;
      u_plain: string;
      u_latex: string;
      det_approx: number;
    }
  | {
      ok: true;
      op: 'qr';
      q_plain: string;
      q_latex: string;
      r_plain: string;
      r_latex: string;
    }
  | {
      ok: true;
      op: 'svd';
      s: number[];
      u_plain: string;
      u_latex: string;
      vt_plain: string;
      vt_latex: string;
    }
  | {
      ok: true;
      op: 'lstsq';
      x: number[];
      residual_norm: number;
      rank: number;
    }
  | {
      ok: false;
      error: string;
      char_poly_plain?: string | null;
      char_poly_latex?: string | null;
    };

export interface ExpandResult {
  ok: boolean;
  error?: string;
  plain?: string;
  latex?: string;
}

export interface PartialFractionsResult {
  ok: boolean;
  error?: string;
  plain?: string;
  latex?: string;
  terms?: { power: number; plain: string; latex: string }[];
}

export interface SolveComplexResult {
  ok: boolean;
  error?: string;
  status?: 'roots' | 'all_reals' | 'no_solution';
  method?: string;
  roots_plain?: string[];
  roots_latex?: string[];
  steps?: string[];
}

export type NumericOpResult =
  | { ok: true; kind: 'nintegrate'; value: number }
  | { ok: true; kind: 'nroots'; roots: number[] }
  | { ok: true; kind: 'rk4_1'; points: [number, number][] }
  | { ok: true; kind: 'rk4_2'; points: [number, number, number][] }
  | {
      ok: true;
      kind: 'fft';
      n: number;
      bins: { k: number; re: number; im: number; mag: number; phase: number }[];
    }
  | {
      ok: true;
      kind: 'stats';
      count: number;
      mean: number;
      median: number;
      q1: number;
      q3: number;
      min: number;
      max: number;
      variance_pop: number;
      variance_sample: number;
      std_pop: number;
      std_sample: number;
    }
  | {
      ok: true;
      kind: 'linreg';
      slope: number;
      intercept: number;
      r: number;
      r_squared: number;
      rmse: number;
    }
  | {
      ok: true;
      kind: 'normal_cdf';
      x: number;
      mu: number;
      sigma: number;
      erf: number;
      pdf: number;
      cdf: number;
    }
  | { ok: false; error: string };

export interface PlotSampleResult {
  ok: boolean;
  error?: string;
  latex?: string;
  free_params?: string[];
  segments?: [number, number][][];
  roots?: number[];
  extrema?: [number, number][];
  poles?: number[];
  holes?: [number, number][];
}

export interface ImplicitPlotResult {
  ok: boolean;
  error?: string;
  latex?: string;
  free_params?: string[];
  segments?: [number, number, number, number][];
}

export interface Surface3DResult {
  ok: boolean;
  error?: string;
  latex?: string;
  free_params?: string[];
  nx?: number;
  ny?: number;
  xs?: number[];
  ys?: number[];
  zs?: (number | null)[];
  z_min?: number;
  z_max?: number;
}

export interface ParametricPlotResult {
  ok: boolean;
  error?: string;
  x_latex?: string;
  y_latex?: string;
  free_params?: string[];
  segments?: [number, number][][];
}

export function matrixOp(
  rt: QedxRuntime,
  op: MatrixOpKind,
  matrixA: string,
  extraB = ''
): { data: MatrixOpResult; elapsedMs: number } {
  return timedCall(
    () => JSON.parse(rt.wasm.wasm_matrix_op(op, matrixA, extraB)) as MatrixOpResult
  );
}

export function expandExprWasm(
  rt: QedxRuntime,
  expr: string
): { data: ExpandResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(rt.wasm.wasm_expand(expr)) as ExpandResult);
}

export function partialFractionsWasm(
  rt: QedxRuntime,
  numer: string,
  denom: string,
  varName = 'x'
): { data: PartialFractionsResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(rt.wasm.wasm_partial_fractions(numer, denom, varName)) as PartialFractionsResult
  );
}

export function solveComplexWasm(
  rt: QedxRuntime,
  eqStr: string,
  varName = 'x'
): { data: SolveComplexResult; elapsedMs: number } {
  return timedCall(
    () => JSON.parse(rt.wasm.wasm_solve_complex(eqStr, varName)) as SolveComplexResult
  );
}

export type NumericOpKind =
  | 'nintegrate'
  | 'nroots'
  | 'rk4_1'
  | 'rk4_2'
  | 'fft'
  | 'stats'
  | 'linreg'
  | 'normal_cdf';

export function numericOp(
  rt: QedxRuntime,
  kind: NumericOpKind,
  params: string
): { data: NumericOpResult; elapsedMs: number } {
  return timedCall(() => JSON.parse(rt.wasm.wasm_numeric(kind, params)) as NumericOpResult);
}

export function samplePlot2d(
  rt: QedxRuntime,
  expr: string,
  paramsStr: string,
  xmin: number,
  xmax: number,
  samples = 360
): { data: PlotSampleResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_plot_sample(expr, paramsStr, xmin, xmax, samples)
      ) as PlotSampleResult
  );
}

export function sampleImplicit2d(
  rt: QedxRuntime,
  expr: string,
  paramsStr: string,
  xmin: number,
  xmax: number,
  ymin: number,
  ymax: number,
  gridN = 72
): { data: ImplicitPlotResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_plot_implicit(expr, paramsStr, xmin, xmax, ymin, ymax, gridN)
      ) as ImplicitPlotResult
  );
}

export function sampleSurface3d(
  rt: QedxRuntime,
  expr: string,
  paramsStr: string,
  xmin: number,
  xmax: number,
  ymin: number,
  ymax: number,
  gridN = 28
): { data: Surface3DResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_plot_surface_3d(expr, paramsStr, xmin, xmax, ymin, ymax, gridN)
      ) as Surface3DResult
  );
}

export function sampleParametric2d(
  rt: QedxRuntime,
  xExpr: string,
  yExpr: string,
  paramsStr: string,
  tmin: number,
  tmax: number,
  samples = 360
): { data: ParametricPlotResult; elapsedMs: number } {
  return timedCall(
    () =>
      JSON.parse(
        rt.wasm.wasm_plot_parametric(xExpr, yExpr, paramsStr, tmin, tmax, samples)
      ) as ParametricPlotResult
  );
}
