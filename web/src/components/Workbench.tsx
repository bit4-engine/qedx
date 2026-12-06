import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FlaskConical,
  GitBranch,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Terminal,
  XCircle,
} from 'lucide-react';
import type { WasmTirSession } from '../wasm/qedx_wasm.js';
import {
  equivDetailed,
  evalDetailed,
  execTirJson,
  loadQedxWasm,
  proveStatement,
  scorePrm,
  type EquivDetailedResult,
  type EvalDetailedResult,
  type PrmReportResult,
  type ProveResult,
  type QedxRuntime,
  type TirExecResult,
} from '../lib/qedxWasm';
import { MathTex } from './MathTex';

type WorkbenchTab = 'tir' | 'stepgraph' | 'rlvr' | 'proofs';

interface TirEntry {
  id: number;
  cmd: string;
  result: TirExecResult;
  elapsedMs: number;
}

const TIR_PRESETS: { category: string; label: string; cmd: string }[] = [
  { category: 'Algebra', label: 'Bind e1', cmd: 'e1 = 3*x^2 - 7*x + 2' },
  { category: 'Algebra', label: 'Solve e1 = 0', cmd: 'solve(e1 = 0, x)' },
  { category: 'Algebra', label: 'Factor x^4 - 1', cmd: 'factor(x^4 - 1, x)' },
  { category: 'Calculus', label: 'd/dx (x^3 sin x)', cmd: 'diff(x^3*sin(x), x)' },
  { category: 'Calculus', label: '∫ 2x exp(x²)', cmd: 'integrate(2*x*exp(x^2), x)' },
  { category: 'Calculus', label: 'lim (1-cos x)/x²', cmd: 'limit((1 - cos(x))/x^2, x, 0)' },
  { category: 'Calculus', label: 'Taylor exp(x)', cmd: 'taylor(exp(x), x, 0, 4)' },
  {
    category: 'Chemistry',
    label: 'Permanganate Redox',
    cmd: 'balance(MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O)',
  },
  { category: 'Physics', label: '72 km/h → m/s', cmd: 'convert(72, km/h, m/s)' },
  {
    category: 'Physics',
    label: 'Dimcheck F = ma',
    cmd: 'dimcheck(F = m*a, F=force;m=mass;a=accel)',
  },
  {
    category: 'Error Guard',
    label: 'Mismatch (m → s)',
    cmd: 'convert(10, m, s)',
  },
];

const STEPGRAPH_PRESETS = [
  { label: 'Zero-Drift Rationals', expr: '(2*x + 3*x) + 0 + 1/10 + 2/10' },
  { label: 'Trig & Log Identity', expr: 'sin(pi/6)^2 + cos(pi/6)^2 + ln(e^3)' },
  { label: 'Power Domain Check', expr: '(x^2 * x^3) / x + 0' },
];

const EQUIV_PRESETS = [
  {
    label: 'Anti-Hacking: √(x²) ≠ x',
    lhs: 'sqrt(x^2)',
    rhs: 'x',
  },
  {
    label: 'Rational Cancellation',
    lhs: '(x^2 - 1)/(x - 1)',
    rhs: 'x + 1',
  },
  {
    label: 'Binomial Expansion',
    lhs: '(x + 1)^2',
    rhs: 'x^2 + 2*x + 1',
  },
  {
    label: 'Trig Pythagorean',
    lhs: 'sin(x)^2 + cos(x)^2',
    rhs: '1',
  },
];

const PRM_PRESETS = [
  {
    label: 'Subtle Error at Step 2',
    trace: '(x + 1)^2\nx^2 + 2*x + 1\nx^2 + 2*x + 2',
  },
  {
    label: 'Valid Algebraic Chain',
    trace: '(x + 2)*(x - 2)\nx^2 - 2*x + 2*x - 4\nx^2 - 4',
  },
  {
    label: 'Sign Flip Error',
    trace: '3*(x - 2) + 5\n3*x - 6 + 5\n3*x + 1',
  },
];

const PROOF_PRESETS: Record<
  'prop' | 'sos' | 'induction',
  { label: string; input: string }[]
> = {
  prop: [
    { label: 'Hypothetical Syllogism (Valid)', input: 'P -> Q, Q -> R |- P -> R' },
    { label: 'Converse Fallacy (Refuted)', input: 'P -> Q |- Q -> P' },
    { label: "De Morgan's Law (Valid)", input: '|- !(P & Q) <-> (!P | !Q)' },
  ],
  sos: [
    { label: 'Quartic SOS (Proved ≥ 0)', input: 'x^4 - 2*x^2 + 2' },
    { label: 'Indefinite Quadratic (Refuted)', input: 'x^2 - 2*x' },
    { label: 'Shifted Square (Proved ≥ 0)', input: 'x^2 - 4*x + 5' },
  ],
  induction: [
    { label: 'Odd Sum ∑(2k-1) = n² (Valid)', input: '2*k - 1 || n^2' },
    { label: 'False Closed Form ∑k = n² (Refuted)', input: 'k || n^2' },
    { label: 'Sum of Squares (Valid)', input: 'k^2 || (n*(n + 1)*(2*n + 1))/6' },
  ],
};

function fmtMs(ms: number | null): string {
  if (ms === null) return '—';
  if (ms < 0.01) return '< 0.01 ms';
  return `${ms.toFixed(2)} ms`;
}

export const Workbench: React.FC = () => {
  const [rt, setRt] = useState<QedxRuntime | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<WorkbenchTab>('tir');
  const [lastCallMs, setLastCallMs] = useState<number | null>(null);

  // Tab 1: TIR Notebook
  const sessionRef = useRef<WasmTirSession | null>(null);
  const nextEntryId = useRef(1);
  const [tirCmd, setTirCmd] = useState('integrate(2*x*exp(x^2), x)');
  const [tirHistory, setTirHistory] = useState<TirEntry[]>([]);
  const [tirBindings, setTirBindings] = useState<[string, string][]>([]);

  // Tab 2: StepGraph
  const [sgExpr, setSgExpr] = useState(STEPGRAPH_PRESETS[0].expr);
  const [sgVerbosity, setSgVerbosity] = useState<'compact' | 'standard' | 'pedagogic'>('standard');
  const [sgResult, setSgResult] = useState<EvalDetailedResult | null>(null);

  // Tab 3: RLVR & PRM
  const [eqLhs, setEqLhs] = useState('sqrt(x^2)');
  const [eqRhs, setEqRhs] = useState('x');
  const [eqResult, setEqResult] = useState<EquivDetailedResult | null>(null);
  const [prmTrace, setPrmTrace] = useState(PRM_PRESETS[0].trace);
  const [prmResult, setPrmResult] = useState<PrmReportResult | null>(null);

  // Tab 4: Formal Proofs
  const [proofKind, setProofKind] = useState<'prop' | 'sos' | 'induction'>('sos');
  const [proofInput, setProofInput] = useState(PROOF_PRESETS.sos[0].input);
  const [proofResult, setProofResult] = useState<ProveResult | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadQedxWasm()
      .then((runtime) => {
        if (cancelled) return;
        setRt(runtime);
        const sess = new runtime.wasm.WasmTirSession();
        sessionRef.current = sess;

        // Pre-populate TIR session with representative STEM commands.
        const initialCmds = [
          'e1 = 3*x^2 - 7*x + 2',
          'solve(e1 = 0, x)',
          'balance(MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O)',
        ];
        const initialEntries: TirEntry[] = [];
        let lastBindings: [string, string][] = [];
        let latestMs = 0;
        for (const cmd of initialCmds) {
          const { data, elapsedMs } = execTirJson(sess, cmd);
          latestMs = elapsedMs;
          lastBindings = data.bindings;
          initialEntries.push({
            id: nextEntryId.current++,
            cmd,
            result: data,
            elapsedMs,
          });
        }
        setTirHistory(initialEntries.reverse());
        setTirBindings(lastBindings);
        setLastCallMs(latestMs);

        // Pre-populate secondary tabs so switching tabs is instantaneous.
        setSgResult(evalDetailed(runtime, STEPGRAPH_PRESETS[0].expr, 'standard').data);
        setEqResult(equivDetailed(runtime, 'sqrt(x^2)', 'x').data);
        setPrmResult(scorePrm(runtime, PRM_PRESETS[0].trace).data);
        setProofResult(proveStatement(runtime, 'sos', PROOF_PRESETS.sos[0].input).data);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setLoadError(err instanceof Error ? err.message : String(err));
      });

    return () => {
      cancelled = true;
      sessionRef.current?.free();
      sessionRef.current = null;
    };
  }, []);

  const runTirCommand = (cmdOverride?: string) => {
    const sess = sessionRef.current;
    if (!sess) return;
    const raw = (cmdOverride ?? tirCmd).trim();
    if (!raw) return;
    if (cmdOverride) setTirCmd(cmdOverride);
    const { data, elapsedMs } = execTirJson(sess, raw);
    setTirHistory((prev) => [
      { id: nextEntryId.current++, cmd: raw, result: data, elapsedMs },
      ...prev,
    ]);
    setTirBindings(data.bindings);
    setLastCallMs(elapsedMs);
  };

  const resetTirSession = () => {
    const sess = sessionRef.current;
    if (!sess) return;
    sess.reset();
    setTirHistory([]);
    setTirBindings([]);
  };

  const runStepGraph = (exprOverride?: string, verbOverride?: 'compact' | 'standard' | 'pedagogic') => {
    if (!rt) return;
    const expr = exprOverride ?? sgExpr;
    const verb = verbOverride ?? sgVerbosity;
    if (exprOverride !== undefined) setSgExpr(exprOverride);
    if (verbOverride !== undefined) setSgVerbosity(verbOverride);
    const { data, elapsedMs } = evalDetailed(rt, expr, verb);
    setSgResult(data);
    setLastCallMs(elapsedMs);
  };

  const runEquiv = (lhsOverride?: string, rhsOverride?: string) => {
    if (!rt) return;
    const l = lhsOverride ?? eqLhs;
    const r = rhsOverride ?? eqRhs;
    if (lhsOverride !== undefined) setEqLhs(lhsOverride);
    if (rhsOverride !== undefined) setEqRhs(rhsOverride);
    const { data, elapsedMs } = equivDetailed(rt, l, r);
    setEqResult(data);
    setLastCallMs(elapsedMs);
  };

  const runPrm = (traceOverride?: string) => {
    if (!rt) return;
    const tr = traceOverride ?? prmTrace;
    if (traceOverride !== undefined) setPrmTrace(traceOverride);
    const { data, elapsedMs } = scorePrm(rt, tr);
    setPrmResult(data);
    setLastCallMs(elapsedMs);
  };

  const runProof = (kindOverride?: 'prop' | 'sos' | 'induction', inputOverride?: string) => {
    if (!rt) return;
    const k = kindOverride ?? proofKind;
    const inp = inputOverride ?? proofInput;
    if (kindOverride !== undefined) setProofKind(kindOverride);
    if (inputOverride !== undefined) setProofInput(inputOverride);
    const { data, elapsedMs } = proveStatement(rt, k, inp);
    setProofResult(data);
    setLastCallMs(elapsedMs);
  };

  return (
    <div className="rounded-xl border border-[var(--border-hair)] bg-[var(--surface)] shadow-sm overflow-hidden">
      {/* Live Runtime Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border-hair)] bg-[var(--surface-muted)]">
        <div className="flex items-center gap-2.5">
          <span
            className={`inline-flex h-2.5 w-2.5 rounded-full ${
              loadError
                ? 'bg-[var(--crimson)]'
                : rt
                ? 'bg-[var(--emerald)]'
                : 'bg-[var(--amber)] animate-pulse'
            }`}
          />
          <span className="text-xs font-medium text-[var(--ink)]">
            {loadError
              ? `WASM Load Error: ${loadError}`
              : rt
              ? `WASM Ready · Initialized in ${rt.initMs.toFixed(1)} ms`
              : 'Loading qedx_wasm_bg.wasm (~141 KiB gzipped)...'}
          </span>
          <span className="hidden sm:inline-flex items-center gap-1 rounded-full border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-0.5 text-[11px] font-mono-code text-[var(--ink-muted)]">
            <Cpu className="w-3 h-3" /> Client-Side Zero-Backend
          </span>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono-code text-[var(--ink-muted)]">
          <span>Last WASM call:</span>
          <span
            data-testid="wasm-latency"
            className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-0.5 text-[var(--ink)] font-medium"
          >
            {fmtMs(lastCallMs)}
          </span>
        </div>
      </div>

      {/* Tab Bar */}
      <div
        role="tablist"
        aria-label="qedx WASM Workbench Modes"
        className="flex flex-wrap gap-1 border-b border-[var(--border-hair)] bg-[var(--paper)] px-4 pt-2.5"
      >
        {[
          { id: 'tir' as const, label: 'TIR Notebook (<c>)', icon: Terminal },
          { id: 'stepgraph' as const, label: 'StepGraph & ProofKernel', icon: GitBranch },
          { id: 'rlvr' as const, label: 'RLVR & 3-Axis PRM', icon: ShieldCheck },
          { id: 'proofs' as const, label: 'Formal Proofs', icon: Sparkles },
        ].map(({ id, label, icon: Icon }) => {
          const isActive = activeTab === id;
          return (
            <button
              key={id}
              role="tab"
              aria-selected={isActive}
              type="button"
              onClick={() => setActiveTab(id)}
              className={`inline-flex items-center gap-1.5 px-3.5 py-2 text-xs sm:text-sm font-medium border-b-2 transition-colors cursor-pointer -mb-px ${
                isActive
                  ? 'border-[var(--cobalt)] text-[var(--cobalt)] bg-[var(--surface)] rounded-t-md border-t border-x border-t-[var(--border-hair)] border-x-[var(--border-hair)]'
                  : 'border-transparent text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {label}
            </button>
          );
        })}
      </div>

      {/* Tab Content */}
      <div className="p-4 sm:p-6">
        {/* TAB 1: TIR NOTEBOOK */}
        {activeTab === 'tir' && (
          <div className="space-y-4">
            <div className="flex flex-col sm:flex-row gap-2">
              <div className="relative flex-1">
                <span className="absolute left-3 top-1/2 -translate-y-1/2 font-mono-code text-xs text-[var(--ink-muted)] select-none">
                  &lt;c&gt;
                </span>
                <input
                  type="text"
                  value={tirCmd}
                  onChange={(e) => setTirCmd(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') runTirCommand();
                  }}
                  aria-label="TIR command input"
                  placeholder="solve(3*x^2 - 7*x + 2 = 0, x)"
                  className="w-full rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] pl-11 pr-11 py-2.5 text-sm font-mono-code text-[var(--ink)] focus:outline-none focus:ring-2 focus:ring-[var(--cobalt)]/30 focus:border-[var(--cobalt)]"
                />
                <span className="absolute right-3 top-1/2 -translate-y-1/2 font-mono-code text-xs text-[var(--ink-muted)] select-none">
                  &lt;/c&gt;
                </span>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={!rt}
                  onClick={() => runTirCommand()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-[var(--cobalt)] px-4 py-2.5 text-sm font-medium text-white hover:bg-[#1e3a8a] disabled:opacity-50 transition-colors cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" /> Execute
                </button>
                <button
                  type="button"
                  disabled={!rt}
                  onClick={resetTirSession}
                  title="Reset session bindings & trace"
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-2.5 text-sm font-medium text-[var(--ink-muted)] hover:text-[var(--ink)] hover:bg-[var(--surface-muted)] transition-colors cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" /> Reset
                </button>
              </div>
            </div>

            {/* Presets */}
            <div className="flex flex-wrap gap-1.5">
              {TIR_PRESETS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  disabled={!rt}
                  onClick={() => runTirCommand(p.cmd)}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-1 text-xs text-[var(--ink)] hover:border-[var(--cobalt)] hover:text-[var(--cobalt)] transition-colors cursor-pointer"
                >
                  <span className="text-[10px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
                    {p.category}
                  </span>
                  <span>{p.label}</span>
                </button>
              ))}
            </div>

            {/* Active Bindings */}
            {tirBindings.length > 0 && (
              <div className="flex flex-wrap items-center gap-2 rounded-lg border border-[var(--border-hair)] bg-[var(--surface-muted)] px-3 py-2 text-xs">
                <span className="font-semibold text-[var(--ink-muted)] uppercase tracking-wider text-[11px]">
                  Session Bindings:
                </span>
                {tirBindings.map(([k, v]) => (
                  <span
                    key={k}
                    className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-0.5 font-mono-code text-[var(--ink)]"
                  >
                    {k} = {v}
                  </span>
                ))}
              </div>
            )}

            {/* Execution History */}
            <div className="space-y-2.5 max-h-[380px] overflow-y-auto pr-1">
              {tirHistory.length === 0 ? (
                <div className="rounded-lg border border-dashed border-[var(--border-hair)] p-6 text-center text-sm text-[var(--ink-muted)]">
                  Session reset. Run a command or click a preset above to execute locally in WebAssembly.
                </div>
              ) : (
                tirHistory.map((item) => (
                  <div
                    key={item.id}
                    className="rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] p-3.5 space-y-2"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <code className="font-mono-code text-[var(--ink)] font-medium">
                        &lt;c&gt;{item.cmd}&lt;/c&gt;
                      </code>
                      <div className="flex items-center gap-2">
                        {item.result.ok ? (
                          <span className="inline-flex items-center gap-1 text-[var(--emerald)] font-medium">
                            <CheckCircle2 className="w-3.5 h-3.5" /> Exact Result
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-[var(--crimson)] font-medium">
                            <AlertTriangle className="w-3.5 h-3.5" /> {item.result.error_code ?? 'Error'}
                          </span>
                        )}
                        <span className="font-mono-code text-[var(--ink-muted)]">
                          {fmtMs(item.elapsedMs)}
                        </span>
                      </div>
                    </div>

                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-2">
                      <code
                        className={`font-mono-code text-xs sm:text-sm break-all ${
                          item.result.ok ? 'text-[var(--ink)]' : 'text-[var(--crimson)]'
                        }`}
                      >
                        {item.result.raw}
                      </code>
                      {item.result.latex && (
                        <div className="sm:pl-4 sm:border-l border-[var(--border-hair)] text-[var(--ink)]">
                          <MathTex tex={item.result.latex} />
                        </div>
                      )}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* TAB 2: STEPGRAPH & PROOFKERNEL */}
        {activeTab === 'stepgraph' && (
          <div className="space-y-4">
            <div className="flex flex-col lg:flex-row gap-2">
              <input
                type="text"
                value={sgExpr}
                onChange={(e) => setSgExpr(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') runStepGraph();
                }}
                aria-label="Expression for StepGraph"
                className="flex-1 rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] px-3.5 py-2.5 text-sm font-mono-code text-[var(--ink)] focus:outline-none focus:ring-2 focus:ring-[var(--cobalt)]/30"
              />
              <div className="flex flex-wrap items-center gap-2">
                <div className="inline-flex rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] p-0.5">
                  {(['compact', 'standard', 'pedagogic'] as const).map((v) => (
                    <button
                      key={v}
                      type="button"
                      onClick={() => runStepGraph(undefined, v)}
                      className={`px-3 py-1.5 text-xs font-medium capitalize rounded-md transition-colors cursor-pointer ${
                        sgVerbosity === v
                          ? 'bg-[var(--surface)] text-[var(--cobalt)] shadow-2xs border border-[var(--border-hair)]'
                          : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                      }`}
                    >
                      {v}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  disabled={!rt}
                  onClick={() => runStepGraph()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--cobalt)] px-4 py-2.5 text-sm font-medium text-white hover:bg-[#1e3a8a] disabled:opacity-50 cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" /> Trace
                </button>
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {STEPGRAPH_PRESETS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => runStepGraph(p.expr)}
                  className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-1 text-xs text-[var(--ink)] hover:border-[var(--cobalt)] hover:text-[var(--cobalt)] cursor-pointer"
                >
                  {p.label}
                </button>
              ))}
            </div>

            {sgResult && (
              <div className="space-y-3">
                {!sgResult.ok ? (
                  <div className="rounded-lg border border-[var(--crimson)]/30 bg-red-50/60 p-3 text-sm text-[var(--crimson)]">
                    {sgResult.error}
                  </div>
                ) : (
                  <>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                      <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] p-3">
                        <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
                          Input Expression
                        </div>
                        <div className="mt-1">
                          <MathTex tex={sgResult.root_latex ?? ''} displayMode />
                        </div>
                      </div>
                      <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] p-3">
                        <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
                          Canonical Exact Form
                        </div>
                        <div className="mt-1 text-[var(--cobalt)]">
                          <MathTex tex={sgResult.final_latex ?? ''} displayMode />
                        </div>
                      </div>
                      <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] p-3 flex flex-col justify-between">
                        <div className="text-[11px] uppercase tracking-wider font-semibold text-[var(--ink-muted)]">
                          ProofKernel Verification
                        </div>
                        <div className="mt-2 flex items-center justify-between">
                          {sgResult.verified ? (
                            <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-[var(--emerald)]">
                              <ShieldCheck className="w-4 h-4" /> ProofKernel Verified
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-[var(--crimson)]">
                              <XCircle className="w-4 h-4" /> Kernel Rejected
                            </span>
                          )}
                          <span className="text-xs font-mono-code text-[var(--ink-muted)]">
                            {sgResult.steps?.length ?? 0}/{sgResult.total_steps ?? 0} steps
                          </span>
                        </div>
                      </div>
                    </div>

                    {sgResult.constraints && sgResult.constraints.length > 0 && (
                      <div className="flex flex-wrap items-center gap-2 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2 text-xs text-[var(--amber)]">
                        <span className="font-semibold">Recorded Side-Conditions:</span>
                        {sgResult.constraints.map((c) => (
                          <code key={c} className="rounded bg-white px-2 py-0.5 border border-amber-200 font-mono-code">
                            {c}
                          </code>
                        ))}
                      </div>
                    )}

                    <div className="overflow-x-auto rounded-lg border border-[var(--border-hair)]">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-[var(--surface-muted)] text-[var(--ink-muted)] uppercase tracking-wider text-[11px]">
                          <tr>
                            <th className="px-3 py-2">#</th>
                            <th className="px-3 py-2">RuleId</th>
                            <th className="px-3 py-2">Before</th>
                            <th className="px-3 py-2">After</th>
                            <th className="px-3 py-2">Note</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-hair)] bg-[var(--surface)]">
                          {(sgResult.steps ?? []).length === 0 ? (
                            <tr>
                              <td colSpan={5} className="px-3 py-4 text-center text-[var(--ink-muted)]">
                                No displayed micro-steps at <code className="font-mono-code">{sgVerbosity}</code> verbosity. Switch to <strong>Pedagogic</strong> to inspect canonicalization steps.
                              </td>
                            </tr>
                          ) : (
                            sgResult.steps?.map((s) => (
                              <tr key={s.id} className="hover:bg-[var(--paper)]/70">
                                <td className="px-3 py-2 font-mono-code text-[var(--ink-muted)]">{s.id}</td>
                                <td className="px-3 py-2">
                                  <span className="rounded bg-[var(--surface-muted)] border border-[var(--border-hair)] px-2 py-0.5 font-mono-code text-[11px] text-[var(--cobalt)]">
                                    {s.rule}
                                  </span>
                                </td>
                                <td className="px-3 py-2">
                                  <MathTex tex={s.before_latex} />
                                </td>
                                <td className="px-3 py-2">
                                  <MathTex tex={s.after_latex} />
                                </td>
                                <td className="px-3 py-2 text-[var(--ink-muted)]">{s.note}</td>
                              </tr>
                            ))
                          )}
                        </tbody>
                      </table>
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        )}

        {/* TAB 3: RLVR & PRM */}
        {activeTab === 'rlvr' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Equivalence Checker */}
            <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-[var(--ink)]">
                  RLVR Symbolic &amp; Sign-Aware Equivalence
                </h3>
                <span className="text-[11px] font-mono-code text-[var(--ink-muted)]">
                  is_equiv_str()
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] uppercase tracking-wider text-[var(--ink-muted)] mb-1">
                    Candidate Output
                  </label>
                  <input
                    type="text"
                    value={eqLhs}
                    onChange={(e) => setEqLhs(e.target.value)}
                    className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-2 text-xs font-mono-code text-[var(--ink)]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] uppercase tracking-wider text-[var(--ink-muted)] mb-1">
                    Ground Truth
                  </label>
                  <input
                    type="text"
                    value={eqRhs}
                    onChange={(e) => setEqRhs(e.target.value)}
                    className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-2 text-xs font-mono-code text-[var(--ink)]"
                  />
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {EQUIV_PRESETS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => runEquiv(p.lhs, p.rhs)}
                    className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[11px] text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
                  >
                    {p.label}
                  </button>
                ))}
                <button
                  type="button"
                  disabled={!rt}
                  onClick={() => runEquiv()}
                  className="ml-auto inline-flex items-center gap-1 rounded bg-[var(--cobalt)] px-3 py-1 text-xs font-medium text-white hover:bg-[#1e3a8a] cursor-pointer"
                >
                  Verify
                </button>
              </div>

              {eqResult && (
                <div
                  className={`rounded-md border p-3 space-y-2 ${
                    eqResult.equivalent
                      ? 'border-emerald-300 bg-emerald-50/60'
                      : 'border-red-300 bg-red-50/60'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span
                      className={`inline-flex items-center gap-1.5 text-sm font-semibold ${
                        eqResult.equivalent ? 'text-[var(--emerald)]' : 'text-[var(--crimson)]'
                      }`}
                    >
                      {eqResult.equivalent ? (
                        <CheckCircle2 className="w-4 h-4" />
                      ) : (
                        <XCircle className="w-4 h-4" />
                      )}
                      {eqResult.status} ({eqResult.equivalent ? 'Reward = 1.0' : 'Reward = 0.0'})
                    </span>
                    <span className="rounded bg-white/80 px-2 py-0.5 text-[11px] font-mono-code text-[var(--ink-muted)] border border-[var(--border-hair)]">
                      {eqResult.method}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 text-sm">
                    <MathTex tex={eqResult.lhs_latex} />
                    <span className="font-mono-code text-xs text-[var(--ink-muted)]">
                      {eqResult.equivalent ? '≡' : '≢'}
                    </span>
                    <MathTex tex={eqResult.rhs_latex} />
                  </div>
                  <p className="text-xs text-[var(--ink-muted)]">{eqResult.detail}</p>
                </div>
              )}
            </div>

            {/* 3-Axis PRM Verifier */}
            <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-[var(--ink)]">
                  3-Axis Process Reward Verifier (PRM)
                </h3>
                <span className="text-[11px] font-mono-code text-[var(--ink-muted)]">
                  score_math_steps()
                </span>
              </div>

              <textarea
                rows={4}
                value={prmTrace}
                onChange={(e) => setPrmTrace(e.target.value)}
                aria-label="Multi-step reasoning trace"
                className="w-full rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-2 text-xs font-mono-code text-[var(--ink)] focus:outline-none focus:ring-2 focus:ring-[var(--cobalt)]/30"
              />

              <div className="flex flex-wrap gap-1.5">
                {PRM_PRESETS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => runPrm(p.trace)}
                    className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[11px] text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
                  >
                    {p.label}
                  </button>
                ))}
                <button
                  type="button"
                  disabled={!rt}
                  onClick={() => runPrm()}
                  className="ml-auto inline-flex items-center gap-1 rounded bg-[var(--cobalt)] px-3 py-1 text-xs font-medium text-white hover:bg-[#1e3a8a] cursor-pointer"
                >
                  Score Trace
                </button>
              </div>

              {prmResult && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-2 text-xs">
                    <span>
                      Overall PRM Score:{' '}
                      <strong className="font-mono-code text-[var(--ink)]">
                        {prmResult.overall_score.toFixed(2)}
                      </strong>
                    </span>
                    {prmResult.first_error_step !== null ? (
                      <span className="font-semibold text-[var(--crimson)]">
                        First error at transition #{prmResult.first_error_step}
                      </span>
                    ) : (
                      <span className="font-semibold text-[var(--emerald)]">
                        All transitions sound
                      </span>
                    )}
                  </div>

                  {prmResult.steps.map((st) => {
                    const isFault = st.soundness < 0.5;
                    return (
                      <div
                        key={st.step_index}
                        className={`rounded-md border p-2.5 text-xs space-y-1.5 ${
                          isFault
                            ? 'border-red-300 bg-red-50/70'
                            : 'border-[var(--border-hair)] bg-[var(--surface)]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <code className="font-mono-code text-[var(--ink)]">
                            #{st.step_index}: {st.from} → {st.to}
                          </code>
                          <span
                            className={`font-mono-code font-medium ${
                              isFault ? 'text-[var(--crimson)]' : 'text-[var(--emerald)]'
                            }`}
                          >
                            {st.error_kind}
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-3 text-[11px] text-[var(--ink-muted)] font-mono-code">
                          <span>soundness={st.soundness.toFixed(2)}</span>
                          <span>progress={st.progress.toFixed(2)}</span>
                          <span>bridge={st.bridgeability.toFixed(2)}</span>
                        </div>
                        <div className="text-[11px] text-[var(--ink-muted)]">{st.note}</div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 4: FORMAL PROOFS */}
        {activeTab === 'proofs' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              {(
                [
                  { id: 'prop', label: 'Propositional Logic' },
                  { id: 'sos', label: 'Polynomial SOS ≥ 0' },
                  { id: 'induction', label: 'Sum Induction' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => {
                    const first = PROOF_PRESETS[m.id][0].input;
                    runProof(m.id, first);
                  }}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors cursor-pointer ${
                    proofKind === m.id
                      ? 'bg-[var(--cobalt)] text-white border-[var(--cobalt)]'
                      : 'bg-[var(--paper)] text-[var(--ink)] border-[var(--border-hair)] hover:border-[var(--cobalt)]'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <div className="flex flex-col sm:flex-row gap-2">
              <input
                type="text"
                value={proofInput}
                onChange={(e) => setProofInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') runProof();
                }}
                aria-label="Formal proof goal"
                className="flex-1 rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] px-3.5 py-2.5 text-sm font-mono-code text-[var(--ink)] focus:outline-none focus:ring-2 focus:ring-[var(--cobalt)]/30"
              />
              <button
                type="button"
                disabled={!rt}
                onClick={() => runProof()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-[var(--cobalt)] px-4 py-2.5 text-sm font-medium text-white hover:bg-[#1e3a8a] disabled:opacity-50 cursor-pointer"
              >
                <FlaskConical className="w-3.5 h-3.5" /> Prove / Refute
              </button>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {PROOF_PRESETS[proofKind].map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => runProof(proofKind, p.input)}
                  className="rounded-md border border-[var(--border-hair)] bg-[var(--paper)] px-2.5 py-1 text-xs text-[var(--ink)] hover:border-[var(--cobalt)] hover:text-[var(--cobalt)] cursor-pointer"
                >
                  {p.label}
                </button>
              ))}
            </div>

            {proofResult && (
              <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--paper)] p-4">
                {!proofResult.ok ? (
                  <div className="text-sm text-[var(--crimson)]">{proofResult.error}</div>
                ) : (
                  <div className="space-y-3">
                    <div className="flex items-center gap-2">
                      {proofResult.valid ? (
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-100 px-3 py-1 text-xs font-semibold text-[var(--emerald)]">
                          <CheckCircle2 className="w-3.5 h-3.5" /> PROVED VALID
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-red-100 px-3 py-1 text-xs font-semibold text-[var(--crimson)]">
                          <XCircle className="w-3.5 h-3.5" /> REFUTED WITH COUNTEREXAMPLE
                        </span>
                      )}
                    </div>

                    {proofResult.kind === 'prop' && (
                      <div className="space-y-2 text-xs">
                        <p className="text-[var(--ink-muted)]">{proofResult.note}</p>
                        {proofResult.valid ? (
                          <ul className="space-y-1 font-mono-code text-[var(--ink)] bg-[var(--surface)] border border-[var(--border-hair)] rounded p-3">
                            {proofResult.steps.map((s, idx) => (
                              <li key={idx}>{s}</li>
                            ))}
                          </ul>
                        ) : (
                          <div className="flex flex-wrap gap-2">
                            {proofResult.counterexample.map(([atom, val]) => (
                              <span
                                key={atom}
                                className="rounded border border-red-200 bg-white px-2.5 py-1 font-mono-code text-[var(--crimson)]"
                              >
                                {atom} = {String(val)}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    )}

                    {proofResult.kind === 'sos' && (
                      <div className="space-y-2 text-xs">
                        <p className="text-[var(--ink)]">{proofResult.explanation}</p>
                        {proofResult.certificate && (
                          <div className="rounded border border-[var(--border-hair)] bg-[var(--surface)] p-3 font-mono-code text-[var(--emerald)]">
                            SOS Certificate: {proofResult.certificate} ≥ 0
                          </div>
                        )}
                        {proofResult.counterexample && (
                          <div className="rounded border border-red-200 bg-red-50/70 p-3 font-mono-code text-[var(--crimson)]">
                            Counterexample: {proofResult.counterexample} evaluates to {proofResult.value} &lt; 0
                          </div>
                        )}
                      </div>
                    )}

                    {proofResult.kind === 'induction' && (
                      <div className="space-y-2 text-xs font-mono-code">
                        <div className="rounded border border-[var(--border-hair)] bg-[var(--surface)] p-2.5">
                          <strong>Base Case:</strong> {proofResult.base_case_note}
                        </div>
                        <div className="rounded border border-[var(--border-hair)] bg-[var(--surface)] p-2.5">
                          <strong>Inductive Step:</strong> {proofResult.inductive_step_note}
                        </div>
                        {proofResult.counterexample_n !== null && (
                          <div className="rounded border border-red-200 bg-red-50/70 p-2.5 text-[var(--crimson)]">
                            Fails at n = {proofResult.counterexample_n}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
