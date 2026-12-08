import React from 'react';
import {
  ArrowDown,
  ArrowUp,
  Copy,
  Download,
  FileText,
  Play,
  Plus,
  RotateCcw,
  Trash2,
} from 'lucide-react';
import { MathTex } from './MathTex';
import { type QedxRuntime, type TirExecResult, execTirJson } from '../lib/qedxWasm';

interface NotebookCell {
  id: string;
  kind: 'code' | 'note';
  content: string;
  output?: TirExecResult | null;
  elapsedMs?: number | null;
  runIndex?: number | null;
}

const TEMPLATES: { label: string; cells: { kind: 'code' | 'note'; content: string }[] }[] = [
  {
    label: 'Calculus & Partial Fractions',
    cells: [
      { kind: 'note', content: 'Symbolic rational decomposition & exact integration with ProofKernel rewrite audit.' },
      { kind: 'code', content: 'partial_fractions(1, x^2 - 1, x)' },
      { kind: 'code', content: 'integrate(1/(x^2 - 1), x)' },
      { kind: 'code', content: 'integrate(sin(x)^2, x)' },
      { kind: 'code', content: 'taylor(atan(x), x, 0, 5)' },
    ],
  },
  {
    label: 'Complex & Nonlinear Solve',
    cells: [
      { kind: 'note', content: 'Quadratic complex conjugate pairs & transcendental isolation.' },
      { kind: 'code', content: 'solve_complex(x^2 + 2*x + 5 = 0, x)' },
      { kind: 'code', content: 'solve(exp(2*x) = 5, x)' },
      { kind: 'code', content: 'solve(abs(x - 3) = 5, x)' },
    ],
  },
  {
    label: 'Matrices & Number Theory',
    cells: [
      { kind: 'note', content: 'Exact rational matrix elimination, CRT congruences & prime factorization.' },
      { kind: 'code', content: 'rref([[1, 2, 5], [3, 4, 11]])' },
      { kind: 'code', content: 'eig([[2, 1], [1, 2]])' },
      { kind: 'code', content: 'factor_int(360)' },
      { kind: 'code', content: 'crt(2, 3, 3, 5, 2, 7)' },
    ],
  },
  {
    label: 'Physics & Chemistry',
    cells: [
      { kind: 'note', content: 'Stateful multi-step physical kinematics & redox conservation.' },
      { kind: 'code', content: 'v0 = 0' },
      { kind: 'code', content: 'phys(v, m=2 kg; F=10 N; dx=10 m; v0=0 m/s)' },
      { kind: 'code', content: 'balance(MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O)' },
    ],
  },
];

function downloadText(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export const NotebookLab: React.FC<{ rt: QedxRuntime }> = ({ rt }) => {
  const sessionRef = React.useRef<InstanceType<typeof rt.wasm.WasmTirSession> | null>(null);
  if (!sessionRef.current) {
    sessionRef.current = new rt.wasm.WasmTirSession();
  }

  const nextIdRef = React.useRef(10);
  const counterRef = React.useRef(1);
  const [bindings, setBindings] = React.useState<[string, string][]>([]);
  const [cells, setCells] = React.useState<NotebookCell[]>(() =>
    TEMPLATES[0].cells.map((c, idx) => ({
      id: `nb_${idx}`,
      kind: c.kind,
      content: c.content,
      output: null,
      elapsedMs: null,
      runIndex: null,
    }))
  );

  const runCellContent = (content: string): { data: TirExecResult; elapsedMs: number } | null => {
    const sess = sessionRef.current;
    if (!sess) return null;
    const lines = content
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    if (lines.length === 0) return null;

    let lastRes: { data: TirExecResult; elapsedMs: number } | null = null;
    let totalMs = 0;
    for (const line of lines) {
      const res = execTirJson(sess, line);
      totalMs += res.elapsedMs;
      lastRes = res;
      if (!res.data.ok) break;
    }
    return lastRes ? { data: lastRes.data, elapsedMs: totalMs } : null;
  };

  const runOneCell = (cellId: string) => {
    const target = cells.find((c) => c.id === cellId);
    if (!target || target.kind !== 'code') return;
    const res = runCellContent(target.content);
    if (!res) return;
    const idx = counterRef.current++;
    setBindings(res.data.bindings ?? []);
    setCells((prev) =>
      prev.map((c) =>
        c.id === cellId
          ? { ...c, output: res.data, elapsedMs: res.elapsedMs, runIndex: idx }
          : c
      )
    );
  };

  const runAll = () => {
    const sess = sessionRef.current;
    if (!sess) return;
    sess.reset();
    counterRef.current = 1;
    let latestBindings: [string, string][] = [];
    const nextCells = cells.map((cell) => {
      if (cell.kind !== 'code') return cell;
      const res = runCellContent(cell.content);
      if (!res) return { ...cell, output: null, elapsedMs: null, runIndex: null };
      latestBindings = res.data.bindings ?? [];
      return {
        ...cell,
        output: res.data,
        elapsedMs: res.elapsedMs,
        runIndex: counterRef.current++,
      };
    });
    setBindings(latestBindings);
    setCells(nextCells);
  };

  // Run initial cells once on mount
  React.useEffect(() => {
    runAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const addCell = (kind: 'code' | 'note') => {
    const id = `nb_${nextIdRef.current++}`;
    setCells((prev) => [
      ...prev,
      {
        id,
        kind,
        content: kind === 'code' ? 'expand((x + 1)^3)' : 'Observation notes...',
        output: null,
        elapsedMs: null,
        runIndex: null,
      },
    ]);
  };

  const moveCell = (idx: number, delta: -1 | 1) => {
    setCells((prev) => {
      const target = idx + delta;
      if (target < 0 || target >= prev.length) return prev;
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(target, 0, item);
      return copy;
    });
  };

  const exportMarkdown = () => {
    const md = cells
      .map((c) => {
        if (c.kind === 'note') return `${c.content}\n`;
        const out = c.output
          ? c.output.ok
            ? c.output.latex
              ? `$$\n${c.output.latex}\n$$`
              : `\`${c.output.value}\``
            : `> Error (${c.output.error_code}): ${c.output.value}`
          : '_Not evaluated_';
        return `\`\`\`qedx\n${c.content}\n\`\`\`\n\n${out}\n`;
      })
      .join('\n---\n\n');
    downloadText('qedx-notebook.md', `# qedx v0.8.5 Notebook\n\n${md}`, 'text/markdown;charset=utf-8');
  };

  const exportLatex = () => {
    const body = cells
      .map((c) => {
        if (c.kind === 'note') return `\\paragraph{Note} ${c.content}\n`;
        const out = c.output?.ok
          ? c.output.latex
            ? `\\[\n${c.output.latex}\n\\]`
            : `\\texttt{${c.output.value}}`
          : `\\texttt{${c.output?.value ?? ''}}`;
        return `\\begin{verbatim}\n${c.content}\n\\end{verbatim}\n${out}\n`;
      })
      .join('\n');
    const doc = `\\documentclass[11pt]{article}\n\\usepackage{amsmath,amssymb}\n\\begin{document}\n\\section*{qedx v0.8.5 Verified Notebook}\n${body}\\end{document}\n`;
    downloadText('qedx-notebook.tex', doc, 'application/x-tex;charset=utf-8');
  };

  return (
    <div className="space-y-4">
      {/* Toolbar & Templates */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--border-hair)] bg-[var(--surface-muted)]/60 p-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs font-mono-code text-[var(--ink-muted)] mr-1">Templates:</span>
          {TEMPLATES.map((tpl) => (
            <button
              key={tpl.label}
              type="button"
              onClick={() => {
                const sess = sessionRef.current;
                sess?.reset();
                counterRef.current = 1;
                const seeded: NotebookCell[] = tpl.cells.map((c, idx) => ({
                  id: `tpl_${Date.now()}_${idx}`,
                  kind: c.kind,
                  content: c.content,
                }));
                let latestBindings: [string, string][] = [];
                const evaluated = seeded.map((cell) => {
                  if (cell.kind !== 'code') return cell;
                  const res = runCellContent(cell.content);
                  if (!res) return cell;
                  latestBindings = res.data.bindings ?? [];
                  return {
                    ...cell,
                    output: res.data,
                    elapsedMs: res.elapsedMs,
                    runIndex: counterRef.current++,
                  };
                });
                setBindings(latestBindings);
                setCells(evaluated);
              }}
              className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1 text-xs font-mono-code text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
            >
              {tpl.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={runAll}
            className="inline-flex items-center gap-1.5 rounded-md bg-[var(--cobalt)] px-3 py-1.5 text-xs font-medium text-white hover:opacity-90 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" /> Run All
          </button>
          <button
            type="button"
            onClick={() => {
              sessionRef.current?.reset();
              counterRef.current = 1;
              setBindings([]);
              setCells((prev) =>
                prev.map((c) => ({ ...c, output: null, elapsedMs: null, runIndex: null }))
              );
            }}
            className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-xs text-[var(--ink)] hover:border-[var(--ink)] cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset Kernel
          </button>
          <button
            type="button"
            onClick={exportMarkdown}
            className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-xs font-mono-code text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" /> .md
          </button>
          <button
            type="button"
            onClick={exportLatex}
            className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-xs font-mono-code text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
          >
            <FileText className="w-3.5 h-3.5" /> .tex
          </button>
        </div>
      </div>

      {/* Active Kernel Bindings */}
      {bindings.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-2 text-xs font-mono-code">
          <span className="text-[var(--ink-muted)]">Session Bindings:</span>
          {bindings.map(([k, v]) => (
            <span
              key={k}
              className="rounded bg-[var(--surface-muted)] px-2 py-0.5 text-[var(--ink)] border border-[var(--border-hair)]"
            >
              {k} = {v}
            </span>
          ))}
        </div>
      )}

      {/* Notebook Cells */}
      <div className="space-y-3">
        {cells.map((cell, idx) => (
          <div
            key={cell.id}
            className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] overflow-hidden"
          >
            <div className="flex items-center justify-between gap-2 border-b border-[var(--border-hair)] bg-[var(--surface-muted)]/50 px-3 py-1.5">
              <div className="flex items-center gap-2">
                <span
                  className={`font-mono-code text-xs font-semibold ${
                    cell.kind === 'code' ? 'text-[var(--cobalt)]' : 'text-[var(--ink-muted)]'
                  }`}
                >
                  {cell.kind === 'code'
                    ? `In[${cell.runIndex ?? ' '}]:=`
                    : 'Note'}
                </span>
                {cell.elapsedMs != null && (
                  <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">
                    {cell.elapsedMs.toFixed(2)} ms
                  </span>
                )}
              </div>

              <div className="flex items-center gap-1">
                {cell.kind === 'code' && (
                  <button
                    type="button"
                    onClick={() => runOneCell(cell.id)}
                    title="Run cell (Shift+Enter)"
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-0.5 text-[11px] font-medium text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
                  >
                    <Play className="w-3 h-3" /> Run
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => moveCell(idx, -1)}
                  disabled={idx === 0}
                  title="Move up"
                  className="p-1 text-[var(--ink-muted)] hover:text-[var(--ink)] disabled:opacity-30 cursor-pointer"
                >
                  <ArrowUp className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => moveCell(idx, 1)}
                  disabled={idx === cells.length - 1}
                  title="Move down"
                  className="p-1 text-[var(--ink-muted)] hover:text-[var(--ink)] disabled:opacity-30 cursor-pointer"
                >
                  <ArrowDown className="w-3.5 h-3.5" />
                </button>
                {cells.length > 1 && (
                  <button
                    type="button"
                    onClick={() => setCells((prev) => prev.filter((c) => c.id !== cell.id))}
                    title="Delete cell"
                    className="p-1 text-[var(--ink-muted)] hover:text-[var(--crimson)] cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>

            <div className="p-3">
              <textarea
                rows={Math.min(6, Math.max(1, cell.content.split('\n').length))}
                value={cell.content}
                onChange={(e) => {
                  const val = e.target.value;
                  setCells((prev) =>
                    prev.map((c) => (c.id === cell.id ? { ...c, content: val } : c))
                  );
                }}
                onKeyDown={(e) => {
                  if (cell.kind === 'code' && e.key === 'Enter' && e.shiftKey) {
                    e.preventDefault();
                    runOneCell(cell.id);
                  }
                }}
                className={`w-full resize-y rounded border border-[var(--border-hair)] bg-[var(--paper)] px-3 py-2 text-sm text-[var(--ink)] focus:outline-none focus:border-[var(--cobalt)] ${
                  cell.kind === 'code' ? 'font-mono-code' : ''
                }`}
              />

              {cell.kind === 'code' && cell.output && (
                <div className="mt-2.5 rounded-md border border-[var(--border-hair)] bg-[var(--surface-muted)]/50 px-3 py-2.5">
                  {cell.output.ok ? (
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-3 py-1 overflow-x-auto overflow-y-hidden">
                        <span className="font-mono-code text-xs font-semibold text-[var(--emerald)] shrink-0">
                          Out[{cell.runIndex ?? ' '}]=
                        </span>
                        {cell.output.latex ? (
                          <MathTex tex={cell.output.latex} displayMode={false} />
                        ) : (
                          <code className="font-mono-code text-sm text-[var(--ink)]">
                            {cell.output.value}
                          </code>
                        )}
                      </div>
                      <button
                        type="button"
                        title="Copy plain result"
                        onClick={() => navigator.clipboard?.writeText(cell.output!.value)}
                        className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-0.5 text-[11px] font-mono-code text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer"
                      >
                        <Copy className="w-3 h-3" /> {cell.output.value}
                      </button>
                    </div>
                  ) : (
                    <div className="font-mono-code text-xs text-[var(--crimson)]">
                      {cell.output.error_code}: {cell.output.value}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Add cell row */}
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={() => addCell('code')}
          className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-1.5 text-xs font-medium text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" /> Code Cell
        </button>
        <button
          type="button"
          onClick={() => addCell('note')}
          className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-3 py-1.5 text-xs font-medium text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" /> Note Cell
        </button>
        <span className="text-[11px] text-[var(--ink-muted)] font-mono-code ml-2">
          Tip: Press Shift+Enter in any code cell to evaluate
        </span>
      </div>
    </div>
  );
};
