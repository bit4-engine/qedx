import React from 'react';
import { Calculator, Grid3X3, Play } from 'lucide-react';
import { MathTex } from './MathTex';
import {
  type MatrixOpKind,
  type MatrixOpResult,
  type NumericOpKind,
  type NumericOpResult,
  type QedxRuntime,
  matrixOp,
  numericOp,
} from '../lib/qedxWasm';

const SQUARE_ONLY_OPS: MatrixOpKind[] = ['det', 'inv', 'eig', 'lu'];

const MATRIX_PRESETS: { label: string; rows: string[][]; rhsB: string; matB: string }[] = [
  {
    label: 'Invertible 2×2',
    rows: [
      ['1', '2'],
      ['3', '4'],
    ],
    rhsB: '[5, 11]',
    matB: '[[2, 0], [1, 2]]',
  },
  {
    label: 'Singular 2×2',
    rows: [
      ['1', '2'],
      ['2', '4'],
    ],
    rhsB: '[3, 6]',
    matB: '[[2, -1], [-1, 1]]',
  },
  {
    label: 'Eigen 2×2',
    rows: [
      ['2', '1'],
      ['1', '2'],
    ],
    rhsB: '[1, 0]',
    matB: '[[1, 0], [0, 1]]',
  },
  {
    label: '3×3 Eigen',
    rows: [
      ['1', '1', '0'],
      ['0', '2', '1'],
      ['0', '0', '3'],
    ],
    rhsB: '[1, 2, 3]',
    matB: '[[1, 0, 0], [0, 1, 0], [0, 0, 1]]',
  },
  {
    label: '3×3 System',
    rows: [
      ['2', '1', '-1'],
      ['-3', '-1', '2'],
      ['-2', '1', '2'],
    ],
    rhsB: '[8, -11, -3]',
    matB: '[[1, 0, 2], [0, 1, -1], [2, 1, 0]]',
  },
  {
    label: 'Overdetermined 3×2',
    rows: [
      ['1', '1'],
      ['1', '2'],
      ['1', '3'],
    ],
    rhsB: '[2, 3, 4]',
    matB: '[[2, 0], [1, -1]]',
  },
];

function serializeGrid(rows: string[][]): string {
  return `[${rows.map((r) => `[${r.map((v) => v.trim() || '0').join(', ')}]`).join(', ')}]`;
}

function isMatrixTextSquare(text: string, fallback: boolean): boolean {
  let inner = text.trim();
  if (!inner) return fallback;
  if (inner.startsWith('[') && inner.endsWith(']')) {
    inner = inner.slice(1, -1).trim();
  }
  let rowStrs: string[] = [];
  if (inner.includes(';')) {
    rowStrs = inner
      .split(';')
      .map((r) => r.trim().replace(/^\[|\]$/g, '').trim())
      .filter(Boolean);
  } else if (inner.startsWith('[')) {
    let depth = 0;
    let start = -1;
    for (let i = 0; i < inner.length; i++) {
      if (inner[i] === '[') {
        if (depth === 0) start = i + 1;
        depth++;
      } else if (inner[i] === ']') {
        depth = Math.max(0, depth - 1);
        if (depth === 0 && start >= 0) {
          const s = inner.slice(start, i).trim();
          if (s) rowStrs.push(s);
          start = -1;
        }
      }
    }
  } else {
    rowStrs = [inner];
  }
  if (rowStrs.length === 0) return fallback;
  const colCounts = rowStrs.map((r) =>
    r.includes(',')
      ? r.split(',').filter((x) => x.trim().length > 0).length
      : r.trim().split(/\s+/).filter(Boolean).length
  );
  const cols = colCounts[0] ?? 0;
  if (cols === 0 || colCounts.some((c) => c !== cols)) return fallback;
  return rowStrs.length === cols;
}

export const MatrixNumericLab: React.FC<{ rt: QedxRuntime }> = ({ rt }) => {
  const [subTab, setSubTab] = React.useState<'matrix' | 'numeric'>('matrix');

  // --- Exact Matrix Lab State ---
  const [grid, setGrid] = React.useState<string[][]>(MATRIX_PRESETS[0].rows);
  const [matrixText, setMatrixText] = React.useState(() => serializeGrid(MATRIX_PRESETS[0].rows));
  const [rhsB, setRhsB] = React.useState(MATRIX_PRESETS[0].rhsB);
  const [matB, setMatB] = React.useState(MATRIX_PRESETS[0].matB);
  const [selectedOp, setSelectedOp] = React.useState<MatrixOpKind>('rref');
  const [matOutput, setMatOutput] = React.useState<{
    data: MatrixOpResult;
    elapsedMs: number;
  } | null>(null);

  const isSquare = isMatrixTextSquare(matrixText, grid.length === (grid[0]?.length ?? 0));

  const runMatOp = (
    op: MatrixOpKind,
    matStr = matrixText,
    rhsStr = rhsB,
    matBStr = matB
  ) => {
    setSelectedOp(op);
    const argB = op === 'matmul' ? matBStr : op === 'linsolve' || op === 'lstsq' ? rhsStr : '';
    setMatOutput(matrixOp(rt, op, matStr, argB));
  };

  React.useEffect(() => {
    setMatOutput(matrixOp(rt, 'rref', serializeGrid(MATRIX_PRESETS[0].rows), ''));
  }, [rt]);

  const resizeGrid = (newR: number, newC: number) => {
    const r = Math.min(5, Math.max(1, newR));
    const c = Math.min(5, Math.max(1, newC));
    const next: string[][] = [];
    for (let i = 0; i < r; i++) {
      const row: string[] = [];
      for (let j = 0; j < c; j++) {
        row.push(grid[i]?.[j] ?? (i === j ? '1' : '0'));
      }
      next.push(row);
    }
    setGrid(next);
    setMatrixText(serializeGrid(next));
  };

  // --- Numeric & RK4 State ---
  const [numKind, setNumKind] = React.useState<NumericOpKind>('rk4_2');
  const [exprStr, setExprStr] = React.useState('sin(x)*exp(-0.2*x)');
  const [fftStr, setFftStr] = React.useState('1, 0, -1, 0, 1, 0, -1, 0');
  const [statsData, setStatsData] = React.useState('2, 4, 4, 4, 5, 5, 7, 9');
  const [linregX, setLinregX] = React.useState('1, 2, 3, 4, 5');
  const [linregY, setLinregY] = React.useState('2.1, 3.9, 6.2, 7.8, 10.1');
  const [normX, setNormX] = React.useState('1.96');
  const [normMu, setNormMu] = React.useState('0');
  const [normSigma, setNormSigma] = React.useState('1');
  const [boundsA, setBoundsA] = React.useState('0');
  const [boundsB, setBoundsB] = React.useState('3.14159');
  const [rk1Rhs, setRk1Rhs] = React.useState('-y');
  const [rk2Rhs, setRk2Rhs] = React.useState('-y - 0.25*v');
  const [t0Str, setT0Str] = React.useState('0');
  const [t1Str, setT1Str] = React.useState('12');
  const [y0Str, setY0Str] = React.useState('1.5');
  const [v0Str, setV0Str] = React.useState('0');
  const [numOut, setNumOut] = React.useState<{
    data: NumericOpResult;
    elapsedMs: number;
  } | null>(null);
  const plotCanvasRef = React.useRef<HTMLCanvasElement | null>(null);
  const fftCanvasRef = React.useRef<HTMLCanvasElement | null>(null);
  const linregCanvasRef = React.useRef<HTMLCanvasElement | null>(null);

  const runNumeric = React.useCallback(
    (kind = numKind, fftOverride?: string) => {
      let paramStr = '';
      if (kind === 'nintegrate' || kind === 'nroots') {
        paramStr = `${exprStr}; x; ${boundsA}; ${boundsB}`;
      } else if (kind === 'fft') {
        paramStr = fftOverride ?? fftStr;
      } else if (kind === 'stats') {
        paramStr = statsData;
      } else if (kind === 'linreg') {
        paramStr = `${linregX}; ${linregY}`;
      } else if (kind === 'normal_cdf') {
        paramStr = `${normX}; ${normMu}; ${normSigma}`;
      } else if (kind === 'rk4_1') {
        paramStr = `${rk1Rhs}; t; y; ${t0Str}; ${y0Str}; ${t1Str}; 140`;
      } else {
        paramStr = `${rk2Rhs}; t; y; v; ${t0Str}; ${y0Str}; ${v0Str}; ${t1Str}; 180`;
      }
      setNumOut(numericOp(rt, kind, paramStr));
    },
    [
      rt,
      numKind,
      exprStr,
      fftStr,
      statsData,
      linregX,
      linregY,
      normX,
      normMu,
      normSigma,
      boundsA,
      boundsB,
      rk1Rhs,
      rk2Rhs,
      t0Str,
      y0Str,
      v0Str,
      t1Str,
    ]
  );

  React.useEffect(() => {
    runNumeric('rk4_2');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Draw FFT magnitude spectrum when active
  React.useEffect(() => {
    if (subTab !== 'numeric' || !numOut?.data.ok || numOut.data.kind !== 'fft') return;
    const canvas = fftCanvasRef.current;
    if (!canvas) return;
    const w = 640;
    const h = 210;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--surface').trim() || '#FFFFFF';
    const grid = cs.getPropertyValue('--border-hair').trim() || '#E4E2DC';
    const cobalt = cs.getPropertyValue('--cobalt').trim() || '#1E40AF';
    const inkMuted = cs.getPropertyValue('--ink-muted').trim() || '#52525B';

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const bins = numOut.data.bins;
    const maxMag = Math.max(1e-6, ...bins.map((b) => b.mag));
    const padL = 32;
    const padB = 24;
    const plotW = w - padL - 16;
    const plotH = h - padB - 14;
    const slotW = plotW / Math.max(1, bins.length);
    const barW = Math.max(3, slotW * 0.65);

    ctx.strokeStyle = grid;
    ctx.beginPath();
    ctx.moveTo(padL, h - padB);
    ctx.lineTo(w - 16, h - padB);
    ctx.stroke();

    ctx.fillStyle = cobalt;
    bins.forEach((b, idx) => {
      const bh = (b.mag / maxMag) * plotH;
      const bx = padL + idx * slotW + (slotW - barW) * 0.5;
      const by = h - padB - bh;
      ctx.fillRect(bx, by, barW, bh);
      if (bins.length <= 24) {
        ctx.fillStyle = inkMuted;
        ctx.font = '10px "JetBrains Mono", monospace';
        ctx.fillText(String(b.k), bx, h - 8);
        ctx.fillStyle = cobalt;
      }
    });
    ctx.restore();
  }, [subTab, numOut]);

  // Draw RK4 trajectory plot when points are available
  React.useEffect(() => {
    if (subTab !== 'numeric' || !numOut?.data.ok) return;
    if (numOut.data.kind !== 'rk4_1' && numOut.data.kind !== 'rk4_2') return;
    const canvas = plotCanvasRef.current;
    if (!canvas) return;

    const w = 640;
    const h = 240;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--surface').trim() || '#FFFFFF';
    const grid = cs.getPropertyValue('--border-hair').trim() || '#E4E2DC';
    const cobalt = cs.getPropertyValue('--cobalt').trim() || '#1E40AF';
    const emerald = cs.getPropertyValue('--emerald').trim() || '#047857';
    const inkMuted = cs.getPropertyValue('--ink-muted').trim() || '#52525B';

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const pts = numOut.data.points;
    let tMin = pts[0][0];
    let tMax = pts[pts.length - 1][0];
    if (tMax <= tMin) tMax = tMin + 1;

    let yMin = Infinity;
    let yMax = -Infinity;
    for (const p of pts) {
      yMin = Math.min(yMin, p[1]);
      yMax = Math.max(yMax, p[1]);
      if (p.length === 3) {
        yMin = Math.min(yMin, p[2]!);
        yMax = Math.max(yMax, p[2]!);
      }
    }
    const padY = Math.max(0.25, (yMax - yMin) * 0.15);
    yMin -= padY;
    yMax += padY;

    const mapT = (t: number) => 28 + ((t - tMin) / (tMax - tMin)) * (w - 44);
    const mapY = (y: number) => h - 22 - ((y - yMin) / (yMax - yMin)) * (h - 36);

    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    if (yMin <= 0 && yMax >= 0) {
      const zy = mapY(0);
      ctx.beginPath();
      ctx.moveTo(28, zy);
      ctx.lineTo(w - 16, zy);
      ctx.stroke();
    }

    // y(t)
    ctx.strokeStyle = cobalt;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const px = mapT(p[0]);
      const py = mapY(p[1]);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // v(t) for 2nd order
    if (numOut.data.kind === 'rk4_2') {
      ctx.strokeStyle = emerald;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      pts.forEach((p, idx) => {
        const px = mapT(p[0]);
        const py = mapY(p[2]!);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = inkMuted;
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.fillText(`t ∈ [${tMin.toFixed(1)}, ${tMax.toFixed(1)}] · y(t) solid · v(t) dashed`, 28, h - 6);
    ctx.restore();
  }, [subTab, numOut]);

  // Draw Linear Regression scatter + OLS fit line when active
  React.useEffect(() => {
    if (subTab !== 'numeric' || !numOut?.data.ok || numOut.data.kind !== 'linreg') return;
    const canvas = linregCanvasRef.current;
    if (!canvas) return;
    const w = 640;
    const h = 210;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const parseNums = (s: string) =>
      s
        .replace(/^\[|\]$/g, '')
        .split(/[\s,;]+/)
        .map((v) => Number(v))
        .filter((v) => Number.isFinite(v));
    const xs = parseNums(linregX);
    const ys = parseNums(linregY);
    const n = Math.min(xs.length, ys.length);
    if (n === 0) return;

    const { slope, intercept } = numOut.data;
    let xMin = Math.min(...xs.slice(0, n));
    let xMax = Math.max(...xs.slice(0, n));
    const padX = Math.max(0.5, (xMax - xMin) * 0.12);
    xMin -= padX;
    xMax += padX;

    const fitY0 = slope * xMin + intercept;
    const fitY1 = slope * xMax + intercept;
    let yMin = Math.min(...ys.slice(0, n), fitY0, fitY1);
    let yMax = Math.max(...ys.slice(0, n), fitY0, fitY1);
    const padY = Math.max(0.5, (yMax - yMin) * 0.15);
    yMin -= padY;
    yMax += padY;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--surface').trim() || '#FFFFFF';
    const grid = cs.getPropertyValue('--border-hair').trim() || '#E4E2DC';
    const cobalt = cs.getPropertyValue('--cobalt').trim() || '#1E40AF';
    const crimson = cs.getPropertyValue('--crimson').trim() || '#DC2626';
    const inkMuted = cs.getPropertyValue('--ink-muted').trim() || '#52525B';

    const mapX = (x: number) => 36 + ((x - xMin) / (xMax - xMin)) * (w - 56);
    const mapY = (y: number) => h - 26 - ((y - yMin) / (yMax - yMin)) * (h - 42);

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle axes
    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    ctx.strokeRect(36, 16, w - 56, h - 42);

    // Fitted line
    ctx.strokeStyle = crimson;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(mapX(xMin), mapY(fitY0));
    ctx.lineTo(mapX(xMax), mapY(fitY1));
    ctx.stroke();

    // Scatter points & vertical residual hairlines
    for (let i = 0; i < n; i++) {
      const px = mapX(xs[i]!);
      const py = mapY(ys[i]!);
      const pyHat = mapY(slope * xs[i]! + intercept);
      ctx.strokeStyle = grid;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px, pyHat);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = cobalt;
      ctx.beginPath();
      ctx.arc(px, py, 4.2, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = inkMuted;
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.fillText(
      `y = ${slope.toFixed(4)}x ${intercept >= 0 ? '+' : '-'} ${Math.abs(intercept).toFixed(4)}`,
      42,
      h - 8
    );
    ctx.restore();
  }, [subTab, numOut, linregX, linregY]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2 border-b border-[var(--border-hair)] pb-3">
        <button
          type="button"
          onClick={() => setSubTab('matrix')}
          className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
            subTab === 'matrix'
              ? 'bg-[var(--cobalt)] text-white'
              : 'border border-[var(--border-hair)] bg-[var(--surface)] text-[var(--ink)]'
          }`}
        >
          <Grid3X3 className="w-3.5 h-3.5" /> Exact Rational Matrices
        </button>
        <button
          type="button"
          onClick={() => setSubTab('numeric')}
          className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
            subTab === 'numeric'
              ? 'bg-[var(--cobalt)] text-white'
              : 'border border-[var(--border-hair)] bg-[var(--surface)] text-[var(--ink)]'
          }`}
        >
          <Calculator className="w-3.5 h-3.5" /> Numeric Integration, Roots &amp; RK4 ODE
        </button>
      </div>

      {subTab === 'matrix' ? (
        <div className="space-y-4">
          {/* Matrix Presets + Dimensions */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs font-mono-code text-[var(--ink-muted)]">Presets:</span>
              {MATRIX_PRESETS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => {
                    setGrid(p.rows);
                    const s = serializeGrid(p.rows);
                    setMatrixText(s);
                    setRhsB(p.rhsB);
                    setMatB(p.matB);
                    const presetSquare = p.rows.length === (p.rows[0]?.length ?? 0);
                    const nextOp =
                      !presetSquare && SQUARE_ONLY_OPS.includes(selectedOp)
                        ? 'lstsq'
                        : selectedOp;
                    runMatOp(nextOp, s, p.rhsB, p.matB);
                  }}
                  className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)] px-2.5 py-1 text-xs font-mono-code text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2 text-xs font-mono-code">
              <span className="text-[var(--ink-muted)]">Size:</span>
              <button
                type="button"
                onClick={() => resizeGrid(grid.length, (grid[0]?.length ?? 2) + 1)}
                className="rounded border border-[var(--border-hair)] px-2 py-0.5 cursor-pointer"
              >
                +Col
              </button>
              <button
                type="button"
                onClick={() => resizeGrid(grid.length + 1, grid[0]?.length ?? 2)}
                className="rounded border border-[var(--border-hair)] px-2 py-0.5 cursor-pointer"
              >
                +Row
              </button>
              <button
                type="button"
                onClick={() => resizeGrid(grid.length - 1, (grid[0]?.length ?? 2) - 1)}
                className="rounded border border-[var(--border-hair)] px-2 py-0.5 cursor-pointer"
              >
                −1
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* Editable Grid + Syntax */}
            <div className="lg:col-span-5 rounded-lg border border-[var(--border-hair)] bg-[var(--surface-muted)]/50 p-3.5 space-y-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Matrix A (exact rationals / decimals)
              </h3>
              <div
                className="grid gap-1.5"
                style={{
                  gridTemplateColumns: `repeat(${grid[0]?.length ?? 2}, minmax(0, 1fr))`,
                }}
              >
                {grid.map((row, r) =>
                  row.map((val, c) => (
                    <input
                      key={`${r}-${c}`}
                      type="text"
                      value={val}
                      onChange={(e) => {
                        const v = e.target.value;
                        const next = grid.map((rw, ri) =>
                          ri === r ? rw.map((cell, ci) => (ci === c ? v : cell)) : rw
                        );
                        setGrid(next);
                        setMatrixText(serializeGrid(next));
                      }}
                      className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1.5 text-center font-mono-code text-xs text-[var(--ink)] focus:outline-none focus:border-[var(--cobalt)]"
                    />
                  ))
                )}
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-mono-code text-[var(--ink-muted)]">
                  MATLAB Syntax A
                </label>
                <input
                  type="text"
                  value={matrixText}
                  onChange={(e) => setMatrixText(e.target.value)}
                  className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 font-mono-code text-xs text-[var(--ink)]"
                />
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-mono-code text-[var(--ink-muted)]">
                  RHS Vector b (for Ax=b, LSTSQ)
                </label>
                <input
                  type="text"
                  value={rhsB}
                  onChange={(e) => setRhsB(e.target.value)}
                  className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 font-mono-code text-xs text-[var(--ink)]"
                />
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-mono-code text-[var(--ink-muted)]">
                  Matrix B (for A*B)
                </label>
                <input
                  type="text"
                  value={matB}
                  onChange={(e) => setMatB(e.target.value)}
                  className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 font-mono-code text-xs text-[var(--ink)]"
                />
              </div>

              <div className="flex flex-wrap gap-1.5 pt-1">
                {(
                  [
                    ['rref', 'RREF'],
                    ['det', 'det'],
                    ['inv', 'inv'],
                    ['transpose', 'Aᵀ'],
                    ['nullspace', 'nullspace'],
                    ['eig', 'eig'],
                    ['lu', 'LU'],
                    ['qr', 'QR'],
                    ['svd', 'SVD'],
                    ['lstsq', 'LSTSQ'],
                    ['linsolve', 'Ax = b'],
                    ['matmul', 'A * B'],
                  ] as [MatrixOpKind, string][]
                ).map(([op, label]) => {
                  const disabled = !isSquare && SQUARE_ONLY_OPS.includes(op);
                  return (
                    <button
                      key={op}
                      type="button"
                      disabled={disabled}
                      title={disabled ? 'Requires a square matrix' : undefined}
                      onClick={() => runMatOp(op)}
                      className={`rounded-md px-2.5 py-1.5 text-xs font-mono-code transition-colors ${
                        disabled
                          ? 'border border-[var(--border-hair)] bg-[var(--surface)] text-[var(--ink-muted)] opacity-40 cursor-not-allowed'
                          : selectedOp === op
                          ? 'bg-[var(--cobalt)] text-white cursor-pointer'
                          : 'border border-[var(--border-hair)] bg-[var(--surface)] text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer'
                      }`}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Matrix Result Panel */}
            <div className="lg:col-span-7 rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 space-y-3">
              <div className="flex items-center justify-between border-b border-[var(--border-hair)] pb-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                  Exact Symbolic Output · {selectedOp.toUpperCase()}
                </h3>
                {matOutput && (
                  <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                    {matOutput.elapsedMs.toFixed(2)} ms
                  </span>
                )}
              </div>

              {matOutput && !matOutput.data.ok && (
                <p className="rounded border border-[var(--crimson)]/40 bg-[var(--crimson)]/10 p-3 font-mono-code text-xs text-[var(--crimson)]">
                  {matOutput.data.error}
                </p>
              )}

              {matOutput?.data.ok && (
                <div className="space-y-3 overflow-x-auto">
                  {'latex' in matOutput.data && (
                    <div className="py-2">
                      <MathTex tex={matOutput.data.latex} displayMode />
                    </div>
                  )}

                  {matOutput.data.op === 'rref' && (
                    <div className="space-y-2">
                      <div className="text-xs font-mono-code text-[var(--ink-muted)]">
                        Rank = {matOutput.data.rank} · Pivot columns: [{matOutput.data.pivots.join(', ')}]
                      </div>
                      {matOutput.data.steps.length > 0 && (
                        <div className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)]/50 p-2.5 space-y-1">
                          <div className="text-[11px] font-semibold uppercase text-[var(--ink-muted)]">
                            Gauss-Jordan Row Operations
                          </div>
                          {matOutput.data.steps.map((st, idx) => (
                            <div key={idx} className="font-mono-code text-xs text-[var(--ink)]">
                              {idx + 1}. {st}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {matOutput.data.op === 'nullspace' && (
                    <div className="space-y-2">
                      <div className="text-xs font-mono-code text-[var(--ink-muted)]">
                        Nullity (dim) = {matOutput.data.dim}
                      </div>
                      {matOutput.data.basis_latex.length === 0 ? (
                        <p className="font-mono-code text-xs text-[var(--ink)]">Trivial kernel {'{0}'}</p>
                      ) : (
                        <div className="flex flex-wrap gap-3">
                          {matOutput.data.basis_latex.map((btex, idx) => (
                            <MathTex key={idx} tex={btex} />
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {matOutput.data.op === 'linsolve' && (
                    <div className="space-y-2">
                      <div className="text-xs font-mono-code text-[var(--ink-muted)]">
                        Status: {matOutput.data.status}
                      </div>
                      {matOutput.data.particular_latex && (
                        <MathTex tex={`x_p = ${matOutput.data.particular_latex}`} displayMode />
                      )}
                      {matOutput.data.basis_latex.length > 0 && (
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <span className="font-mono-code text-[var(--ink-muted)]">+ span</span>
                          {matOutput.data.basis_latex.map((btex, idx) => (
                            <MathTex key={idx} tex={btex} />
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {matOutput.data.op === 'eig' && (
                    <div className="space-y-2">
                      <div className="text-xs font-mono-code text-[var(--ink-muted)]">
                        Characteristic Polynomial:
                      </div>
                      <MathTex tex={`p(\\lambda) = ${matOutput.data.char_poly_latex}`} displayMode />
                      <div className="text-xs font-mono-code text-[var(--ink-muted)]">
                        Exact Eigenvalues:
                      </div>
                      {matOutput.data.eigenvalues_latex.length === 0 ? (
                        <p className="font-mono-code text-xs text-[var(--amber)]">
                          {matOutput.data.note ??
                            `No rational eigenvalues (${matOutput.data.status}) — exact characteristic polynomial & QR Schur spectrum shown below`}
                        </p>
                      ) : (
                        <MathTex
                          tex={`\\lambda \\in \\left\\{${matOutput.data.eigenvalues_latex.join(', ')}\\right\\}`}
                          displayMode
                        />
                      )}
                      {matOutput.data.eigenvectors && matOutput.data.eigenvectors.length > 0 && (
                        <div className="space-y-2 pt-1">
                          <div className="text-xs font-mono-code text-[var(--ink-muted)]">
                            Exact Eigenvector Bases:
                          </div>
                          <div className="flex flex-wrap gap-3">
                            {matOutput.data.eigenvectors.map((ep, idx) => (
                              <div
                                key={idx}
                                className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)]/50 px-3 py-2"
                              >
                                <MathTex
                                  tex={`\\lambda=${ep.lambda_latex}:\\; ${ep.basis_latex.join(',\\; ')}`}
                                />
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                      {matOutput.data.numeric_eigenvalues &&
                        matOutput.data.numeric_eigenvalues.length > 0 && (
                          <div className="font-mono-code text-xs text-[var(--ink-muted)] pt-1">
                            QR Schur spectrum:{' '}
                            {matOutput.data.numeric_eigenvalues
                              .map(([re, im]) =>
                                Math.abs(im) < 1e-6
                                  ? re.toFixed(4)
                                  : `${re.toFixed(4)} ${im >= 0 ? '+' : '-'} ${Math.abs(im).toFixed(4)}i`
                              )
                              .join(', ')}
                          </div>
                        )}
                    </div>
                  )}

                  {matOutput.data.op === 'lu' && (
                    <div className="space-y-3">
                      <div className="text-xs font-mono-code text-[var(--ink-muted)]">
                        Permutation P = [{matOutput.data.p.join(', ')}] · det ≈ {matOutput.data.det_approx.toPrecision(8)}
                      </div>
                      <div className="flex flex-wrap gap-6">
                        <MathTex tex={`L = ${matOutput.data.l_latex}`} displayMode />
                        <MathTex tex={`U = ${matOutput.data.u_latex}`} displayMode />
                      </div>
                    </div>
                  )}

                  {matOutput.data.op === 'qr' && (
                    <div className="flex flex-wrap gap-6">
                      <MathTex tex={`Q = ${matOutput.data.q_latex}`} displayMode />
                      <MathTex tex={`R = ${matOutput.data.r_latex}`} displayMode />
                    </div>
                  )}

                  {matOutput.data.op === 'svd' && (
                    <div className="space-y-3">
                      <div className="flex flex-wrap items-center gap-2 font-mono-code text-xs text-[var(--ink-muted)]">
                        <span>Singular values σ:</span>
                        {matOutput.data.s.map((sv, idx) => (
                          <span
                            key={idx}
                            className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)] px-2 py-0.5 text-[var(--ink)]"
                          >
                            σ_{idx + 1} = {sv.toFixed(6)}
                          </span>
                        ))}
                      </div>
                      <div className="flex flex-wrap gap-6">
                        <MathTex tex={`U = ${matOutput.data.u_latex}`} displayMode />
                        <MathTex tex={`V^T = ${matOutput.data.vt_latex}`} displayMode />
                      </div>
                    </div>
                  )}

                  {matOutput.data.op === 'lstsq' && (
                    <div className="space-y-2">
                      <MathTex
                        tex={`\\hat{x} = \\begin{bmatrix} ${matOutput.data.x
                          .map((v) => v.toFixed(6))
                          .join(' \\\\ ')} \\end{bmatrix}`}
                        displayMode
                      />
                      <div className="flex flex-wrap gap-4 font-mono-code text-xs text-[var(--ink-muted)]">
                        <span>Rank: {matOutput.data.rank}</span>
                        <span>Residual ‖Ax − b‖₂ = {matOutput.data.residual_norm.toExponential(4)}</span>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-5 rounded-lg border border-[var(--border-hair)] bg-[var(--surface-muted)]/50 p-3.5 space-y-3">
            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  ['rk4_2', '2nd-Order RK4'],
                  ['rk4_1', '1st-Order RK4'],
                  ['nintegrate', 'Simpson Integral'],
                  ['nroots', 'Root Finder'],
                  ['fft', '1D FFT'],
                  ['stats', 'Stats'],
                  ['linreg', 'LinReg'],
                  ['normal_cdf', 'Normal CDF'],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => {
                    setNumKind(k);
                    runNumeric(k);
                  }}
                  className={`rounded px-2.5 py-1 text-xs font-mono-code cursor-pointer ${
                    numKind === k
                      ? 'bg-[var(--cobalt)] text-white'
                      : 'border border-[var(--border-hair)] bg-[var(--surface)] text-[var(--ink)]'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            {numKind === 'fft' ? (
              <div className="space-y-2 text-xs font-mono-code">
                <div>
                  <label className="block text-[var(--ink-muted)] mb-1">
                    Signal samples (comma-separated floats)
                  </label>
                  <textarea
                    rows={3}
                    value={fftStr}
                    onChange={(e) => setFftStr(e.target.value)}
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-[var(--ink)]"
                  />
                </div>
                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      const next = '1, 0, -1, 0, 1, 0, -1, 0';
                      setFftStr(next);
                      runNumeric('fft', next);
                    }}
                    className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-0.5 text-[11px] hover:border-[var(--cobalt)] cursor-pointer"
                  >
                    cos(πn/2)
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const next = '1, 0.7071, 0, -0.7071, -1, -0.7071, 0, 0.7071';
                      setFftStr(next);
                      runNumeric('fft', next);
                    }}
                    className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-0.5 text-[11px] hover:border-[var(--cobalt)] cursor-pointer"
                  >
                    8-pt Cosine
                  </button>
                </div>
              </div>
            ) : numKind === 'stats' ? (
              <div className="space-y-2 text-xs font-mono-code">
                <label className="block text-[var(--ink-muted)] mb-1">
                  Sample values (comma or space separated)
                </label>
                <textarea
                  rows={3}
                  value={statsData}
                  onChange={(e) => setStatsData(e.target.value)}
                  className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-[var(--ink)]"
                />
              </div>
            ) : numKind === 'linreg' ? (
              <div className="space-y-2 text-xs font-mono-code">
                <div>
                  <label className="block text-[var(--ink-muted)] mb-1">x vector</label>
                  <input
                    value={linregX}
                    onChange={(e) => setLinregX(e.target.value)}
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-[var(--ink)]"
                  />
                </div>
                <div>
                  <label className="block text-[var(--ink-muted)] mb-1">y vector</label>
                  <input
                    value={linregY}
                    onChange={(e) => setLinregY(e.target.value)}
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-[var(--ink)]"
                  />
                </div>
              </div>
            ) : numKind === 'normal_cdf' ? (
              <div className="grid grid-cols-3 gap-2 text-xs font-mono-code">
                <div>
                  <label className="block text-[var(--ink-muted)] mb-1">x</label>
                  <input
                    value={normX}
                    onChange={(e) => setNormX(e.target.value)}
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
                  />
                </div>
                <div>
                  <label className="block text-[var(--ink-muted)] mb-1">μ</label>
                  <input
                    value={normMu}
                    onChange={(e) => setNormMu(e.target.value)}
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
                  />
                </div>
                <div>
                  <label className="block text-[var(--ink-muted)] mb-1">σ</label>
                  <input
                    value={normSigma}
                    onChange={(e) => setNormSigma(e.target.value)}
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
                  />
                </div>
              </div>
            ) : numKind === 'nintegrate' || numKind === 'nroots' ? (
              <div className="space-y-2 text-xs font-mono-code">
                <div>
                  <label className="block text-[var(--ink-muted)] mb-1">f(x)</label>
                  <input
                    value={exprStr}
                    onChange={(e) => setExprStr(e.target.value)}
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-[var(--ink)]"
                  />
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[var(--ink-muted)] mb-1">a</label>
                    <input
                      value={boundsA}
                      onChange={(e) => setBoundsA(e.target.value)}
                      className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-[var(--ink)]"
                    />
                  </div>
                  <div>
                    <label className="block text-[var(--ink-muted)] mb-1">b</label>
                    <input
                      value={boundsB}
                      onChange={(e) => setBoundsB(e.target.value)}
                      className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-[var(--ink)]"
                    />
                  </div>
                </div>
              </div>
            ) : (
              <div className="space-y-2 text-xs font-mono-code">
                <div>
                  <label className="block text-[var(--ink-muted)] mb-1">
                    {numKind === 'rk4_1' ? "y' = f(t, y)" : "y'' = f(t, y, v)  [v = y']"}
                  </label>
                  <input
                    value={numKind === 'rk4_1' ? rk1Rhs : rk2Rhs}
                    onChange={(e) =>
                      numKind === 'rk4_1'
                        ? setRk1Rhs(e.target.value)
                        : setRk2Rhs(e.target.value)
                    }
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-[var(--ink)]"
                  />
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[var(--ink-muted)] mb-1">t0</label>
                    <input
                      value={t0Str}
                      onChange={(e) => setT0Str(e.target.value)}
                      className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
                    />
                  </div>
                  <div>
                    <label className="block text-[var(--ink-muted)] mb-1">t1</label>
                    <input
                      value={t1Str}
                      onChange={(e) => setT1Str(e.target.value)}
                      className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
                    />
                  </div>
                  <div>
                    <label className="block text-[var(--ink-muted)] mb-1">y(t0)</label>
                    <input
                      value={y0Str}
                      onChange={(e) => setY0Str(e.target.value)}
                      className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
                    />
                  </div>
                  {numKind === 'rk4_2' && (
                    <div>
                      <label className="block text-[var(--ink-muted)] mb-1">v(t0)</label>
                      <input
                        value={v0Str}
                        onChange={(e) => setV0Str(e.target.value)}
                        className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
                      />
                    </div>
                  )}
                </div>
              </div>
            )}

            <button
              type="button"
              onClick={() => runNumeric()}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-md bg-[var(--cobalt)] px-3 py-2 text-xs font-medium text-white hover:opacity-90 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" /> Compute Numeric Result
            </button>
          </div>

          <div className="lg:col-span-7 rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-4 space-y-3">
            <div className="flex items-center justify-between border-b border-[var(--border-hair)] pb-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Numeric Output
              </h3>
              {numOut && (
                <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                  {numOut.elapsedMs.toFixed(2)} ms
                </span>
              )}
            </div>

            {numOut && !numOut.data.ok && (
              <p className="font-mono-code text-xs text-[var(--crimson)]">{numOut.data.error}</p>
            )}

            {numOut?.data.ok && numOut.data.kind === 'nintegrate' && (
              <div className="space-y-1">
                <div className="text-xs text-[var(--ink-muted)]">Adaptive Simpson Integral:</div>
                <div className="font-mono-code text-2xl font-semibold text-[var(--ink)]">
                  {numOut.data.value.toPrecision(12)}
                </div>
              </div>
            )}

            {numOut?.data.ok && numOut.data.kind === 'nroots' && (
              <div className="space-y-2">
                <div className="text-xs text-[var(--ink-muted)]">
                  Found {numOut.data.roots.length} root(s) in [{boundsA}, {boundsB}]:
                </div>
                <div className="flex flex-wrap gap-2 font-mono-code text-xs">
                  {numOut.data.roots.map((r, i) => (
                    <span
                      key={i}
                      className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)] px-2.5 py-1 text-[var(--ink)]"
                    >
                      x_{i + 1} ≈ {r.toPrecision(10)}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {numOut?.data.ok && (numOut.data.kind === 'rk4_1' || numOut.data.kind === 'rk4_2') && (
              <div className="space-y-2">
                <canvas
                  ref={plotCanvasRef}
                  className="w-full h-[240px] rounded border border-[var(--border-hair)]"
                />
                <div className="flex flex-wrap gap-4 font-mono-code text-xs text-[var(--ink-muted)]">
                  <span>Steps: {numOut.data.points.length - 1}</span>
                  <span>
                    Final y(t1) = {numOut.data.points[numOut.data.points.length - 1][1].toPrecision(8)}
                  </span>
                  {numOut.data.kind === 'rk4_2' && (
                    <span>
                      Final v(t1) = {numOut.data.points[numOut.data.points.length - 1][2].toPrecision(8)}
                    </span>
                  )}
                </div>
              </div>
            )}

            {numOut?.data.ok && numOut.data.kind === 'fft' && (
              <div className="space-y-3">
                <canvas
                  ref={fftCanvasRef}
                  className="w-full h-[210px] rounded border border-[var(--border-hair)]"
                />
                <div className="text-xs font-mono-code text-[var(--ink-muted)]">
                  Spectrum bins (N = {numOut.data.n}):
                </div>
                <div className="flex flex-wrap gap-1.5 font-mono-code text-[11px]">
                  {numOut.data.bins.slice(0, 16).map((b) => (
                    <span
                      key={b.k}
                      className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)] px-2 py-0.5 text-[var(--ink)]"
                    >
                      k={b.k}: |X|={b.mag.toFixed(2)}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {numOut?.data.ok && numOut.data.kind === 'stats' && (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono-code text-xs">
                {[
                  ['n', String(numOut.data.count)],
                  ['Mean', numOut.data.mean.toPrecision(6)],
                  ['Median', numOut.data.median.toPrecision(6)],
                  ['Q1 / Q3', `${numOut.data.q1.toPrecision(5)} / ${numOut.data.q3.toPrecision(5)}`],
                  ['Min / Max', `${numOut.data.min.toPrecision(5)} / ${numOut.data.max.toPrecision(5)}`],
                  ['Std (sample)', numOut.data.std_sample.toPrecision(6)],
                  ['Std (pop)', numOut.data.std_pop.toPrecision(6)],
                  ['Var (sample)', numOut.data.variance_sample.toPrecision(6)],
                  ['Var (pop)', numOut.data.variance_pop.toPrecision(6)],
                ].map(([label, val]) => (
                  <div
                    key={label}
                    className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)]/60 p-2"
                  >
                    <div className="text-[10px] uppercase text-[var(--ink-muted)]">{label}</div>
                    <div className="font-semibold text-[var(--ink)]">{val}</div>
                  </div>
                ))}
              </div>
            )}

            {numOut?.data.ok && numOut.data.kind === 'linreg' && (
              <div className="space-y-3">
                <canvas
                  ref={linregCanvasRef}
                  className="w-full h-[210px] rounded border border-[var(--border-hair)]"
                />
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono-code text-xs">
                  {[
                    ['Slope m', numOut.data.slope.toPrecision(6)],
                    ['Intercept b', numOut.data.intercept.toPrecision(6)],
                    ['R²', numOut.data.r_squared.toPrecision(6)],
                    ['RMSE', numOut.data.rmse.toPrecision(5)],
                  ].map(([label, val]) => (
                    <div
                      key={label}
                      className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)]/60 p-2"
                    >
                      <div className="text-[10px] uppercase text-[var(--ink-muted)]">{label}</div>
                      <div className="font-semibold text-[var(--ink)]">{val}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {numOut?.data.ok && numOut.data.kind === 'normal_cdf' && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 font-mono-code text-xs">
                {[
                  ['CDF Φ(x)', numOut.data.cdf.toPrecision(8)],
                  ['PDF φ(x)', numOut.data.pdf.toPrecision(8)],
                  ['erf(z)', numOut.data.erf.toPrecision(8)],
                ].map(([label, val]) => (
                  <div
                    key={label}
                    className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)]/60 p-2.5"
                  >
                    <div className="text-[10px] uppercase text-[var(--ink-muted)]">{label}</div>
                    <div className="text-base font-semibold text-[var(--ink)]">{val}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
