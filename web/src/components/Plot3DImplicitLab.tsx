import React from 'react';
import { Box, Play, RotateCcw } from 'lucide-react';
import { MathTex } from './MathTex';
import {
  type ImplicitPlotResult,
  type QedxRuntime,
  type Surface3DResult,
  sampleImplicit2d,
  sampleSurface3d,
} from '../lib/qedxWasm';

const IMPLICIT_PRESETS = [
  { label: 'Circle (x²+y²=4)', expr: 'x^2 + y^2 - 4', paramA: 1.0, range: 3.2 },
  { label: 'Elliptic Curve', expr: 'y^2 - (x^3 - a*x + 1)', paramA: 2.0, range: 3.5 },
  { label: 'Heart Curve', expr: '(x^2 + y^2 - 1)^3 - x^2*y^3 = 0', paramA: 1.0, range: 1.6 },
  { label: 'Wave Contours', expr: 'sin(a*x) + cos(a*y) - 0.5', paramA: 2.2, range: 4.0 },
];

const SURFACE_PRESETS = [
  { label: 'Saddle (x²-y²)', expr: 'a*(x^2 - y^2)', paramA: 0.4, range: 2.8 },
  { label: 'Ripple Wave', expr: 'a*sin(sqrt(x^2 + y^2)*2)', paramA: 1.4, range: 4.0 },
  { label: 'Eggbox', expr: 'sin(a*x)*cos(a*y)', paramA: 1.5, range: 3.2 },
  { label: 'Gaussian Peak', expr: 'a*exp(-(x^2 + y^2)/3)', paramA: 2.4, range: 3.5 },
];

function colorRamp(t: number): string {
  const c = Math.max(0, Math.min(1, t));
  // Smooth cobalt -> emerald -> amber ramp
  const r = c < 0.5 ? Math.round(30 + (c * 2) * 10) : Math.round(40 + ((c - 0.5) * 2) * 200);
  const g = c < 0.5 ? Math.round(70 + (c * 2) * 120) : Math.round(190 - ((c - 0.5) * 2) * 50);
  const b = c < 0.5 ? Math.round(215 - (c * 2) * 70) : Math.round(145 - ((c - 0.5) * 2) * 115);
  return `rgb(${r}, ${g}, ${b})`;
}

export const Plot3DImplicitLab: React.FC<{ rt: QedxRuntime }> = ({ rt }) => {
  const [mode, setMode] = React.useState<'implicit' | 'surface'>('surface');
  const [expr, setExpr] = React.useState(SURFACE_PRESETS[1].expr);
  const [paramA, setParamA] = React.useState(SURFACE_PRESETS[1].paramA);
  const [range, setRange] = React.useState(SURFACE_PRESETS[1].range);

  // Orbit camera for 3D surface
  const [yaw, setYaw] = React.useState(0.68);
  const [pitch, setPitch] = React.useState(0.55);
  const [zoom, setZoom] = React.useState(1.0);
  const dragRef = React.useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);

  const [impOut, setImpOut] = React.useState<{ data: ImplicitPlotResult; elapsedMs: number } | null>(null);
  const [surfOut, setSurfOut] = React.useState<{ data: Surface3DResult; elapsedMs: number } | null>(null);
  const canvasRef = React.useRef<HTMLCanvasElement | null>(null);

  const runPlot = React.useCallback(
    (
      nextMode = mode,
      nextExpr = expr,
      nextA = paramA,
      nextRange = range
    ) => {
      const pStr = `a=${nextA.toFixed(3)}`;
      if (nextMode === 'implicit') {
        setImpOut(sampleImplicit2d(rt, nextExpr, pStr, -nextRange, nextRange, -nextRange, nextRange, 72));
      } else {
        setSurfOut(sampleSurface3d(rt, nextExpr, pStr, -nextRange, nextRange, -nextRange, nextRange, 28));
      }
    },
    [rt, mode, expr, paramA, range]
  );

  React.useEffect(() => {
    runPlot();
  }, [runPlot]);

  // Canvas Rendering
  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const w = 720;
    const h = 440;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--surface').trim() || '#FFFFFF';
    const gridColor = cs.getPropertyValue('--border-hair').trim() || '#E4E2DC';
    const inkColor = cs.getPropertyValue('--ink').trim() || '#18181B';
    const inkMuted = cs.getPropertyValue('--ink-muted').trim() || '#52525B';
    const cobalt = cs.getPropertyValue('--cobalt').trim() || '#1E40AF';

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    if (mode === 'implicit' && impOut?.data.ok) {
      const xmin = -range;
      const xmax = range;
      const ymin = -range;
      const ymax = range;
      const side = Math.min(w, h) - 48;
      const offX = (w - side) * 0.5;
      const offY = (h - side) * 0.5;
      const toPx = (x: number) => offX + ((x - xmin) / (xmax - xmin)) * side;
      const toPy = (y: number) => offY + side - ((y - ymin) / (ymax - ymin)) * side;

      // Bounding box + axes
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.strokeRect(offX, offY, side, side);
      ctx.strokeStyle = inkMuted;
      ctx.beginPath();
      ctx.moveTo(offX, toPy(0));
      ctx.lineTo(offX + side, toPy(0));
      ctx.moveTo(toPx(0), offY);
      ctx.lineTo(toPx(0), offY + side);
      ctx.stroke();

      // Zero level-set segments
      ctx.strokeStyle = cobalt;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (const [x1, y1, x2, y2] of impOut.data.segments ?? []) {
        ctx.moveTo(toPx(x1), toPy(y1));
        ctx.lineTo(toPx(x2), toPy(y2));
      }
      ctx.stroke();

      ctx.fillStyle = inkMuted;
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillText(`x, y ∈ [-${range.toFixed(1)}, ${range.toFixed(1)}] · ${(impOut.data.segments ?? []).length} segments`, 16, h - 10);
    } else if (mode === 'surface' && surfOut?.data.ok) {
      const { nx = 0, ny = 0, xs = [], ys = [], zs = [], z_min = -1, z_max = 1 } = surfOut.data;
      if (nx < 2 || ny < 2) {
        ctx.restore();
        return;
      }
      const zSpan = Math.max(1e-6, z_max - z_min);
      const scaleXY = 2.0 / Math.max(1e-6, range * 2);
      const scaleZ = 1.15 / Math.max(2.0, zSpan);

      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const cosP = Math.cos(pitch);
      const sinP = Math.sin(pitch);

      const proj = (x: number, y: number, z: number) => {
        const nxv = x * scaleXY;
        const nyv = y * scaleXY;
        const nzv = (z - 0.5 * (z_min + z_max)) * scaleZ;
        // Rotate around Z (yaw) then X (pitch)
        const rx = nxv * cosY - nyv * sinY;
        const ry = nxv * sinY + nyv * cosY;
        const rz = nzv;
        const py = ry * cosP - rz * sinP;
        const pz = ry * sinP + rz * cosP;
        const camDist = 3.8;
        const persp = (255 * zoom) / Math.max(0.8, camDist - py);
        return {
          sx: w * 0.5 + rx * persp,
          sy: h * 0.53 - pz * persp,
          depth: py,
        };
      };

      const quads: {
        pts: { sx: number; sy: number }[];
        depth: number;
        color: string;
      }[] = [];

      for (let iy = 0; iy < ny - 1; iy++) {
        for (let ix = 0; ix < nx - 1; ix++) {
          const z00 = zs[iy * nx + ix];
          const z10 = zs[iy * nx + ix + 1];
          const z11 = zs[(iy + 1) * nx + ix + 1];
          const z01 = zs[(iy + 1) * nx + ix];
          if (z00 === null || z10 === null || z11 === null || z01 === null) continue;

          const p00 = proj(xs[ix], ys[iy], z00);
          const p10 = proj(xs[ix + 1], ys[iy], z10);
          const p11 = proj(xs[ix + 1], ys[iy + 1], z11);
          const p01 = proj(xs[ix], ys[iy + 1], z01);
          const avgZ = 0.25 * (z00 + z10 + z11 + z01);
          const depth = 0.25 * (p00.depth + p10.depth + p11.depth + p01.depth);
          quads.push({
            pts: [p00, p10, p11, p01],
            depth,
            color: colorRamp((avgZ - z_min) / zSpan),
          });
        }
      }

      // Painter's sort: farthest first
      quads.sort((a, b) => a.depth - b.depth);
      ctx.strokeStyle = 'rgba(20,24,35,0.22)';
      ctx.lineWidth = 0.7;
      for (const q of quads) {
        ctx.fillStyle = q.color;
        ctx.beginPath();
        ctx.moveTo(q.pts[0].sx, q.pts[0].sy);
        ctx.lineTo(q.pts[1].sx, q.pts[1].sy);
        ctx.lineTo(q.pts[2].sx, q.pts[2].sy);
        ctx.lineTo(q.pts[3].sx, q.pts[3].sy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }

      ctx.fillStyle = inkColor;
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillText(
        `Drag canvas to orbit · z ∈ [${z_min.toFixed(2)}, ${z_max.toFixed(2)}]`,
        16,
        h - 10
      );
    }

    ctx.restore();
  }, [mode, impOut, surfOut, range, yaw, pitch, zoom]);

  const activeOut = mode === 'implicit' ? impOut : surfOut;
  const presets = mode === 'implicit' ? IMPLICIT_PRESETS : SURFACE_PRESETS;
  const hasParamA = activeOut?.data.free_params?.includes('a') ?? expr.includes('a');

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Box className="w-4 h-4 text-[var(--cobalt)]" />
          <span className="text-sm font-semibold text-[var(--ink)]">
            Implicit Curve &amp; 3D Surface Plotter
          </span>
        </div>

        <div className="flex rounded-lg border border-[var(--border-hair)] bg-[var(--surface-muted)] p-0.5 text-xs font-mono-code">
          <button
            type="button"
            onClick={() => {
              setMode('surface');
              const p = SURFACE_PRESETS[1];
              setExpr(p.expr);
              setParamA(p.paramA);
              setRange(p.range);
            }}
            className={`rounded-md px-3 py-1 cursor-pointer ${
              mode === 'surface' ? 'bg-[var(--cobalt)] text-white' : 'text-[var(--ink-muted)]'
            }`}
          >
            3D Surface z=f(x,y)
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('implicit');
              const p = IMPLICIT_PRESETS[1];
              setExpr(p.expr);
              setParamA(p.paramA);
              setRange(p.range);
            }}
            className={`rounded-md px-3 py-1 cursor-pointer ${
              mode === 'implicit' ? 'bg-[var(--cobalt)] text-white' : 'text-[var(--ink-muted)]'
            }`}
          >
            Implicit F(x,y)=0
          </button>
        </div>
      </div>

      {/* Presets */}
      <div className="flex flex-wrap gap-1.5">
        {presets.map((p) => (
          <button
            key={p.label}
            type="button"
            onClick={() => {
              setExpr(p.expr);
              setParamA(p.paramA);
              setRange(p.range);
            }}
            className="rounded border border-[var(--border-hair)] bg-[var(--surface-muted)]/60 px-2.5 py-1 font-mono-code text-xs text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-4 rounded-lg border border-[var(--border-hair)] bg-[var(--surface-muted)]/40 p-3.5 space-y-3">
          <div>
            <label className="block text-xs font-mono-code text-[var(--ink-muted)] mb-1">
              {mode === 'surface' ? 'Surface z = f(x, y)' : 'Implicit equation F(x, y) = 0'}
            </label>
            <input
              value={expr}
              onChange={(e) => setExpr(e.target.value)}
              className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 font-mono-code text-xs text-[var(--ink)]"
            />
          </div>

          {activeOut?.data.latex && (
            <div className="rounded border border-[var(--border-hair)] bg-[var(--surface)] p-2 overflow-x-auto">
              <MathTex tex={activeOut.data.latex} />
            </div>
          )}

          <div>
            <label className="flex justify-between text-xs font-mono-code text-[var(--ink-muted)] mb-1">
              <span>Domain half-width</span>
              <span>±{range.toFixed(1)}</span>
            </label>
            <input
              type="range"
              min="1.0"
              max="6.0"
              step="0.2"
              value={range}
              onChange={(e) => setRange(parseFloat(e.target.value))}
              className="w-full"
            />
          </div>

          {hasParamA && (
            <div>
              <label className="flex justify-between text-xs font-mono-code text-[var(--ink-muted)] mb-1">
                <span>Parameter a</span>
                <span>{paramA.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min="-3.0"
                max="3.0"
                step="0.1"
                value={paramA}
                onChange={(e) => setParamA(parseFloat(e.target.value))}
                className="w-full"
              />
            </div>
          )}

          {mode === 'surface' && (
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(2.2, z * 1.15))}
                className="flex-1 rounded border border-[var(--border-hair)] bg-[var(--surface)] py-1 text-xs font-mono-code cursor-pointer"
              >
                Zoom +
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(0.55, z / 1.15))}
                className="flex-1 rounded border border-[var(--border-hair)] bg-[var(--surface)] py-1 text-xs font-mono-code cursor-pointer"
              >
                Zoom −
              </button>
              <button
                type="button"
                onClick={() => {
                  setYaw(0.68);
                  setPitch(0.55);
                  setZoom(1.0);
                }}
                className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1 text-xs cursor-pointer"
                title="Reset Orbit"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          <button
            type="button"
            onClick={() => runPlot()}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-md bg-[var(--cobalt)] px-3 py-2 text-xs font-medium text-white cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" /> Re-Sample Plot
          </button>

          {activeOut && !activeOut.data.ok && (
            <p className="font-mono-code text-xs text-[var(--crimson)]">{activeOut.data.error}</p>
          )}
          {activeOut && (
            <div className="font-mono-code text-[11px] text-[var(--ink-muted)]">
              WASM evaluation: {activeOut.elapsedMs.toFixed(2)} ms
            </div>
          )}
        </div>

        <div className="lg:col-span-8">
          <canvas
            ref={canvasRef}
            onPointerDown={(e) => {
              if (mode !== 'surface') return;
              dragRef.current = { x: e.clientX, y: e.clientY, yaw, pitch };
            }}
            onPointerMove={(e) => {
              if (!dragRef.current || mode !== 'surface') return;
              const dx = e.clientX - dragRef.current.x;
              const dy = e.clientY - dragRef.current.y;
              setYaw(dragRef.current.yaw - dx * 0.01);
              setPitch(Math.max(-1.4, Math.min(1.4, dragRef.current.pitch + dy * 0.01)));
            }}
            onPointerUp={() => {
              dragRef.current = null;
            }}
            onPointerLeave={() => {
              dragRef.current = null;
            }}
            className={`w-full h-[440px] rounded-lg border border-[var(--border-hair)] ${
              mode === 'surface' ? 'cursor-grab active:cursor-grabbing' : ''
            }`}
          />
        </div>
      </div>
    </div>
  );
};
