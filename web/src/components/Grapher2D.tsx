import React from 'react';
import {
  Eye,
  EyeOff,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Trash2,
  ZoomIn,
  ZoomOut,
  Download,
} from 'lucide-react';
import { MathTex } from './MathTex';
import {
  type ParametricPlotResult,
  type PlotSampleResult,
  type QedxRuntime,
  sampleParametric2d,
  samplePlot2d,
} from '../lib/qedxWasm';

interface CurveSpec {
  id: string;
  expr: string;
  color: string;
  visible: boolean;
}

interface ParamState {
  value: number;
  min: number;
  max: number;
  step: number;
  playing: boolean;
  dir: 1 | -1;
}

interface ViewBox {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
}

type CurveMode = 'cartesian' | 'parametric' | 'polar' | 'inequality';
type IneqOp = '<=' | '>=' | '<' | '>';

interface SampledCurve {
  spec: CurveSpec;
  mode: CurveMode;
  ineqOp?: IneqOp;
  result: PlotSampleResult;
  paramResult?: ParametricPlotResult;
  elapsedMs: number;
}

type ClassifiedCurve =
  | { mode: 'cartesian'; expr: string }
  | { mode: 'inequality'; op: IneqOp; expr: string }
  | { mode: 'polar'; rExpr: string; xExpr: string; yExpr: string }
  | { mode: 'parametric'; xExpr: string; yExpr: string };

function classifyCurveExpr(raw: string): ClassifiedCurve {
  const s = raw.trim();

  // Inequality: y <= expr, y < expr, y >= expr, y > expr
  const ineqMatch = s.match(/^y\s*(<=|>=|<|>)\s*(.+)$/);
  if (ineqMatch) {
    return {
      mode: 'inequality',
      op: ineqMatch[1] as IneqOp,
      expr: ineqMatch[2].trim(),
    };
  }

  // Polar: r = expr, r(theta) = expr, r(t) = expr
  const polarMatch = s.match(/^(?:r|r\(theta\)|r\(θ\)|r\(t\))\s*=\s*(.+)$/);
  if (polarMatch) {
    const rExpr = polarMatch[1].trim().replace(/θ/g, 'theta').replace(/\btheta\b/g, 't');
    return {
      mode: 'polar',
      rExpr,
      xExpr: `(${rExpr})*cos(t)`,
      yExpr: `(${rExpr})*sin(t)`,
    };
  }

  // Parametric: (x(t), y(t))
  if (s.startsWith('(') && s.endsWith(')')) {
    let depth = 0;
    let splitIdx = -1;
    let validOuter = true;
    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (ch === '(') depth++;
      else if (ch === ')') {
        depth--;
        if (depth < 0 || (depth === 0 && i < s.length - 1)) {
          validOuter = false;
          break;
        }
      } else if (ch === ',' && depth === 1) {
        if (splitIdx !== -1) {
          validOuter = false;
          break;
        }
        splitIdx = i;
      }
    }
    if (validOuter && splitIdx > 1 && depth === 0) {
      const xExpr = s
        .slice(1, splitIdx)
        .trim()
        .replace(/θ/g, 'theta')
        .replace(/\btheta\b/g, 't');
      const yExpr = s
        .slice(splitIdx + 1, -1)
        .trim()
        .replace(/θ/g, 'theta')
        .replace(/\btheta\b/g, 't');
      if (xExpr && yExpr) {
        return { mode: 'parametric', xExpr, yExpr };
      }
    }
  }

  return { mode: 'cartesian', expr: s };
}

const PALETTE = ['#2563EB', '#059669', '#DC2626', '#D97706', '#7C3AED', '#0891B2'];
const DEFAULT_VIEW: ViewBox = { xMin: -6.5, xMax: 6.5, yMin: -4.2, yMax: 4.2 };

const PRESETS: {
  label: string;
  curves: string[];
  params?: Record<string, number>;
  view?: ViewBox;
  tMin?: number;
  tMax?: number;
}[] = [
  {
    label: 'Wave (a*sin(b*x))',
    curves: ['a*sin(b*x)', '0.25*x^2 - 2'],
    params: { a: 1.5, b: 2.0 },
    view: { xMin: -6.5, xMax: 6.5, yMin: -4.2, yMax: 4.2 },
  },
  {
    label: 'Polar Rose (r = a*cos(3*theta))',
    curves: ['r = a*cos(3*theta)'],
    params: { a: 2.5 },
    view: { xMin: -3.5, xMax: 3.5, yMin: -3.0, yMax: 3.0 },
    tMin: 0,
    tMax: 6.2832,
  },
  {
    label: 'Lissajous (sin(2*t), sin(3*t))',
    curves: ['(a*sin(2*t), sin(3*t))'],
    params: { a: 1.5 },
    view: { xMin: -2.2, xMax: 2.2, yMin: -1.6, yMax: 1.6 },
    tMin: 0,
    tMax: 6.2832,
  },
  {
    label: 'Inequality (y <= sin(x) + 0.5)',
    curves: ['y <= sin(x) + 0.5', 'y > -0.5*x + 0.2'],
    view: { xMin: -6.0, xMax: 6.0, yMin: -3.0, yMax: 3.0 },
  },
  {
    label: 'Hole ((x^2-1)/(x-1))',
    curves: ['(x^2 - 1)/(x - 1)', 'x^2 - 2'],
    view: { xMin: -4.5, xMax: 4.5, yMin: -3.2, yMax: 4.8 },
  },
  {
    label: 'Asymptote (1/(x-1))',
    curves: ['1/(x - 1)', 'atan(x)'],
    view: { xMin: -5.0, xMax: 6.0, yMin: -4.5, yMax: 4.5 },
  },
  {
    label: 'Gaussian (exp(-x^2/2))',
    curves: ['a*exp(-x^2/2)', 'exp(-x^2/2)*(-x)'],
    params: { a: 2.2 },
    view: { xMin: -4.5, xMax: 4.5, yMin: -1.8, yMax: 3.0 },
  },
  {
    label: 'Hyperbolic (tanh(a*x))',
    curves: ['tanh(a*x)', '1 - tanh(a*x)^2'],
    params: { a: 1.5 },
    view: { xMin: -5.0, xMax: 5.0, yMin: -1.8, yMax: 2.2 },
  },
];

function niceStep(rawSpan: number): number {
  const rough = rawSpan / 8;
  if (!Number.isFinite(rough) || rough <= 0) return 1;
  const exp = Math.floor(Math.log10(rough));
  const base = Math.pow(10, exp);
  const frac = rough / base;
  if (frac < 1.5) return 1 * base;
  if (frac < 3.5) return 2 * base;
  if (frac < 7.5) return 5 * base;
  return 10 * base;
}

function formatTick(v: number): string {
  if (Math.abs(v) < 1e-10) return '0';
  if (Math.abs(v) >= 1000 || Math.abs(v) < 0.005) return v.toExponential(1);
  return Number(v.toPrecision(4)).toString();
}

export const Grapher2D: React.FC<{ rt: QedxRuntime }> = ({ rt }) => {
  const [curves, setCurves] = React.useState<CurveSpec[]>([
    { id: 'c1', expr: 'a*sin(b*x)', color: PALETTE[0], visible: true },
    { id: 'c2', expr: '0.25*x^2 - 2', color: PALETTE[1], visible: true },
  ]);
  const [params, setParams] = React.useState<Record<string, ParamState>>({
    a: { value: 1.5, min: -5, max: 5, step: 0.05, playing: false, dir: 1 },
    b: { value: 2.0, min: -5, max: 5, step: 0.05, playing: false, dir: 1 },
  });
  const [view, setView] = React.useState<ViewBox>(DEFAULT_VIEW);
  const [tRange, setTRange] = React.useState<{ min: number; max: number }>({
    min: 0,
    max: 6.2832,
  });
  const [hoverInfo, setHoverInfo] = React.useState<{
    x: number;
    y: number;
    px: number;
    py: number;
    kind: 'curve' | 'root' | 'extremum' | 'hole';
    color: string;
  } | null>(null);
  const [themeRevision, setThemeRevision] = React.useState(0);

  const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
  const containerRef = React.useRef<HTMLDivElement | null>(null);
  const dragRef = React.useRef<{ x: number; y: number; startView: ViewBox } | null>(null);
  const nextIdRef = React.useRef(3);

  // Observe dark/light class changes on <html> to repaint canvas immediately
  React.useEffect(() => {
    const observer = new MutationObserver(() => setThemeRevision((r) => r + 1));
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['class'],
    });
    return () => observer.disconnect();
  }, []);

  // Animate playing parameter sliders
  const anyPlaying = React.useMemo(
    () => Object.values(params).some((p) => p.playing),
    [params]
  );

  React.useEffect(() => {
    if (!anyPlaying) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      setParams((prev) => {
        const next: Record<string, ParamState> = {};
        let changed = false;
        for (const [k, st] of Object.entries(prev)) {
          if (!st.playing) {
            next[k] = st;
            continue;
          }
          changed = true;
          const speed = (st.max - st.min) * 0.28;
          let val = st.value + st.dir * speed * dt;
          let dir = st.dir;
          if (val >= st.max) {
            val = st.max;
            dir = -1;
          } else if (val <= st.min) {
            val = st.min;
            dir = 1;
          }
          next[k] = { ...st, value: Number(val.toFixed(3)), dir };
        }
        return changed ? next : prev;
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [anyPlaying]);

  const paramsStr = React.useMemo(
    () =>
      Object.entries(params)
        .map(([k, v]) => `${k}=${v.value}`)
        .join('; '),
    [params]
  );

  const sampled: SampledCurve[] = React.useMemo(() => {
    const tMin = Number.isFinite(tRange.min) ? tRange.min : 0;
    const tMax = Number.isFinite(tRange.max) && tRange.max > tMin ? tRange.max : tMin + 6.2832;
    return curves.map((spec) => {
      const cls = classifyCurveExpr(spec.expr);
      if (cls.mode === 'parametric' || cls.mode === 'polar') {
        const { data, elapsedMs } = sampleParametric2d(
          rt,
          cls.xExpr,
          cls.yExpr,
          paramsStr,
          tMin,
          tMax,
          360
        );
        return {
          spec,
          mode: cls.mode,
          paramResult: data,
          result: {
            ok: data.ok,
            error: data.error,
            free_params: data.free_params,
            segments: data.segments,
          },
          elapsedMs,
        };
      }
      const { data, elapsedMs } = samplePlot2d(
        rt,
        cls.expr,
        paramsStr,
        view.xMin,
        view.xMax,
        360
      );
      return {
        spec,
        mode: cls.mode,
        ineqOp: cls.mode === 'inequality' ? cls.op : undefined,
        result: data,
        elapsedMs,
      };
    });
  }, [rt, curves, paramsStr, view.xMin, view.xMax, tRange.min, tRange.max]);

  const detectedParams = React.useMemo(() => {
    const names = new Set<string>();
    for (const s of sampled) {
      for (const p of s.result.free_params ?? []) {
        names.add(p);
      }
    }
    return Array.from(names).sort();
  }, [sampled]);

  // Register newly discovered parameters lazily
  React.useEffect(() => {
    setParams((prev) => {
      let missing = false;
      for (const p of detectedParams) {
        if (!(p in prev)) {
          missing = true;
          break;
        }
      }
      if (!missing) return prev;
      const next = { ...prev };
      for (const p of detectedParams) {
        if (!(p in next)) {
          next[p] = { value: 1.0, min: -5, max: 5, step: 0.05, playing: false, dir: 1 };
        }
      }
      return next;
    });
  }, [detectedParams]);

  // Canvas Resize + Paint
  const drawCanvas = React.useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const rect = container.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(260, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--surface').trim() || '#FFFFFF';
    const gridCol = cs.getPropertyValue('--border-hair').trim() || '#E4E2DC';
    const ink = cs.getPropertyValue('--ink').trim() || '#18181B';
    const inkMuted = cs.getPropertyValue('--ink-muted').trim() || '#52525B';

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const mapX = (x: number) => ((x - view.xMin) / (view.xMax - view.xMin)) * w;
    const mapY = (y: number) => h - ((y - view.yMin) / (view.yMax - view.yMin)) * h;

    // Grid & ticks
    const stepX = niceStep(view.xMax - view.xMin);
    const stepY = niceStep(view.yMax - view.yMin);

    ctx.lineWidth = 1;
    ctx.font = '11px "JetBrains Mono", monospace';

    const startX = Math.ceil(view.xMin / stepX) * stepX;
    for (let gx = startX; gx <= view.xMax + stepX * 0.01; gx += stepX) {
      const px = mapX(gx);
      ctx.strokeStyle = gridCol;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();

      if (Math.abs(gx) > 1e-10) {
        ctx.fillStyle = inkMuted;
        const axisY = Math.min(Math.max(mapY(0), 12), h - 18);
        ctx.fillText(formatTick(gx), px + 3, axisY + 12);
      }
    }

    const startY = Math.ceil(view.yMin / stepY) * stepY;
    for (let gy = startY; gy <= view.yMax + stepY * 0.01; gy += stepY) {
      const py = mapY(gy);
      ctx.strokeStyle = gridCol;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(w, py);
      ctx.stroke();

      if (Math.abs(gy) > 1e-10) {
        ctx.fillStyle = inkMuted;
        const axisX = Math.min(Math.max(mapX(0), 4), w - 42);
        ctx.fillText(formatTick(gy), axisX + 5, py - 3);
      }
    }

    // Principal axes
    ctx.strokeStyle = inkMuted;
    ctx.lineWidth = 1.4;
    if (view.xMin <= 0 && view.xMax >= 0) {
      const ox = mapX(0);
      ctx.beginPath();
      ctx.moveTo(ox, 0);
      ctx.lineTo(ox, h);
      ctx.stroke();
    }
    if (view.yMin <= 0 && view.yMax >= 0) {
      const oy = mapY(0);
      ctx.beginPath();
      ctx.moveTo(0, oy);
      ctx.lineTo(w, oy);
      ctx.stroke();
    }

    // Plot curves + analytic features
    for (const item of sampled) {
      if (!item.spec.visible || !item.result.ok) continue;
      const col = item.spec.color;

      // Vertical asymptote poles
      for (const p of item.result.poles ?? []) {
        const px = mapX(p);
        ctx.save();
        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.45;
        ctx.setLineDash([5, 5]);
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, h);
        ctx.stroke();
        ctx.restore();
      }

      // Inequality half-plane fill
      if (item.mode === 'inequality' && item.ineqOp) {
        const edgeY = item.ineqOp === '>' || item.ineqOp === '>=' ? 0 : h;
        ctx.save();
        ctx.fillStyle = col;
        ctx.globalAlpha = 0.16;
        for (const seg of item.result.segments ?? []) {
          if (seg.length < 2) continue;
          ctx.beginPath();
          ctx.moveTo(mapX(seg[0][0]), edgeY);
          for (const [x, y] of seg) {
            ctx.lineTo(mapX(x), mapY(y));
          }
          ctx.lineTo(mapX(seg[seg.length - 1][0]), edgeY);
          ctx.closePath();
          ctx.fill();
        }
        ctx.restore();
      }

      // Curve segments
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.4;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      if (item.ineqOp === '<' || item.ineqOp === '>') {
        ctx.setLineDash([6, 4]);
      }
      for (const seg of item.result.segments ?? []) {
        if (seg.length < 2) continue;
        ctx.beginPath();
        seg.forEach(([x, y], idx) => {
          const px = mapX(x);
          const py = mapY(y);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
      ctx.restore();

      // Roots (filled circles)
      for (const rx of item.result.roots ?? []) {
        const px = mapX(rx);
        const py = mapY(0);
        if (py >= -10 && py <= h + 10) {
          ctx.fillStyle = col;
          ctx.beginPath();
          ctx.arc(px, py, 4.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Extrema (diamonds)
      for (const [ex, ey] of item.result.extrema ?? []) {
        const px = mapX(ex);
        const py = mapY(ey);
        if (py >= -12 && py <= h + 12) {
          ctx.save();
          ctx.translate(px, py);
          ctx.rotate(Math.PI / 4);
          ctx.fillStyle = bg;
          ctx.strokeStyle = col;
          ctx.lineWidth = 2;
          ctx.fillRect(-3.5, -3.5, 7, 7);
          ctx.strokeRect(-3.5, -3.5, 7, 7);
          ctx.restore();
        }
      }

      // Removable holes (hollow circles)
      for (const [hx, hy] of item.result.holes ?? []) {
        const px = mapX(hx);
        const py = mapY(hy);
        if (py >= -12 && py <= h + 12) {
          ctx.fillStyle = bg;
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          ctx.arc(px, py, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
    }

    // Hover crosshair & badge
    if (hoverInfo) {
      ctx.save();
      ctx.strokeStyle = hoverInfo.color;
      ctx.globalAlpha = 0.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hoverInfo.px, 0);
      ctx.lineTo(hoverInfo.px, h);
      ctx.moveTo(0, hoverInfo.py);
      ctx.lineTo(w, hoverInfo.py);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = hoverInfo.color;
      ctx.strokeStyle = bg;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(hoverInfo.px, hoverInfo.py, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      const tag =
        hoverInfo.kind === 'curve'
          ? `(${hoverInfo.x.toFixed(3)}, ${hoverInfo.y.toFixed(3)})`
          : `${hoverInfo.kind}: (${hoverInfo.x.toFixed(3)}, ${hoverInfo.y.toFixed(3)})`;
      ctx.font = '12px "JetBrains Mono", monospace';
      const tw = ctx.measureText(tag).width + 14;
      const bx = Math.min(Math.max(hoverInfo.px + 10, 6), w - tw - 6);
      const by = Math.max(hoverInfo.py - 28, 8);
      ctx.fillStyle = bg;
      ctx.strokeStyle = gridCol;
      ctx.lineWidth = 1;
      ctx.fillRect(bx, by, tw, 22);
      ctx.strokeRect(bx, by, tw, 22);
      ctx.fillStyle = ink;
      ctx.fillText(tag, bx + 7, by + 15);
    }

    ctx.restore();
  }, [sampled, view, hoverInfo, themeRevision]);

  React.useEffect(() => {
    drawCanvas();
  }, [drawCanvas]);

  React.useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => drawCanvas());
    ro.observe(el);
    return () => ro.disconnect();
  }, [drawCanvas]);

  const zoomBy = (factor: number, anchorX?: number, anchorY?: number) => {
    setView((v) => {
      const cx = anchorX ?? (v.xMin + v.xMax) / 2;
      const cy = anchorY ?? (v.yMin + v.yMax) / 2;
      return {
        xMin: cx + (v.xMin - cx) * factor,
        xMax: cx + (v.xMax - cx) * factor,
        yMin: cy + (v.yMin - cy) * factor,
        yMax: cy + (v.yMax - cy) * factor,
      };
    });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    if (dragRef.current) {
      const dx = px - dragRef.current.x;
      const dy = py - dragRef.current.y;
      const { startView } = dragRef.current;
      const wx = ((startView.xMax - startView.xMin) * dx) / rect.width;
      const wy = ((startView.yMax - startView.yMin) * dy) / rect.height;
      setView({
        xMin: startView.xMin - wx,
        xMax: startView.xMax - wx,
        yMin: startView.yMin + wy,
        yMax: startView.yMax + wy,
      });
      return;
    }

    // Snap hover readout to features first, else nearest curve sample
    const mapX = (x: number) => ((x - view.xMin) / (view.xMax - view.xMin)) * rect.width;
    const mapY = (y: number) => rect.height - ((y - view.yMin) / (view.yMax - view.yMin)) * rect.height;
    let best: typeof hoverInfo = null;
    let bestDist = 18;

    for (const item of sampled) {
      if (!item.spec.visible || !item.result.ok) continue;
      for (const [hx, hy] of item.result.holes ?? []) {
        const d = Math.hypot(mapX(hx) - px, mapY(hy) - py);
        if (d < bestDist) {
          bestDist = d;
          best = { x: hx, y: hy, px: mapX(hx), py: mapY(hy), kind: 'hole', color: item.spec.color };
        }
      }
      for (const rx of item.result.roots ?? []) {
        const d = Math.hypot(mapX(rx) - px, mapY(0) - py);
        if (d < bestDist) {
          bestDist = d;
          best = { x: rx, y: 0, px: mapX(rx), py: mapY(0), kind: 'root', color: item.spec.color };
        }
      }
      for (const [ex, ey] of item.result.extrema ?? []) {
        const d = Math.hypot(mapX(ex) - px, mapY(ey) - py);
        if (d < bestDist) {
          bestDist = d;
          best = { x: ex, y: ey, px: mapX(ex), py: mapY(ey), kind: 'extremum', color: item.spec.color };
        }
      }
      if (!best) {
        for (const seg of item.result.segments ?? []) {
          for (const [cx, cy] of seg) {
            const cpx = mapX(cx);
            const cpy = mapY(cy);
            const d = Math.hypot(cpx - px, cpy - py);
            if (d < bestDist) {
              bestDist = d;
              best = { x: cx, y: cy, px: cpx, py: cpy, kind: 'curve', color: item.spec.color };
            }
          }
        }
      }
    }
    setHoverInfo(best);
  };

  const applyPreset = (p: (typeof PRESETS)[number]) => {
    setCurves(
      p.curves.map((expr, idx) => ({
        id: `p_${Date.now()}_${idx}`,
        expr,
        color: PALETTE[idx % PALETTE.length],
        visible: true,
      }))
    );
    if (p.params) {
      setParams((prev) => {
        const next = { ...prev };
        for (const [k, val] of Object.entries(p.params!)) {
          next[k] = { value: val, min: -5, max: 5, step: 0.05, playing: false, dir: 1 };
        }
        return next;
      });
    }
    if (p.view) setView(p.view);
    if (p.tMin !== undefined && p.tMax !== undefined) {
      setTRange({ min: p.tMin, max: p.tMax });
    }
  };

  const exportPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = 'qedx-plot.png';
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  return (
    <div className="space-y-4">
      {/* Presets bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs font-mono-code text-[var(--ink-muted)] mr-1">Presets:</span>
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => applyPreset(p)}
              className="rounded-md border border-[var(--border-hair)] bg-[var(--surface-muted)] px-2.5 py-1 text-xs font-mono-code text-[var(--ink)] hover:border-[var(--cobalt)] transition-colors cursor-pointer"
            >
              {p.label}
            </button>
          ))}
        </div>
        <span className="text-[11px] font-mono-code text-[var(--ink-muted)]">
          WASM sampled · {sampled.reduce((acc, s) => acc + s.elapsedMs, 0).toFixed(2)} ms
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Expressions + Sliders */}
        <div className="lg:col-span-4 space-y-3">
          <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface-muted)]/60 p-3 space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Expressions (y=, r=, (x,y), y&le;)
              </h3>
              <button
                type="button"
                onClick={() => {
                  const id = `c${nextIdRef.current++}`;
                  setCurves((prev) => [
                    ...prev,
                    { id, expr: 'cos(x)', color: PALETTE[prev.length % PALETTE.length], visible: true },
                  ]);
                }}
                className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-xs font-medium text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" /> Add
              </button>
            </div>

            {sampled.map(({ spec, mode, ineqOp, result, paramResult }) => (
              <div
                key={spec.id}
                className="rounded-md border border-[var(--border-hair)] bg-[var(--surface)] p-2.5 space-y-1.5"
              >
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    aria-label={spec.visible ? 'Hide curve' : 'Show curve'}
                    onClick={() =>
                      setCurves((prev) =>
                        prev.map((c) => (c.id === spec.id ? { ...c, visible: !c.visible } : c))
                      )
                    }
                    className="w-6 h-6 rounded-full flex items-center justify-center border border-[var(--border-hair)] cursor-pointer shrink-0"
                    style={{
                      backgroundColor: spec.visible ? spec.color : 'transparent',
                      color: spec.visible ? '#FFFFFF' : spec.color,
                    }}
                  >
                    {spec.visible ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
                  </button>

                  <input
                    type="text"
                    value={spec.expr}
                    onChange={(e) => {
                      const val = e.target.value;
                      setCurves((prev) =>
                        prev.map((c) => (c.id === spec.id ? { ...c, expr: val } : c))
                      );
                    }}
                    placeholder="y=f(x), r=f(theta), (x(t),y(t)), y<=f(x)"
                    className="w-full min-w-0 rounded border border-[var(--border-hair)] bg-[var(--paper)] px-2 py-1 font-mono-code text-xs text-[var(--ink)] focus:outline-none focus:border-[var(--cobalt)]"
                  />

                  {curves.length > 1 && (
                    <button
                      type="button"
                      aria-label="Remove curve"
                      onClick={() => setCurves((prev) => prev.filter((c) => c.id !== spec.id))}
                      className="text-[var(--ink-muted)] hover:text-[var(--crimson)] p-1 cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>

                {(mode === 'parametric' || mode === 'polar') &&
                  paramResult?.x_latex &&
                  paramResult?.y_latex && (
                    <div className="text-xs text-[var(--ink-muted)] px-1 py-1 overflow-x-auto overflow-y-hidden">
                      <MathTex
                        tex={`(${paramResult.x_latex},\\; ${paramResult.y_latex})`}
                      />
                    </div>
                  )}

                {(mode === 'cartesian' || mode === 'inequality') && result.latex && (
                  <div className="text-xs text-[var(--ink-muted)] px-1 py-1 overflow-x-auto overflow-y-hidden">
                    <MathTex
                      tex={
                        mode === 'inequality' && ineqOp
                          ? `y ${ineqOp === '<=' ? '\\le' : ineqOp === '>=' ? '\\ge' : ineqOp} ${result.latex}`
                          : `y = ${result.latex}`
                      }
                    />
                  </div>
                )}

                {!result.ok && (
                  <p className="text-[11px] font-mono-code text-[var(--crimson)]">
                    {result.error}
                  </p>
                )}

                {result.ok && (
                  <div className="flex flex-wrap gap-1.5 text-[10px] font-mono-code text-[var(--ink-muted)]">
                    {(result.roots?.length ?? 0) > 0 && (
                      <span className="rounded bg-[var(--surface-muted)] px-1.5 py-0.5">
                        {result.roots!.length} root{result.roots!.length > 1 ? 's' : ''}
                      </span>
                    )}
                    {(result.extrema?.length ?? 0) > 0 && (
                      <span className="rounded bg-[var(--surface-muted)] px-1.5 py-0.5">
                        {result.extrema!.length} extremum
                      </span>
                    )}
                    {(result.poles?.length ?? 0) > 0 && (
                      <span className="rounded bg-[var(--surface-muted)] px-1.5 py-0.5 text-[var(--amber)]">
                        {result.poles!.length} pole
                      </span>
                    )}
                    {(result.holes?.length ?? 0) > 0 && (
                      <span className="rounded bg-[var(--surface-muted)] px-1.5 py-0.5 text-[var(--cobalt)]">
                        {result.holes!.length} hole
                      </span>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* Parametric / Polar t Range */}
          {sampled.some((s) => s.mode === 'parametric' || s.mode === 'polar') && (
            <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface-muted)]/60 p-3 space-y-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Parameter Range (t / θ)
              </h3>
              <div className="grid grid-cols-2 gap-2 text-xs font-mono-code">
                <label className="space-y-1">
                  <span className="text-[var(--ink-muted)]">t min</span>
                  <input
                    type="number"
                    step="0.1"
                    value={tRange.min}
                    onChange={(e) =>
                      setTRange((r) => ({ ...r, min: Number(e.target.value) || 0 }))
                    }
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[var(--ink-muted)]">t max</span>
                  <input
                    type="number"
                    step="0.1"
                    value={tRange.max}
                    onChange={(e) =>
                      setTRange((r) => ({ ...r, max: Number(e.target.value) || 6.2832 }))
                    }
                    className="w-full rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
                  />
                </label>
              </div>
            </div>
          )}

          {/* Dynamic Parameter Sliders */}
          {detectedParams.length > 0 && (
            <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface-muted)]/60 p-3 space-y-2.5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Parameters
              </h3>
              {detectedParams.map((name) => {
                const st = params[name] ?? {
                  value: 1,
                  min: -5,
                  max: 5,
                  step: 0.05,
                  playing: false,
                  dir: 1 as const,
                };
                return (
                  <div
                    key={name}
                    className="rounded-md border border-[var(--border-hair)] bg-[var(--surface)] p-2.5 space-y-1.5"
                  >
                    <div className="flex items-center justify-between text-xs font-mono-code">
                      <span className="font-semibold text-[var(--ink)]">
                        {name} = {st.value.toFixed(2)}
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          setParams((prev) => ({
                            ...prev,
                            [name]: { ...(prev[name] ?? st), playing: !st.playing },
                          }))
                        }
                        className="inline-flex items-center gap-1 rounded border border-[var(--border-hair)] px-2 py-0.5 text-[11px] hover:border-[var(--cobalt)] cursor-pointer"
                      >
                        {st.playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                        {st.playing ? 'Pause' : 'Play'}
                      </button>
                    </div>
                    <input
                      type="range"
                      aria-label={`Parameter ${name}`}
                      min={st.min}
                      max={st.max}
                      step={st.step}
                      value={st.value}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setParams((prev) => ({
                          ...prev,
                          [name]: { ...(prev[name] ?? st), value: val },
                        }));
                      }}
                      className="w-full accent-[var(--cobalt)] cursor-pointer"
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Right: Interactive Canvas */}
        <div className="lg:col-span-8 flex flex-col rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hair)] bg-[var(--surface-muted)]/60 px-3 py-2">
            <div className="flex items-center gap-2 text-xs font-mono-code text-[var(--ink-muted)]">
              <span>
                x ∈ [{view.xMin.toFixed(2)}, {view.xMax.toFixed(2)}]
              </span>
              <span>·</span>
              <span>
                y ∈ [{view.yMin.toFixed(2)}, {view.yMax.toFixed(2)}]
              </span>
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                title="Zoom in"
                onClick={() => zoomBy(0.75)}
                className="rounded border border-[var(--border-hair)] bg-[var(--surface)] p-1.5 text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
              >
                <ZoomIn className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                title="Zoom out"
                onClick={() => zoomBy(1.33)}
                className="rounded border border-[var(--border-hair)] bg-[var(--surface)] p-1.5 text-[var(--ink)] hover:border-[var(--cobalt)] cursor-pointer"
              >
                <ZoomOut className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                title="Reset view"
                onClick={() => setView(DEFAULT_VIEW)}
                className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-xs font-mono-code text-[var(--ink)] hover:border-[var(--cobalt)] inline-flex items-center gap-1 cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" /> Reset
              </button>
              <button
                type="button"
                title="Export PNG"
                onClick={exportPng}
                className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-1 text-xs font-mono-code text-[var(--ink)] hover:border-[var(--cobalt)] inline-flex items-center gap-1 cursor-pointer"
              >
                <Download className="w-3 h-3" /> PNG
              </button>
            </div>
          </div>

          <div ref={containerRef} className="relative h-[420px] sm:h-[480px] w-full select-none">
            <canvas
              ref={canvasRef}
              onPointerDown={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                dragRef.current = {
                  x: e.clientX - rect.left,
                  y: e.clientY - rect.top,
                  startView: view,
                };
                e.currentTarget.setPointerCapture(e.pointerId);
              }}
              onPointerMove={handlePointerMove}
              onPointerUp={() => {
                dragRef.current = null;
              }}
              onPointerLeave={() => {
                dragRef.current = null;
                setHoverInfo(null);
              }}
              onWheel={(e) => {
                e.preventDefault();
                const rect = e.currentTarget.getBoundingClientRect();
                const ax =
                  view.xMin + ((e.clientX - rect.left) / rect.width) * (view.xMax - view.xMin);
                const ay =
                  view.yMax - ((e.clientY - rect.top) / rect.height) * (view.yMax - view.yMin);
                zoomBy(e.deltaY > 0 ? 1.12 : 0.89, ax, ay);
              }}
              className="block w-full h-full cursor-crosshair touch-none"
            />
          </div>

          <div className="border-t border-[var(--border-hair)] bg-[var(--surface-muted)]/40 px-3 py-1.5 text-[11px] text-[var(--ink-muted)] flex flex-wrap gap-4">
            <span>Drag to pan · Wheel to zoom</span>
            <span>● Roots · ◆ Extrema · ○ Holes · ┆ Poles</span>
          </div>
        </div>
      </div>
    </div>
  );
};
