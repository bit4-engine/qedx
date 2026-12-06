import React from 'react';
import { Activity, ArrowLeft, BookOpen, Box, Grid3X3, LineChart } from 'lucide-react';
import { type QedxRuntime, loadQedxWasm } from '../lib/qedxWasm';
import { Grapher2D } from './Grapher2D';
import { MatrixNumericLab } from './MatrixNumericLab';
import { NotebookLab } from './NotebookLab';
import { Plot3DImplicitLab } from './Plot3DImplicitLab';
import { QedxLogo } from './QedxLogo';
import { ThemeToggle } from './ThemeToggle';

type StudioTab = 'grapher' | 'plot3d' | 'notebook' | 'matrix';

export const StudioApp: React.FC = () => {
  const [rt, setRt] = React.useState<QedxRuntime | null>(null);
  const [err, setErr] = React.useState<string | null>(null);
  const [tab, setTab] = React.useState<StudioTab>('grapher');

  React.useEffect(() => {
    let active = true;
    loadQedxWasm()
      .then((runtime) => {
        if (active) setRt(runtime);
      })
      .catch((e) => {
        if (active) setErr(e instanceof Error ? e.message : String(e));
      });
    return () => {
      active = false;
    };
  }, []);

  React.useEffect(() => {
    window.dispatchEvent(new Event('resize'));
  }, [tab]);

  return (
    <div className="min-h-screen flex flex-col bg-[var(--paper)] text-[var(--ink)]">
      {/* Studio Header */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-hair)] bg-[var(--paper)]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 sm:px-6 py-3">
          <div className="flex items-center gap-3">
            <a
              href={import.meta.env.BASE_URL}
              className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--ink-muted)] hover:text-[var(--ink)] hover:border-[var(--ink)] transition-colors"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Technical Report
            </a>
            <div className="flex items-center gap-2">
              <QedxLogo className="w-6 h-6 text-[var(--ink)] shrink-0" />
              <span className="font-serif-display text-xl font-semibold tracking-tight text-[var(--ink)]">
                qedx Studio
              </span>
              <span className="rounded border border-[var(--border-hair)] bg-[var(--surface)] px-2 py-0.5 font-mono-code text-[11px] text-[var(--ink-muted)]">
                v0.7.0
              </span>
            </div>
          </div>

          {/* Mode Tabs */}
          <nav className="flex flex-wrap items-center gap-1 rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-1">
            <button
              type="button"
              onClick={() => setTab('grapher')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                tab === 'grapher'
                  ? 'bg-[var(--cobalt)] text-white'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              <LineChart className="w-3.5 h-3.5" /> 2D Grapher
            </button>
            <button
              type="button"
              onClick={() => setTab('plot3d')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                tab === 'plot3d'
                  ? 'bg-[var(--cobalt)] text-white'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              <Box className="w-3.5 h-3.5" /> Implicit &amp; 3D
            </button>
            <button
              type="button"
              onClick={() => setTab('notebook')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                tab === 'notebook'
                  ? 'bg-[var(--cobalt)] text-white'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              <BookOpen className="w-3.5 h-3.5" /> Notebook
            </button>
            <button
              type="button"
              onClick={() => setTab('matrix')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                tab === 'matrix'
                  ? 'bg-[var(--cobalt)] text-white'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              <Grid3X3 className="w-3.5 h-3.5" /> Matrix &amp; Numeric Lab
            </button>
          </nav>

          {/* Telemetry & Theme */}
          <div className="flex items-center gap-2">
            {rt ? (
              <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--emerald)]/40 bg-[var(--emerald)]/10 px-2.5 py-1 font-mono-code text-[11px] text-[var(--emerald)]">
                <Activity className="w-3 h-3" /> WASM {rt.initMs.toFixed(1)} ms
              </span>
            ) : err ? (
              <span className="rounded-md border border-[var(--crimson)]/40 bg-[var(--crimson)]/10 px-2.5 py-1 font-mono-code text-[11px] text-[var(--crimson)]">
                WASM Error
              </span>
            ) : (
              <span className="rounded-md border border-[var(--border-hair)] bg-[var(--surface)] px-2.5 py-1 font-mono-code text-[11px] text-[var(--ink-muted)]">
                Loading WASM...
              </span>
            )}
            <ThemeToggle />
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 sm:px-6 py-6">
        {err && (
          <div className="rounded-lg border border-[var(--crimson)]/40 bg-[var(--crimson)]/10 p-4 font-mono-code text-sm text-[var(--crimson)]">
            Failed to initialize qedx WASM engine: {err}
          </div>
        )}

        {!rt && !err && (
          <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] p-8 text-center font-mono-code text-sm text-[var(--ink-muted)]">
            Initializing deterministic WASM kernel (exact CAS, plotter, RREF, RK4)...
          </div>
        )}

        {rt && (
          <div className="rounded-xl border border-[var(--border-hair)] bg-[var(--surface)] p-4 sm:p-6 shadow-sm">
            <div className={tab === 'grapher' ? 'block' : 'hidden'}>
              <Grapher2D rt={rt} />
            </div>
            <div className={tab === 'plot3d' ? 'block' : 'hidden'}>
              <Plot3DImplicitLab rt={rt} />
            </div>
            <div className={tab === 'notebook' ? 'block' : 'hidden'}>
              <NotebookLab rt={rt} />
            </div>
            <div className={tab === 'matrix' ? 'block' : 'hidden'}>
              <MatrixNumericLab rt={rt} />
            </div>
          </div>
        )}
      </main>
    </div>
  );
};
