import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';

type TabKey = 'wasm' | 'rust' | 'python' | 'cli';

const SNIPPETS: Record<TabKey, { label: string; lang: string; code: string }> = {
  wasm: {
    label: 'Browser WASM (TS)',
    lang: 'typescript',
    code: `import init, { WasmTirSession, wasm_equiv_detailed } from './wasm/qedx_wasm.js';

await init();
const session = new WasmTirSession();

// Interactive stateful session (0-KV Bit4 uses 1-shot <c>...</c><r>...</r> calls)
session.exec('e1 = 3*x^2 - 7*x + 2');
console.log(session.exec('<c>solve(e1 = 0, x)</c>'));
// => "<r>x in {1/3, 2}</r>"

console.log(session.exec('<c>balance_chem(MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O)</c>'));
// => "<r>MnO4^- + 5 Fe^2+ + 8 H^+ -> Mn^2+ + 5 Fe^3+ + 4 H2O</r>"

// Graduate / PhD tensor curvature & exact cancellation
console.log(session.exec('<c>ricci_2d(4, 4*sin(theta)^2, theta, phi)</c>'));
// => "<r>1/2</r>"

// Sign-aware RLVR verifier checks sqrt(x^2) != x
const check = JSON.parse(wasm_equiv_detailed('sqrt(x^2)', 'x'));
console.log(check.equivalent); // false`,
  },
  rust: {
    label: 'Rust (no_std Core)',
    lang: 'rust',
    code: `use qedx_core::{Budget, ExprArena, Verbosity, simplify, verify_graph};
use qedx_parse::{FormatKind, ParseMode, format_step_graph, parse_expr};

let mut arena = ExprArena::new();
let mut budget = Budget::default_native();

let root = parse_expr("1/10 + 2/10 + sin(pi/6)^2", ParseMode::Lenient, &mut arena, &mut budget)?;
let graph = simplify(&mut arena, root, &mut budget)?;

// ProofKernel rewrite auditor validates every StepGraph rule and side-condition
verify_graph(&arena, &graph, &mut budget)?;

println!("{}", format_step_graph(&arena, &graph, Verbosity::Standard, FormatKind::LaTeX));`,
  },
  python: {
    label: 'Python RLVR / PRM',
    lang: 'python',
    code: `import qedx
from qedx.rlvr import RLVRCurriculumLoop

# 1. Sub-millisecond RLVR verification (with pole guard + seeded probing)
assert qedx.is_equiv(r"\\frac{x^2 - 1}{x - 1}", "x + 1") is False  # domain pole at x = 1
assert qedx.is_equiv(r"\\sqrt{x^2}", "x") is False
assert qedx.is_equiv("|x - 1000|", "1000 - x", seed=42) is False

# 2. Problem- & reference-grounded PRM pinpoints first error line
report = qedx.score_prm(
    ["(x + 1)^2", "x^2 + 2*x + 1", "x^2 + 2*x + 2"],
    problem="Expand (x + 1)^2",
    reference="x^2 + 2*x + 1",
)
print(report["first_error_step"])  # -> 1 (AlgebraicMismatch)

# 3. Closed-loop curriculum & strict family targeting (76 active families, L0..L6)
loop = RLVRCurriculumLoop()
batch = loop.sample_hard_batch(
    count=64,
    seed=42,
    trace_mode="tir",
    families=["chem_balance_dense", "phys_modern_vec"],
)

# 4. Optional Lean 4 RLVR bridge (fails closed with reward=0.0 if lean is absent)
from qedx.lean_bridge import LeanVerifier
lean = LeanVerifier()
res = lean.verify("theorem t : 1 + 1 = 2", "theorem t : 1 + 1 = 2 := by rfl")`,
  },
  cli: {
    label: 'CLI (qedx-cli)',
    lang: 'bash',
    code: `# Exact symbolic evaluation with ProofKernel-verified StepGraph
cargo run -p qedx-cli -- eval "(2*x + 3*x) + 1/10 + 2/10" --verbosity pedagogic --format latex

# Calculus, differential equations, and formal proofs
cargo run -p qedx-cli -- integrate "2*x*exp(x^2)" x
cargo run -p qedx-cli -- prove sos "x^4 - 2*x^2 + 2"
cargo run -p qedx-cli -- balance "Cr2O7^2- + H^+ + Fe^2+ -> Cr^3+ + Fe^3+ + H2O"

# Generate 10,000 deterministic, cross-checked ChatML synthetic samples
cargo run -p qedx-cli -- gen --count 10000 --seed 2026 --domain mixed --format jsonl

# Run 5-oracle adversarial audit (134/134 TIR) & frozen discovery benchmark
PYTHONPATH=crates/py/python python3 scripts/adversarial_oracle_suite.py --seed 2026 --scale large --strict
PYTHONPATH=crates/py/python python3 scripts/discovery_benchmark.py --seed 2026 --strict`,
  },
};

export const QuickstartTabs: React.FC = () => {
  const [active, setActive] = useState<TabKey>('wasm');
  const [copied, setCopied] = useState(false);
  const current = SNIPPETS[active];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(current.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard API may be unavailable in restricted contexts.
    }
  };

  return (
    <div className="rounded-lg border border-[var(--border-hair)] bg-[var(--surface)] overflow-hidden shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hair)] bg-[var(--surface-muted)] px-3 py-2">
        <div className="flex flex-wrap gap-1">
          {(Object.keys(SNIPPETS) as TabKey[]).map((key) => (
            <button
              key={key}
              type="button"
              onClick={() => setActive(key)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                active === key
                  ? 'bg-[var(--surface)] text-[var(--ink)] border border-[var(--border-hair)] shadow-2xs'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              {SNIPPETS[key].label}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-[var(--ink-muted)] hover:text-[var(--ink)] border border-[var(--border-hair)] bg-[var(--surface)] rounded-md transition-colors cursor-pointer"
        >
          {copied ? <Check className="w-3.5 h-3.5 text-[var(--emerald)]" /> : <Copy className="w-3.5 h-3.5" />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="p-4 overflow-x-auto text-[13px] leading-relaxed font-mono-code text-[var(--ink)] bg-[var(--surface)]">
        <code>{current.code}</code>
      </pre>
    </div>
  );
};
