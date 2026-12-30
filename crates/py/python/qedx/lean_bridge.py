"""Pluggable anti-hack Lean 4 RLVR proof verifier bridge for qedx."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

FORBIDDEN_LEAN_TOKENS_RE = re.compile(
    r"(?:\b(?:sorry|admit|axiom|constant|opaque|unsafe|extern|native_decide|"
    r"partial|implemented_by|arbitrary|set_option|macro|macro_rules|elab|syntax|"
    r"attribute|run_cmd|initialize)\b"
    r"|\blocal\s+instance\b"
    r"|#(?:eval|check|print)\b"
    r"|\b(?:exact|apply|rw|simp)\?)"
)
_DECL_KEYWORD_RE = re.compile(r"\b(?:theorem|lemma)\b")
_IMPORT_LINE_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.]+)", re.MULTILINE)


@dataclass
class LeanVerifyReport:
    verified: bool
    reward: float
    backend: str
    error_kind: str | None = None
    message: str = ""


def _strip_comments_and_strings(src: str) -> str:
    """Strip nested `/- ... -/` block comments, `--` line comments, and quoted strings."""
    out: list[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_line = False
    in_str = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_line:
            if ch == "\n":
                in_line = False
                out.append("\n")
            i += 1
        elif block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                if block_depth == 0:
                    out.append(" ")
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                i += 1
        elif in_str:
            if ch == "\\" and nxt:
                i += 2
            elif ch == '"':
                in_str = False
                out.append(" ")
                i += 1
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        else:
            if ch == "/" and nxt == "-":
                block_depth = 1
                i += 2
            elif ch == "-" and nxt == "-":
                in_line = True
                i += 2
            elif ch == '"':
                in_str = True
                out.append(" ")
                i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _norm_ws(s: str) -> str:
    return " ".join(s.split())


class LeanVerifier:
    """Anti-hack Lean 4 proof checker supporting real `lean` subprocess or injectable runner.

    Never emits a fake positive when the Lean compiler is unavailable.
    """

    def __init__(
        self,
        lean_bin: str | None = None,
        timeout_seconds: float = 15.0,
        runner: Callable[[str], tuple[bool, str]] | None = None,
        max_memory_mb: int = 1024,
        max_heartbeats: int = 200_000,
        allowed_imports: tuple[str, ...] = (),
        project_dir: str | Path | None = None,
    ) -> None:
        elan_lean = Path.home() / ".elan" / "bin" / "lean"
        discovered = (
            lean_bin
            or os.environ.get("QEDX_LEAN_BIN")
            or shutil.which("lean")
            or (str(elan_lean) if elan_lean.is_file() else None)
        )
        self.lean_bin = discovered
        self.timeout_seconds = float(timeout_seconds)
        self.runner = runner
        self.max_memory_mb = int(max_memory_mb)
        self.max_heartbeats = int(max_heartbeats)
        self.allowed_imports = tuple(allowed_imports)
        self.project_dir = Path(project_dir) if project_dir is not None else None

    def wrap_source(self, proof_source: str) -> str:
        """Prepend verifier-owned heartbeat cap (user proofs cannot set_option)."""
        return f"set_option maxHeartbeats {self.max_heartbeats}\n{proof_source}"

    def _make_preexec_fn(self) -> Callable[[], None] | None:
        if os.name != "posix":
            return None
        try:
            import resource
        except ImportError:
            return None
        cpu_limit = max(1, int(self.timeout_seconds) + 1)
        mem_bytes = max(64, self.max_memory_mb) * 1024 * 1024

        def _limit() -> None:
            for kind, val in (
                (resource.RLIMIT_CPU, cpu_limit),
                (resource.RLIMIT_DATA, mem_bytes),
            ):
                try:
                    resource.setrlimit(kind, (val, val))
                except (ValueError, OSError):
                    pass
            if sys.platform.startswith("linux"):
                try:
                    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
                except (ValueError, OSError):
                    pass

        return _limit

    def verify(self, theorem_header: str, proof_source: str) -> LeanVerifyReport:
        clean_header = _norm_ws(theorem_header)
        if not clean_header:
            return LeanVerifyReport(
                verified=False,
                reward=0.0,
                backend="antihack",
                error_kind="EmptyHeader",
                message="theorem_header must be non-empty",
            )

        code_only = _strip_comments_and_strings(proof_source)
        bad = FORBIDDEN_LEAN_TOKENS_RE.search(code_only)
        if bad is not None:
            return LeanVerifyReport(
                verified=False,
                reward=0.0,
                backend="antihack",
                error_kind="ProofHackAttempt",
                message=f"forbidden Lean token detected: {bad.group(0)}",
            )

        for imp_m in _IMPORT_LINE_RE.finditer(code_only):
            mod = imp_m.group(1)
            if mod not in self.allowed_imports:
                return LeanVerifyReport(
                    verified=False,
                    reward=0.0,
                    backend="antihack",
                    error_kind="ProofHackAttempt",
                    message=f"disallowed Lean import: {mod}",
                )

        if ":=" not in code_only:
            return LeanVerifyReport(
                verified=False,
                reward=0.0,
                backend="antihack",
                error_kind="MalformedProof",
                message="proof source missing ':=' definition/proof body",
            )

        # Reject extra theorem/lemma declarations (prevents decoy theorems or smuggling)
        decl_count = len(_DECL_KEYWORD_RE.findall(code_only))
        if decl_count != 1:
            return LeanVerifyReport(
                verified=False,
                reward=0.0,
                backend="antihack",
                error_kind="ProofHackAttempt",
                message=f"expected exactly 1 theorem/lemma declaration, found {decl_count}",
            )

        # Enforce verbatim theorem header before ':=' (prevents statement weakening/tampering)
        header_region = _norm_ws(code_only.split(":=", 1)[0])
        if not header_region.startswith(clean_header) and f" {clean_header}" not in header_region:
            return LeanVerifyReport(
                verified=False,
                reward=0.0,
                backend="antihack",
                error_kind="ProofHackAttempt",
                message="theorem statement header was altered or missing before ':='",
            )

        wrapped_source = self.wrap_source(proof_source)
        if self.runner is not None:
            ok, msg = self.runner(wrapped_source)
            return LeanVerifyReport(
                verified=bool(ok),
                reward=1.0 if ok else 0.0,
                backend="custom_runner",
                error_kind=None if ok else "LeanCompileError",
                message=str(msg),
            )

        if not self.lean_bin:
            return LeanVerifyReport(
                verified=False,
                reward=0.0,
                backend="unavailable",
                error_kind="LeanNotInstalled",
                message="Lean 4 binary not found (set QEDX_LEAN_BIN or install elan/lean)",
            )

        with tempfile.TemporaryDirectory(prefix="qedx_lean_") as tmp:
            path = Path(tmp) / "Check.lean"
            path.write_text(wrapped_source, encoding="utf-8")
            if self.project_dir is not None:
                elan_lake = Path.home() / ".elan" / "bin" / "lake"
                lake_bin = shutil.which("lake") or (str(elan_lake) if elan_lake.is_file() else "lake")
                cmd = [lake_bin, "env", "lean", str(path)]
                cwd: str | None = str(self.project_dir)
            else:
                cmd = [self.lean_bin, str(path)]
                cwd = None
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=cwd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    preexec_fn=self._make_preexec_fn(),
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return LeanVerifyReport(
                    verified=False,
                    reward=0.0,
                    backend="lean_cli",
                    error_kind="LeanTimeout",
                    message=f"Lean verification timed out after {self.timeout_seconds:.1f}s",
                )
            ok = proc.returncode == 0
            msg = (proc.stderr or proc.stdout or "").strip()
            return LeanVerifyReport(
                verified=ok,
                reward=1.0 if ok else 0.0,
                backend="lean_cli",
                error_kind=None if ok else "LeanCompileError",
                message=msg,
            )
