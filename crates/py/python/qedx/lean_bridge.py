"""Pluggable anti-hack Lean 4 RLVR proof verifier bridge for qedx."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

FORBIDDEN_LEAN_TOKENS_RE = re.compile(
    r"(?:\b(?:sorry|admit|axiom|constant|opaque|unsafe|extern|native_decide|"
    r"partial|implemented_by|arbitrary|set_option|macro|macro_rules|elab|syntax)\b"
    r"|#(?:eval|check|print)\b"
    r"|\b(?:exact|apply|rw|simp)\?)"
)
_DECL_KEYWORD_RE = re.compile(r"\b(?:theorem|lemma)\b")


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
    ) -> None:
        self.lean_bin = lean_bin or os.environ.get("QEDX_LEAN_BIN") or shutil.which("lean")
        self.timeout_seconds = float(timeout_seconds)
        self.runner = runner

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

        if self.runner is not None:
            ok, msg = self.runner(proof_source)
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
            path.write_text(proof_source, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [self.lean_bin, str(path)],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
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
