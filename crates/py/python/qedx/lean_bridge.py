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
    r"\b(?:sorry|admit|axiom|unsafe|native_decide|partial|implemented_by)\b"
)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/-.*?-/", flags=re.DOTALL)


@dataclass
class LeanVerifyReport:
    verified: bool
    reward: float
    backend: str
    error_kind: str | None = None
    message: str = ""


def _strip_comments(src: str) -> str:
    no_block = _BLOCK_COMMENT_RE.sub(" ", src)
    return _LINE_COMMENT_RE.sub(" ", no_block)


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

        code_only = _strip_comments(proof_source)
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

        # Enforce verbatim theorem header before ':=' (prevents statement weakening/tampering)
        header_region = _norm_ws(code_only.split(":=", 1)[0])
        if clean_header not in header_region:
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
