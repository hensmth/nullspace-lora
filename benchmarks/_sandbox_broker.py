#!/usr/bin/env python3
"""Pre-CUDA isolated sandbox broker for MBPP+100 execution & AST-whitelisted SymPy math grading.

100% self-contained pure stdlib (ZERO benchmarks.* or torch/HF/vLLM imports!).
Spawned BEFORE `import torch` via:
    [sys.executable, "-B", "-I", "-u", "/path/to/_sandbox_broker.py"]

Protocol:
- 4-byte big-endian unsigned length prefix + UTF-8 JSON payload on dedicated stdin/stdout binary pipes
  (fd 1 is redirected to fd 2 inside the broker so stray prints never corrupt RPC framing).
- Sets Linux `PR_SET_PDEATHSIG(SIGKILL)` so broker never survives parent exit.
- Profile 1 (`mbpp_batch`): `setuid(65534)` + `unshare --net --pid --fork --kill-child=SIGKILL`
  (with automatic AppArmor/non-root rlimit+socket-block fallback), `stdout=DEVNULL`, `stderr=DEVNULL`,
  pre-imported `numpy`, and a unique cryptographic nonce pipe defeating `os._exit(0)` / stdout OOM.
- Profile 2 (`sympy_batch`): persistent 1-worker child WITHOUT `setuid(65534)` (keeps `/root` 0700 venv
  importable), pre-imported `sympy`, post-warmup `RLIMIT_AS=1024 MiB / FSIZE=0 / NPROC=0`, strict AST
  whitelist BEFORE `parse_expr`, `0.5s` `select.select` timeout + `killpg` + automatic respawn.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import contextlib
import ctypes
import json
import math
import os
import secrets
import select
import signal
import stat
import string
import struct
import subprocess
import sys
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Any

# =============================================================================
# 1. Framed Binary JSON RPC (4-byte Big-Endian Length Prefix)
# =============================================================================

def _send_msg(stream: Any, obj: Any) -> None:
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    stream.write(struct.pack(">I", len(payload)))
    stream.write(payload)
    stream.flush()


def _recv_msg(stream: Any) -> Any | None:
    hdr = b""
    while len(hdr) < 4:
        chunk = stream.read(4 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (length,) = struct.unpack(">I", hdr)
    buf = bytearray()
    while len(buf) < length:
        chunk = stream.read(length - len(buf))
        if not chunk:
            raise EOFError("Truncated RPC message")
        buf.extend(chunk)
    return json.loads(buf.decode("utf-8"))


def _set_pdeathsig_sigkill() -> None:
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, int(signal.SIGKILL))
    except Exception:
        pass


# =============================================================================
# 2. Strict AST-Whitelisted SymPy Math Equivalence (Defeats SymPy 1.14 RCE/DoS)
# =============================================================================

_ALLOWED_MATH_FUNCS = frozenset({"sqrt", "abs", "sin", "cos", "tan", "log", "ln", "exp", "Rational"})
_ALLOWED_MATH_NAMES = frozenset({"pi", "E", "I", "i", *string.ascii_letters})


def ast_whitelist_check(expr_str: str, *, max_len: int = 220, max_nodes: int = 128, max_exp: int = 1000) -> bool:
    """Strictly validate expression AST BEFORE any SymPy parsing (0 Attribute, 0 Lambda, 0 Subscript, 0 nested Pow)."""
    if not expr_str or len(expr_str) > max_len:
        return False
    if "__" in expr_str:
        return False
    try:
        tree = ast.parse(expr_str, mode="eval")
    except Exception:
        return False
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        return False
    for node in nodes:
        if isinstance(node, (ast.Attribute, ast.Lambda, ast.Subscript, ast.Dict, ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp, ast.Await, ast.Yield, ast.Starred, ast.NamedExpr)):
            return False
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_MATH_FUNCS or node.keywords:
                return False
        elif isinstance(node, ast.Name):
            if node.id not in _ALLOWED_MATH_NAMES and node.id not in _ALLOWED_MATH_FUNCS:
                return False
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                return False
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return False
            if isinstance(node.op, ast.Pow):
                # Ban nested Pow inside Pow.right (defeats 2**(2**50) tower DoS!)
                if any(isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow) for sub in ast.walk(node.right)):
                    return False
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and abs(float(node.right.value)) >= max_exp:
                    return False
                if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.operand, ast.Constant) and abs(float(node.right.operand.value)) >= max_exp:
                    return False
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False
        elif isinstance(node, (ast.Expression, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub, ast.Tuple, ast.List)):
            continue
        else:
            return False
    return True


def _run_sympy_worker_loop() -> None:
    """Persistent SymPy child loop (NO setuid(65534); sets RLIMIT_AS/FSIZE/NPROC post-warmup)."""
    _set_pdeathsig_sigkill()
    orig_in = os.fdopen(os.dup(0), "rb", buffering=0)
    orig_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)

    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr

    # Post-warmup resource caps (after sympy is already imported!)
    if sys.platform == "linux":
        import resource

        def _cap(res_id: int, val: int) -> None:
            with contextlib.suppress(Exception):
                _, hard = resource.getrlimit(res_id)
                v = val if hard == resource.RLIM_INFINITY else min(val, hard)
                resource.setrlimit(res_id, (v, v))

        _cap(resource.RLIMIT_AS, 1024 * 1024 * 1024)
        _cap(resource.RLIMIT_FSIZE, 0)
        _cap(resource.RLIMIT_NPROC, 0)

    sym_locals: dict[str, Any] = {
        **{nm: sp.Symbol(nm) for nm in string.ascii_letters},
        "sqrt": sp.sqrt,
        "abs": sp.Abs,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "log": sp.log,
        "ln": sp.log,
        "exp": sp.exp,
        "Rational": sp.Rational,
        "pi": sp.pi,
        "E": sp.E,
        "I": sp.I,
        "i": sp.I,
    }
    safe_globals = {"__builtins__": {}, "Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational, "Symbol": sp.Symbol}
    _send_msg(orig_out, {"ready": True})

    def _elem_eq(a: Any, b: Any) -> bool:
        try:
            if bool(sp.simplify(a - b) == 0):
                return True
        except Exception:
            pass
        try:
            va, vb = complex(a.evalf()), complex(b.evalf())
            return abs(va - vb) <= 1e-6 * max(1.0, abs(vb))
        except Exception:
            return False

    call_count = 0
    while True:
        req = _recv_msg(orig_in)
        if req is None:
            break
        p_expr = str(req.get("pred") or "")
        g_expr = str(req.get("gold") or "")
        unordered = bool(req.get("unordered", False))
        ok = False
        if ast_whitelist_check(p_expr) and ast_whitelist_check(g_expr):
            try:
                ep = parse_expr(p_expr, local_dict=sym_locals, global_dict=safe_globals, evaluate=True)
                eg = parse_expr(g_expr, local_dict=sym_locals, global_dict=safe_globals, evaluate=True)
                if isinstance(ep, (tuple, list)) and isinstance(eg, (tuple, list)):
                    if type(ep) is type(eg) and len(ep) == len(eg):
                        if unordered and isinstance(ep, tuple):
                            used = [False] * len(eg)
                            all_m = True
                            for x in ep:
                                hit = False
                                for j, y in enumerate(eg):
                                    if not used[j] and _elem_eq(x, y):
                                        used[j] = True
                                        hit = True
                                        break
                                if not hit:
                                    all_m = False
                                    break
                            ok = all_m
                        else:
                            ok = all(_elem_eq(a, b) for a, b in zip(ep, eg, strict=True))
                elif not isinstance(ep, (tuple, list)) and not isinstance(eg, (tuple, list)):
                    ok = _elem_eq(ep, eg)
            except MemoryError:
                os._exit(1)
            except Exception:
                ok = False
        call_count += 1
        if call_count % 256 == 0:
            with contextlib.suppress(Exception):
                sp.core.cache.clear_cache()
        _send_msg(orig_out, {"ok": bool(ok)})


class _PersistentSympyWorker:
    """Manages persistent SymPy child with ready handshake, strict 0.5s select timeout, killpg reap, and auto-respawn."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def _ensure_started(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        self.close()
        self.proc = subprocess.Popen(
            [sys.executable, "-B", "-I", "-u", str(Path(__file__).resolve()), "--sympy-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=(sys.platform != "win32"),
            close_fds=True,
        )
        assert self.proc.stdout is not None
        if sys.platform != "win32":
            rlist, _, _ = select.select([self.proc.stdout], [], [], 5.0)
            if not rlist:
                self.close()
                raise RuntimeError("SymPy worker ready handshake timed out (>5s)")
        ready = _recv_msg(self.proc.stdout)
        if not (ready and ready.get("ready") is True):
            self.close()
            raise RuntimeError(f"SymPy worker failed ready handshake: {ready!r}")

    def check_one(self, pred_expr: str, gold_expr: str, *, timeout: float = 0.5, unordered: bool = False) -> bool:
        if not ast_whitelist_check(pred_expr) or not ast_whitelist_check(gold_expr):
            return False
        with self._lock:
            try:
                self._ensure_started()
                assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
                _send_msg(self.proc.stdin, {"pred": pred_expr, "gold": gold_expr, "unordered": bool(unordered)})
                if sys.platform != "win32":
                    rlist, _, _ = select.select([self.proc.stdout], [], [], float(timeout))
                    if not rlist:
                        self.close()
                        return False
                resp = _recv_msg(self.proc.stdout)
                return bool(resp and resp.get("ok"))
            except Exception:
                self.close()
                return False

    def close(self) -> None:
        if self.proc is not None:
            with contextlib.suppress(Exception):
                if sys.platform != "win32":
                    os.killpg(self.proc.pid, signal.SIGKILL)
                else:
                    self.proc.kill()
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=2.0)
            with contextlib.suppress(Exception):
                if self.proc.stdin:
                    self.proc.stdin.close()
            with contextlib.suppress(Exception):
                if self.proc.stdout:
                    self.proc.stdout.close()
            self.proc = None


# =============================================================================
# 3. Profile 1 (`mbpp_batch`) — Nonce-FD Hardened Sandbox (Defeats os._exit(0))
# =============================================================================

def _is_valid_py_syntax(code: str) -> bool:
    if not code or not code.strip():
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False


def _probe_mbpp_tier(ro_dir: str) -> tuple[str, list[str]]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    probe = "assert 1 + 1 == 2\n"
    tiers: list[tuple[str, list[str]]] = []
    if sys.platform == "linux":
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            tiers.append(("unshare_root_net_pid", ["unshare", "--net", "--pid", "--fork", "--kill-child=SIGKILL", "--", sys.executable, "-B", "-I", "-"]))
            tiers.append(("unshare_root_net", ["unshare", "--net", "--", sys.executable, "-B", "-I", "-"]))
        tiers.append(("unshare_userns", ["unshare", "--user", "--net", "--", sys.executable, "-B", "-I", "-"]))
    tiers.append(("rlimit_socket_fallback", [sys.executable, "-B", "-I", "-"]))
    for name, cmd in tiers:
        try:
            cp = subprocess.run(cmd, input=probe, text=True, capture_output=True, cwd=ro_dir, env=env, timeout=5.0)
            if cp.returncode == 0:
                return name, cmd
        except Exception:
            continue
    return "rlimit_socket_fallback", [sys.executable, "-B", "-I", "-"]


def _build_mbpp_script(code: str, test_imports: list[str], test_code: str, *, nonce: str, nonce_fd: int, block_sockets: bool, cpu_limit: int) -> str:
    sock_block = (
        "import socket as _s\n"
        "def _no_net(*a, **kw):\n"
        "    raise PermissionError('network disabled')\n"
        "_s.socket = _no_net\n"
        "_s.create_connection = _no_net\n"
        if block_sockets
        else ""
    )
    preamble = (
        "import os, sys, warnings\n"
        "warnings.filterwarnings('ignore', category=SyntaxWarning)\n"
        "try:\n"
        "    import numpy as _np_pre\n"
        "except ImportError:\n"
        "    _np_pre = None\n"
        f"{sock_block}"
        "if sys.platform == 'linux':\n"
        "    import resource\n"
        "    if hasattr(os, 'geteuid') and os.geteuid() == 0:\n"
        "        try:\n"
        "            os.setgid(65534)\n"
        "            os.setuid(65534)\n"
        "        except Exception:\n"
        "            pass\n"
        "    def _lim(r, v):\n"
        "        try:\n"
        "            _, hard = resource.getrlimit(r)\n"
        "            v2 = v if hard == resource.RLIM_INFINITY else min(v, hard)\n"
        "            resource.setrlimit(r, (v2, v2))\n"
        "        except Exception:\n"
        "            pass\n"
        "    _lim(resource.RLIMIT_AS, 2048 * 1024 * 1024)\n"
        f"    _lim(resource.RLIMIT_CPU, {int(cpu_limit)})\n"
        "    _lim(resource.RLIMIT_FSIZE, 0)\n"
        "    _lim(resource.RLIMIT_NOFILE, 64)\n"
        "    _lim(resource.RLIMIT_NPROC, 0)\n"
    )
    imp_str = "\n".join(str(x).strip() for x in (test_imports or []) if str(x).strip())
    footer = f"\nos.write({int(nonce_fd)}, {nonce.encode('ascii')!r})\n"
    return f"{preamble}\n{imp_str}\n\n{code}\n\n{test_code}\n{footer}"


def _run_mbpp_batch(items: list[dict[str, Any]], codes: list[str], *, max_workers: int = 4, wall_timeout: float = 6.0) -> dict[str, Any]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    ro_dir = tempfile.mkdtemp(prefix="mbpp_ro_")
    if sys.platform != "win32":
        os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    cpu_lim = max(2, int(math.ceil(float(wall_timeout))) + 1)
    try:
        tier_name, base_cmd = _probe_mbpp_tier(ro_dir)
        block_sock = tier_name == "rlimit_socket_fallback"

        def _exec_one(idx: int) -> tuple[int, int, int, int, int]:
            code = str(codes[idx] or "")
            if not _is_valid_py_syntax(code):
                return idx, 0, 0, 0, 0
            it = items[idx]
            nonce = secrets.token_hex(16)
            r_fd, w_fd = os.pipe()
            proc: subprocess.Popen[bytes] | None = None
            try:
                if sys.platform != "win32":
                    os.set_inheritable(w_fd, True)
                    script = _build_mbpp_script(code, it.get("test_imports") or [], str(it["test"]), nonce=nonce, nonce_fd=w_fd, block_sockets=block_sock, cpu_limit=cpu_lim)
                    proc = subprocess.Popen(
                        base_cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        cwd=ro_dir,
                        env=env,
                        start_new_session=True,
                        pass_fds=(w_fd,),
                        close_fds=True,
                    )
                    os.close(w_fd)
                    w_fd = -1
                else:
                    # Windows fallback (unit tests on host): check nonce on stdout cleanly
                    os.close(w_fd)
                    os.close(r_fd)
                    r_fd = w_fd = -1
                    script = "\n".join(str(x) for x in (it.get("test_imports") or [])) + f"\n{code}\n{it['test']}\nprint({nonce!r})\n"
                    proc = subprocess.Popen(
                        [sys.executable, "-B", "-I", "-"],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        cwd=ro_dir,
                        env=env,
                    )
                try:
                    out_b, _ = proc.communicate(input=script.encode("utf-8"), timeout=float(wall_timeout))
                    rc = int(proc.returncode)
                    if r_fd >= 0:
                        got = b""
                        while True:
                            ch = os.read(r_fd, 128)
                            if not ch:
                                break
                            got += ch
                            if len(got) > 128:
                                break
                        nonce_ok = (got == nonce.encode("ascii"))
                    else:
                        nonce_ok = bool(out_b and out_b.strip().endswith(nonce.encode("ascii")))
                    if rc == 0 and nonce_ok:
                        return idx, 1, 0, 0, 1
                    return idx, 1, 0, 1, 0
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(Exception):
                        if sys.platform != "win32":
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    with contextlib.suppress(Exception):
                        proc.communicate(timeout=2.0)
                    return idx, 1, 1, 0, 0
                except Exception:
                    with contextlib.suppress(Exception):
                        if sys.platform != "win32":
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=2.0)
                    return idx, 1, 0, 1, 0
            finally:
                if proc is not None:
                    for st_io in (proc.stdin, proc.stdout):
                        if st_io is not None:
                            with contextlib.suppress(OSError):
                                st_io.close()
                if w_fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(w_fd)
                if r_fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(r_fd)

        n = len(items)
        syn_v, tout_v, rerr_v, pass_v = [0] * n, [0] * n, [0] * n, [0] * n
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            for idx, sv, tv, rv, pv in pool.map(_exec_one, range(n)):
                syn_v[idx], tout_v[idx], rerr_v[idx], pass_v[idx] = sv, tv, rv, pv
    finally:
        if sys.platform != "win32":
            os.chmod(ro_dir, 0o700)
        with contextlib.suppress(Exception):
            os.rmdir(ro_dir)

    nf = float(max(1, len(items)))
    syn_r, tout_r, rerr_r, pass_r = sum(syn_v) / nf, sum(tout_v) / nf, sum(rerr_v) / nf, sum(pass_v) / nf
    part_sum = (1.0 - syn_r) + tout_r + rerr_r + pass_r
    assert abs(part_sum - 1.0) < 1e-9, f"MBPP+ disjoint partition violated: {part_sum}"
    return {
        "n": len(items),
        "sandbox_tier": tier_name,
        "pass_at_1": pass_r,
        "syntax_valid": syn_r,
        "timeout_rate": tout_r,
        "runtime_error_rate": rerr_r,
        "partition_sum": part_sum,
        "per_item_pass": pass_v,
    }


# =============================================================================
# 4. Broker Server Loop & Parent Client Wrapper
# =============================================================================

def _run_broker_server() -> None:
    _set_pdeathsig_sigkill()
    orig_in = os.fdopen(os.dup(0), "rb", buffering=0)
    orig_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sym_worker = _PersistentSympyWorker()
    try:
        while True:
            req = _recv_msg(orig_in)
            if req is None:
                break
            op = req.get("op")
            try:
                if op == "ping":
                    _send_msg(orig_out, {"ok": True, "pid": os.getpid()})
                elif op == "mbpp_batch":
                    res = _run_mbpp_batch(
                        req["items"],
                        req["codes"],
                        max_workers=int(req.get("max_workers", 4)),
                        wall_timeout=float(req.get("wall_timeout", 6.0)),
                    )
                    _send_msg(orig_out, {"ok": True, "result": res})
                elif op == "sympy_batch":
                    timeout = float(req.get("timeout", 0.5))
                    cache_map: dict[tuple[str, str, bool], bool] = {}
                    results: list[bool] = []
                    for row in req["pairs"]:
                        p_s = str(row[0])
                        g_s = str(row[1])
                        unord = bool(row[2]) if len(row) >= 3 else False
                        key = (p_s, g_s, unord)
                        if key not in cache_map:
                            cache_map[key] = sym_worker.check_one(p_s, g_s, timeout=timeout, unordered=unord)
                        results.append(cache_map[key])
                    _send_msg(orig_out, {"ok": True, "results": results})
                elif op == "shutdown":
                    _send_msg(orig_out, {"ok": True})
                    break
                else:
                    _send_msg(orig_out, {"ok": False, "error": f"Unknown op: {op!r}"})
            except Exception as exc:
                _send_msg(orig_out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        sym_worker.close()


class SandboxBrokerClient:
    """Pre-CUDA parent client spawning isolated `_sandbox_broker.py` via `-B -I -u`."""

    def __init__(self, *, require_pre_torch: bool = True) -> None:
        if require_pre_torch and "torch" in sys.modules:
            raise RuntimeError("SandboxBrokerClient must be spawned BEFORE importing torch!")
        script = str(Path(__file__).resolve())
        self.proc = subprocess.Popen(
            [sys.executable, "-B", "-I", "-u", script, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=(sys.platform != "win32"),
            close_fds=True,
        )
        resp = self._rpc({"op": "ping"})
        assert resp.get("ok") is True, f"Broker ping failed: {resp}"

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        _send_msg(self.proc.stdin, payload)
        resp = _recv_msg(self.proc.stdout)
        if resp is None:
            raise RuntimeError(f"Sandbox broker exited unexpectedly (rc={self.proc.poll()})")
        return resp

    def eval_mbpp_batch(self, items: list[dict[str, Any]], codes: list[str], *, max_workers: int = 4, wall_timeout: float = 6.0) -> dict[str, Any]:
        resp = self._rpc({"op": "mbpp_batch", "items": items, "codes": codes, "max_workers": max_workers, "wall_timeout": wall_timeout})
        assert resp.get("ok") is True, resp
        return dict(resp["result"])

    def eval_sympy_batch(self, pairs: list[Any], *, timeout: float = 0.5) -> list[bool]:
        wire = [
            [str(r["p_sym"]), str(r["g_sym"]), bool(r.get("unordered", False))]
            if isinstance(r, dict)
            else [str(r[0]), str(r[1]), bool(r[2]) if len(r) >= 3 else False]
            for r in pairs
        ]
        resp = self._rpc({"op": "sympy_batch", "pairs": wire, "timeout": timeout})
        assert resp.get("ok") is True, resp
        return [bool(x) for x in resp["results"]]

    def close(self) -> None:
        if getattr(self, "proc", None) is None:
            return
        with contextlib.suppress(Exception):
            if self.proc.poll() is None:
                self._rpc({"op": "shutdown"})
        with contextlib.suppress(Exception):
            self.proc.wait(timeout=3.0)
        if self.proc.poll() is None:
            with contextlib.suppress(Exception):
                if sys.platform != "win32":
                    os.killpg(self.proc.pid, signal.SIGKILL)
                else:
                    self.proc.kill()
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=2.0)
        for st in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if st is not None:
                with contextlib.suppress(Exception):
                    st.close()
        self.proc = None  # type: ignore[assignment]

    def __enter__(self) -> SandboxBrokerClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-CUDA isolated sandbox broker for MBPP+100 and AST-whitelisted SymPy grading")
    ap.add_argument("--serve", action="store_true", help="Run JSON-RPC broker loop on stdin/stdout")
    ap.add_argument("--sympy-worker", action="store_true", help="Internal persistent SymPy child loop")
    args = ap.parse_args(argv)
    if args.sympy_worker:
        _run_sympy_worker_loop()
        return 0
    if args.serve:
        _run_broker_server()
        return 0
    print("_sandbox_broker ready (--serve for MBPP+/SymPy RPC)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
