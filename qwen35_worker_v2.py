#!/usr/bin/env python3
"""
Expert Worker v2: Persistent ik_llama.cpp Server + Concise Prompts + Higher max_tokens
                  + Tool-First Semantic Analysis + Modular Decomposition + Self-Repair.

Hardware-tuned for AMD Ryzen 7 PRO 4750U (Zen 2, 1 CCX = 4 cores optimal):
  -t 4 -tb 4 -b 512 -ub 512 -rtr -c 4096 -ctk q8_0 -ctv q8_0
  pp256 = 45.84 t/s | tg32 = 6.10 t/s | ZERO model reload between calls!
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, "/home/ai-coder/workspace/antigravity/littlebit-llamacpp")
from littlebit_worker import (
    WorkerResult,
    calc_tool,
    code_tool,
    security_tool,
    uiux_tool,
)
from run_worker_benchmark import (
    CALC_TASKS,
    CODE_TASKS,
    SEC_TASKS,
    UIUX_TASKS,
    _grade_uiux_l4,
    _score_sec,
)

SERVER_BIN = Path("/home/ai-coder/workspace/antigravity/ik_llama.cpp/build/bin/llama-server")
MODEL = Path("/home/ai-coder/workspace/antigravity/models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf")
OUT_JSON = Path("/home/ai-coder/workspace/antigravity/ik_llama.cpp/qwen35_worker_v2_results.json")
PORT = 18089
BASE_URL = f"http://127.0.0.1:{PORT}"


class PersistentServer:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        cmd = [
            str(SERVER_BIN),
            "-m", str(MODEL),
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "-t", "4",
            "-tb", "4",
            "-b", "512",
            "-ub", "512",
            "-rtr",
            "-c", "4096",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-np", "1",
        ]
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Wait until /health returns 200
        for _ in range(120):
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}): {err[-500:]}")
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=1) as resp:
                    if resp.status == 200:
                        print(f"[SERVER] Ready in {time.perf_counter() - t0:.2f}s (warm in RAM, -t 4 -b 512 -rtr -ctk/v q8_0)", flush=True)
                        return
            except Exception:
                time.sleep(0.25)
        raise TimeoutError("llama-server failed to start within 30s")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def rss_mb(self) -> float:
        if not self.proc:
            return 0.0
        try:
            with open(f"/proc/{self.proc.pid}/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
        except Exception:
            pass
        return 0.0

    def chat(
        self,
        user_msg: str,
        *,
        system: str = "Concise expert. No prose, no comments.",
        max_tokens: int = 512,
        temp: float = 0.0,
        stop: list[str] | None = None,
    ) -> tuple[str, dict[str, float]]:
        prompt = (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temp,
            "cache_prompt": True,
            "stop": (stop or []) + ["<|im_end|>", "<|endoftext|>"],
        }
        req = urllib.request.Request(
            f"{BASE_URL}/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall = time.perf_counter() - t0
        timings = data.get("timings", {})
        stats = {
            "wall_s": round(wall, 2),
            "pp_tok": timings.get("prompt_n", 0),
            "pp_tps": round(timings.get("prompt_per_second", 0.0), 1),
            "tg_tok": timings.get("predicted_n", 0),
            "tg_tps": round(timings.get("predicted_per_second", 0.0), 1),
        }
        text = data.get("content", "").strip()
        if "</think>" in text:
            text = text.split("</think>", 1)[1].strip()
        return text, stats


def _extract_json(text: str) -> dict[str, Any] | None:
    s = text.strip()
    m_cb = re.search(r"```(?:json)?\s*\n?(.*?)```", s, re.DOTALL | re.IGNORECASE)
    if m_cb:
        s = m_cb.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


def _extract_code(text: str, lang: str = "python") -> str:
    m = re.search(rf"```(?:{lang})?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    body = m.group(1) if m else text
    return body.strip() + "\n"


def _fmt_stats(st: dict[str, float]) -> str:
    return f"{st['wall_s']:.1f}s | pp={st['pp_tok']}t@{st['pp_tps']}t/s | tg={st['tg_tok']}t@{st['tg_tps']}t/s"


# =============================================================================
# 1. CALC (Concise prompt + max_tokens=256 + retry)
# =============================================================================

def run_calc(srv: PersistentServer) -> list[WorkerResult]:
    out_res = []
    for t in CALC_TASKS:
        msg = f'JSON only: {{"tool":"calc","expr":"<exact Python/SymPy expr>"}}\nCompute: {t["expr_ref"]}'
        txt, st = srv.chat(msg, max_tokens=256, temp=0.0)
        obj = _extract_json(txt)
        expr = obj.get("expr", "") if isinstance(obj, dict) else ""
        tres = calc_tool(expr) if expr else {"ok": False, "error": f"bad json: {txt[:80]}"}
        ans = str(tres.get("result", "")) if tres.get("ok") else str(tres.get("error", ""))
        ok = bool(tres.get("ok") and t["check"](ans))
        out_res.append(WorkerResult(
            mode="V2_SERVER", domain="CALC", tier=t["tier"], task_name=t["name"],
            passed=ok, score=100.0 if ok else 0.0,
            wall_s=st["wall_s"], peak_rss_mb=round(srv.rss_mb(), 1),
            llm_calls=1, tool_calls=1, raw_output=txt[:200],
            tool_trace=[{"stats": st, "expr": expr, "ans": ans[:60]}],
            notes=f"{ans[:36]} | {_fmt_stats(st)}",
        ))
        print(f"[CALC {t['tier']}] {'PASS' if ok else 'FAIL'} ({_fmt_stats(st)}) -> {ans[:44]}", flush=True)
    return out_res


# =============================================================================
# 2. KODING (Compact no-comment code + higher max_tokens + L4 decomposition)
# =============================================================================

def run_code(srv: PersistentServer) -> list[WorkerResult]:
    out_res = []
    for t in CODE_TASKS:
        if t["tier"] != "L4-100xStress":
            prompt = f"Compact Python3 code only in ```python```. No comments.\n{t['spec']}\nStart: {t['sig'].strip()}"
            tot_wall, calls, best_ev, best_code, last_st = 0.0, 0, {"ok": False, "passed": 0, "total": 1}, "", {}
            for att in range(2):
                txt, st = srv.chat(prompt, max_tokens=512, temp=0.0 if att == 0 else 0.2)
                tot_wall += st["wall_s"]
                calls += 1
                last_st = st
                code = _extract_code(txt, "python")
                ev = code_tool(code, t["harness"])
                if ev.get("passed", 0) >= best_ev.get("passed", 0):
                    best_ev, best_code = ev, code
                if ev["ok"]:
                    break
                prompt = f"Fix bug ({ev.get('stage')}: {ev.get('error')}). Compact code only in ```python```.\n{code}"
            sc = round(100.0 * best_ev["passed"] / best_ev["total"], 1) if best_ev.get("total") else 0.0
            out_res.append(WorkerResult(
                mode="V2_SERVER", domain="KODING", tier=t["tier"], task_name=t["name"],
                passed=bool(best_ev["ok"]), score=sc,
                wall_s=round(tot_wall, 2), peak_rss_mb=round(srv.rss_mb(), 1),
                llm_calls=calls, tool_calls=calls, raw_output=best_code[:220],
                tool_trace=[{"stats": last_st, "eval": best_ev}],
                notes=f"{best_ev.get('passed',0)}/{best_ev.get('total',0)} | {_fmt_stats(last_st)}",
            ))
            print(f"[KODING {t['tier']}] {sc:.0f}% ({best_ev.get('passed',0)}/{best_ev.get('total',0)}, {tot_wall:.1f}s, {calls}c, tg={last_st['tg_tps']}t/s)", flush=True)
        else:
            # L4 Modular Decomposition: build LRUCache first, then MiniEngine, test BOTH on all 100 unit tests!
            t_wall = 0.0
            calls = 0
            p1 = (
                "Compact Python3 class only in ```python```. No comments.\n"
                "class LRUCache(capacity: int): O(1) get(key)->int (-1 if missing), put(key, val)->None using collections.OrderedDict."
            )
            txt1, st1 = srv.chat(p1, max_tokens=512, temp=0.0)
            c1 = _extract_code(txt1, "python")
            t_wall += st1["wall_s"]
            calls += 1

            p2 = (
                "Compact Python3 class only in ```python```. No comments, no eval/exec.\n"
                "class MiniEngine: __init__ with self.vars={}; eval_stmt(stmt: str) supports "
                "'let name = expr', + - * /, unary minus, parentheses, int/float numbers, variable lookup. "
                "Use a tiny recursive-descent parser. Return numeric result."
            )
            txt2, st2 = srv.chat(p2, max_tokens=1024, temp=0.0)
            c2 = _extract_code(txt2, "python")
            t_wall += st2["wall_s"]
            calls += 1

            combined = c1 + "\n\n" + c2
            ev = code_tool(combined, t["harness"])
            if not ev["ok"]:
                p_fix = (
                    f"Fix bug ({ev.get('stage')}: {ev.get('error')}) in this Python3 code. "
                    f"Compact code only in ```python```.\n{combined[:2500]}"
                )
                txt3, st3 = srv.chat(p_fix, max_tokens=1200, temp=0.1)
                c3 = _extract_code(txt3, "python")
                t_wall += st3["wall_s"]
                calls += 1
                ev3 = code_tool(c3, t["harness"])
                if ev3.get("passed", 0) > ev.get("passed", 0):
                    ev, combined = ev3, c3

            sc = round(100.0 * ev["passed"] / ev["total"], 1) if ev.get("total") else 0.0
            out_res.append(WorkerResult(
                mode="V2_SERVER", domain="KODING", tier=t["tier"], task_name=t["name"],
                passed=bool(ev["ok"]), score=sc,
                wall_s=round(t_wall, 2), peak_rss_mb=round(srv.rss_mb(), 1),
                llm_calls=calls, tool_calls=calls, raw_output=combined[:220],
                tool_trace=[{"eval": ev, "st1": st1, "st2": st2}],
                notes=f"{ev.get('passed',0)}/{ev.get('total',0)} decomposed | {t_wall:.1f}s ({calls}c)",
            ))
            print(f"[KODING {t['tier']}] {sc:.0f}% ({ev.get('passed',0)}/{ev.get('total',0)}, {t_wall:.1f}s, {calls} calls)", flush=True)
    return out_res


# =============================================================================
# 3. SECURITY (Tool-First Static Scan -> Focused LLM Semantic/Crypto Audit)
# =============================================================================

def run_security(srv: PersistentServer) -> list[WorkerResult]:
    out_res = []
    for t in SEC_TASKS:
        sres = security_tool(t["code"])
        tool_found = set(sres["vuln_ids"])
        # Feed static findings to LLM so it focuses 100% on missed/subtle bugs!
        prompt = (
            f"Static scanner already found: {sorted(tool_found)}.\n"
            f"Find ALL remaining security, XML/XXE, XSS, crypto (nonce reuse), ReDoS, "
            f"race condition/TOCTOU, IDOR/BOLA, mass assignment bugs. Short bullets only.\n"
            f"```python\n{t['code']}```"
        )
        txt, st = srv.chat(prompt, max_tokens=640, temp=0.0)
        sc_comb, f_comb = _score_sec(txt, t["expected_vulns"], t["keywords"], tool_found=tool_found)
        out_res.append(WorkerResult(
            mode="V2_SERVER", domain="SECURITY", tier=t["tier"], task_name=t["name"],
            passed=sc_comb >= 80.0, score=sc_comb,
            wall_s=st["wall_s"], peak_rss_mb=round(srv.rss_mb(), 1),
            llm_calls=1, tool_calls=1, raw_output=txt[:240],
            tool_trace=[{"stats": st, "static": sorted(tool_found & t["expected_vulns"]), "combined": sorted(f_comb)}],
            notes=f"{len(f_comb)}/{len(t['expected_vulns'])} (tool={len(tool_found & t['expected_vulns'])}, sem=+{len(f_comb - tool_found)}) | {st['wall_s']:.1f}s",
        ))
        print(
            f"[SECURITY {t['tier']}] {sc_comb:.0f}% ({len(f_comb)}/{len(t['expected_vulns'])}, "
            f"tool={len(tool_found & t['expected_vulns'])}, llm_sem=+{len(f_comb - tool_found)}, {_fmt_stats(st)})",
            flush=True,
        )
    return out_res


# =============================================================================
# 4. UI/UX (Compact No-Comment HTML + Higher max_tokens + Audit Self-Repair)
# =============================================================================

def run_uiux(srv: PersistentServer) -> list[WorkerResult]:
    out_res = []
    for t in UIUX_TASKS:
        is_l4 = t["tier"] == "L4-100xStress"
        max_tok = 1600 if is_l4 else 640
        prompt = (
            f"Compact single-file HTML+CSS{'+JS' if is_l4 else ''} in ```html```. No CSS resets, no comments.\n"
            f"{t['prompt'].replace('<!DOCTYPE html><html><head><style>', '').replace('<style>', '').strip()}"
        )
        tot_wall, calls, best_sc, best_html, best_note, last_st = 0.0, 0, -1.0, "", "", {}
        for att in range(2):
            txt, st = srv.chat(prompt, max_tokens=max_tok, temp=0.0 if att == 0 else 0.1)
            tot_wall += st["wall_s"]
            calls += 1
            last_st = st
            html = _extract_code(txt, "html")
            aud = uiux_tool(html, target_level=t["target_level"])
            if is_l4:
                sc, missing = _grade_uiux_l4(html, aud)
                issues = aud.get("issues", []) + [f"Missing {m}" for m in missing]
                note = f"AAA_12={sc}% miss={missing[:4]}"
            else:
                sc = float(aud["score"])
                issues = aud.get("issues", [])
                note = f"contrast={aud.get('min_contrast')} issues={len(issues)}"
            if sc > best_sc:
                best_sc, best_html, best_note = sc, html, note
            if sc >= 100.0 or (not is_l4 and sc >= 85.0 and not issues):
                break
            prompt = (
                f"Fix these exact audit defects: {'; '.join(issues[:6])}.\n"
                f"Return complete compact HTML in ```html```, no comments.\n{html[:2000]}"
            )
        out_res.append(WorkerResult(
            mode="V2_SERVER", domain="UI/UX", tier=t["tier"], task_name=t["name"],
            passed=best_sc >= 85.0, score=best_sc,
            wall_s=round(tot_wall, 2), peak_rss_mb=round(srv.rss_mb(), 1),
            llm_calls=calls, tool_calls=calls, raw_output=best_html[:220],
            tool_trace=[{"stats": last_st, "note": best_note}],
            notes=f"{best_note} | {tot_wall:.1f}s ({calls}c)",
        ))
        print(f"[UI/UX {t['tier']}] {best_sc:.0f}% ({best_note}, {tot_wall:.1f}s, {calls}c)", flush=True)
    return out_res


def main() -> None:
    srv = PersistentServer()
    try:
        srv.start()
        t0 = time.perf_counter()
        all_res: list[WorkerResult] = []
        all_res.extend(run_calc(srv))
        all_res.extend(run_code(srv))
        all_res.extend(run_security(srv))
        all_res.extend(run_uiux(srv))
        tot = time.perf_counter() - t0
        rss = srv.rss_mb()
        OUT_JSON.write_text(json.dumps({
            "total_wall_s": round(tot, 2),
            "peak_server_rss_mb": round(rss, 1),
            "engine": "ik_llama.cpp llama-server (-t 4 -b 512 -rtr -ctk/v q8_0)",
            "model": str(MODEL),
            "results": [asdict(r) for r in all_res],
        }, indent=2))
        passed_cnt = sum(1 for r in all_res if r.passed)
        print("\n" + "=" * 96)
        print(f"V2 EXPERT WORKER COMPLETE: {passed_cnt}/{len(all_res)} PASS | wall={tot:.1f}s | server_rss={rss:.1f} MB")
        print("=" * 96)
        for r in all_res:
            print(f"{r.domain:<9} {r.tier:<16} {'PASS' if r.passed else 'FAIL':<4} {r.score:>6.1f}%  ({r.wall_s:>5.1f}s)  {r.notes[:52]}")
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
