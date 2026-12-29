#!/usr/bin/env python3
"""
Head-to-Head 4-Domain x 4-Tier Expert Worker Benchmark:
  Engine: ik_llama.cpp (-t 4 -tb 8 -rtr, IQK AVX2 + Flash Attention)
  Model:  unsloth/Qwen3.5-4B-GGUF (Q4_K_M, 2.54 GiB, 4-bit full 4.21B params)
  Tools:  Exact same 4 tools & 16 tasks as littlebit_worker.py / run_worker_benchmark.py
          for a 100% apples-to-apples comparison vs LittleBit-2 0.55bpw!
"""
from __future__ import annotations

import json
import re
import resource
import subprocess
import sys
import time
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

BIN = Path("/home/ai-coder/workspace/antigravity/ik_llama.cpp/build/bin/llama-cli")
MODEL = Path("/home/ai-coder/workspace/antigravity/models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf")
OUT_JSON = Path("/home/ai-coder/workspace/antigravity/ik_llama.cpp/qwen35_worker_results.json")


def run_llm(
    user_prompt: str,
    *,
    system: str = "You are a concise, accurate expert assistant. Follow output format strictly.",
    max_tokens: int = 256,
    temp: float = 0.0,
    seed: int = 42,
    timeout_s: int = 180,
) -> tuple[str, float, float, float]:
    """Run Qwen3.5-4B via ik_llama.cpp with thinking disabled for fast direct worker responses."""
    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    cmd = [
        str(BIN),
        "-m", str(MODEL),
        "-t", "4",
        "-tb", "8",
        "-rtr",
        "-c", "2048",
        "-n", str(max_tokens),
        "--temp", str(temp),
        "--seed", str(seed),
        "--no-display-prompt",
        "-p", prompt,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
        wall = time.perf_counter() - t0
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        rss_mb = ru.ru_maxrss / 1024.0
        gen_tps = 0.0
        m = re.search(r"(?<!prompt )eval time\s*=\s*[\d.]+\s*ms\s*/\s*\d+\s*(?:runs|tokens).*,\s*([\d.]+)\s*tokens per second", proc.stderr)
        if m:
            gen_tps = float(m.group(1))
        out = proc.stdout.replace("[end of text]", "").replace("<|im_end|>", "").strip()
        # Strip residual think block if emitted
        if "</think>" in out:
            out = out.split("</think>", 1)[1].strip()
        return out, wall, rss_mb, gen_tps
    except subprocess.TimeoutExpired:
        return "[TIMEOUT]", time.perf_counter() - t0, 0.0, 0.0


def _extract_json(text: str) -> dict[str, Any] | None:
    s = text.strip()
    m_cb = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.DOTALL | re.IGNORECASE)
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


def _extract_python(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    body = m.group(1) if m else text
    return body.strip() + "\n"


def _extract_html(text: str) -> str:
    m = re.search(r"```(?:html)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    body = m.group(1) if m else text
    return body.strip()


def route_tool(summary: str) -> tuple[str | None, float, float]:
    out, wall, rss, _ = run_llm(
        f'Choose the single best tool from ["calc","code","security","uiux"] for this request.\n'
        f'Reply ONLY JSON like {{"tool":"calc"}}.\nRequest: {summary}',
        max_tokens=20, temp=0.0,
    )
    obj = _extract_json(out)
    return (obj.get("tool") if isinstance(obj, dict) else None), wall, rss


def run_calc() -> list[WorkerResult]:
    results = []
    for t in CALC_TASKS:
        out, wall, rss, _ = run_llm(
            f'Output ONLY JSON calling the calc tool with a valid Python/SymPy expression.\n'
            f'Format: {{"tool":"calc","expr":"..."}}\n'
            f'Task: Compute {t["expr_ref"]}',
            max_tokens=96, temp=0.0,
        )
        obj = _extract_json(out)
        expr = obj.get("expr", "") if isinstance(obj, dict) else ""
        tres = calc_tool(expr) if expr else {"ok": False, "error": f"bad json: {out[:60]}"}
        ans = str(tres.get("result", "")) if tres.get("ok") else str(tres.get("error", ""))
        ok = bool(tres.get("ok") and t["check"](ans))
        routed, rwall, rrss = route_tool(t["summary"])
        results.append(WorkerResult(
            mode="WORKER_QWEN35_4B", domain="CALC", tier=t["tier"], task_name=t["name"],
            passed=ok, score=100.0 if ok else 0.0,
            wall_s=round(wall, 2), peak_rss_mb=round(max(rss, rrss), 1),
            llm_calls=1, tool_calls=1, raw_output=out[:180],
            tool_trace=[{"expr": expr, "tool_out": tres, "route": routed, "route_wall_s": round(rwall, 2)}],
            notes=f"route={routed} ans={ans[:38]}",
        ))
        print(f"[CALC {t['tier']}] {'PASS' if ok else 'FAIL'} (route={routed}, {wall:.1f}s) -> {ans[:42]}", flush=True)
    return results


def run_code() -> list[WorkerResult]:
    results = []
    for t in CODE_TASKS:
        max_tok = 520 if t["tier"] == "L4-100xStress" else 280
        trace = []
        tot_wall, max_rss = 0.0, 0.0
        best_ev = {"ok": False, "passed": 0, "total": 1, "error": "unrun"}
        best_code = ""
        prompt = (
            f"Write ONLY valid Python 3 code inside a ```python``` block (no explanations).\n"
            f"Task: {t['spec']}\nSignature starts with: {t['sig'].strip()}"
        )
        for attempt in range(2):
            out, wall, rss, _ = run_llm(prompt, max_tokens=max_tok, temp=0.0 if attempt == 0 else 0.2, seed=42 + attempt)
            tot_wall += wall
            max_rss = max(max_rss, rss)
            code = _extract_python(out)
            ev = code_tool(code, t["harness"])
            trace.append({"attempt": attempt + 1, "eval": ev, "wall_s": round(wall, 2)})
            if ev.get("passed", 0) >= best_ev.get("passed", 0):
                best_ev, best_code = ev, code
            if ev["ok"]:
                break
            prompt = (
                f"Fix your Python 3 code. Previous attempt failed at {ev.get('stage')}: {ev.get('error')}\n"
                f"Task: {t['spec']}\nReturn ONLY corrected code inside ```python```.\nPrevious code:\n{code[:1200]}"
            )
        sc = round(100.0 * best_ev["passed"] / best_ev["total"], 1) if best_ev.get("total") else 0.0
        results.append(WorkerResult(
            mode="WORKER_QWEN35_4B", domain="KODING", tier=t["tier"], task_name=t["name"],
            passed=bool(best_ev["ok"]), score=sc,
            wall_s=round(tot_wall, 2), peak_rss_mb=round(max_rss, 1),
            llm_calls=len(trace), tool_calls=len(trace), raw_output=best_code[:220],
            tool_trace=trace, notes=f"{best_ev.get('passed',0)}/{best_ev.get('total',0)} err={str(best_ev.get('error'))[:40]}",
        ))
        print(f"[KODING {t['tier']}] {sc:.0f}% ({best_ev.get('passed',0)}/{best_ev.get('total',0)}, {tot_wall:.1f}s, {len(trace)} calls)", flush=True)
    return results


def run_security() -> list[WorkerResult]:
    results = []
    for t in SEC_TASKS:
        routed, rwall, rrss = route_tool(t["summary"])
        sres = security_tool(t["code"]) if routed == "security" else {"vuln_ids": []}
        tool_found = set(sres["vuln_ids"])
        # Ask Qwen3.5-4B to find ALL vulnerabilities including subtle logic/crypto flaws
        out, wall, rss, _ = run_llm(
            f"Audit this Python code for ALL security vulnerabilities (including CWE names, static bugs like SQLi/XXE/ZipSlip/SSRF/XSS/eval/secrets, "
            f"AND logic/crypto flaws like TOCTOU race condition, BOLA/IDOR, mass assignment, ReDoS catastrophic backtracking, AES-GCM nonce reuse).\n"
            f"Be concise: one bullet per vulnerability with its exact name and fix.\n\n```python\n{t['code']}```",
            max_tokens=260, temp=0.0,
        )
        sc_llm_only, f_llm = _score_sec(out, t["expected_vulns"], t["keywords"], tool_found=set())
        sc_combined, f_comb = _score_sec(out, t["expected_vulns"], t["keywords"], tool_found=tool_found)
        results.append(WorkerResult(
            mode="WORKER_QWEN35_4B", domain="SECURITY", tier=t["tier"], task_name=t["name"],
            passed=sc_combined >= 80.0, score=sc_combined,
            wall_s=round(rwall + wall, 2), peak_rss_mb=round(max(rrss, rss), 1),
            llm_calls=2, tool_calls=1 if routed == "security" else 0, raw_output=out[:260],
            tool_trace=[{"route": routed, "static_hit": sorted(tool_found & t["expected_vulns"]), "llm_only_score": sc_llm_only, "llm_hit": sorted(f_llm)}],
            notes=f"{len(f_comb)}/{len(t['expected_vulns'])} (route={routed}, llm_only={sc_llm_only:.0f}%, tool={len(tool_found & t['expected_vulns'])})",
        ))
        print(f"[SECURITY {t['tier']}] combined={sc_combined:.0f}% (llm_only={sc_llm_only:.0f}%, tool={len(tool_found & t['expected_vulns'])}, route={routed}, {rwall+wall:.1f}s)", flush=True)
    return results


def run_uiux() -> list[WorkerResult]:
    results = []
    for t in UIUX_TASKS:
        is_l4 = t["tier"] == "L4-100xStress"
        max_tok = 650 if is_l4 else 320
        prompt = f"Return ONLY self-contained HTML+CSS{'+JS' if is_l4 else ''} inside a ```html``` block (no prose).\n{t['prompt']}"
        out, wall, rss, _ = run_llm(prompt, max_tokens=max_tok, temp=0.0)
        html = _extract_html(out)
        aud = uiux_tool(html, target_level=t["target_level"])
        if is_l4:
            sc, missing = _grade_uiux_l4(html, aud)
            note = f"AAA_12check={sc}% missing={missing[:4]}"
        else:
            sc = float(aud["score"])
            note = f"contrast={aud.get('min_contrast')} issues={aud.get('issues')[:2]}"
        results.append(WorkerResult(
            mode="WORKER_QWEN35_4B", domain="UI/UX", tier=t["tier"], task_name=t["name"],
            passed=sc >= 85.0, score=sc,
            wall_s=round(wall, 2), peak_rss_mb=round(rss, 1),
            llm_calls=1, tool_calls=1, raw_output=html[:260],
            tool_trace=[{"contrast": aud.get("min_contrast"), "issues": aud.get("issues", [])[:4]}],
            notes=note,
        ))
        print(f"[UI/UX {t['tier']}] {sc:.0f}% ({wall:.1f}s, {note})", flush=True)
    return results


def main() -> None:
    t0 = time.perf_counter()
    all_res: list[WorkerResult] = []
    all_res.extend(run_calc())
    all_res.extend(run_code())
    all_res.extend(run_security())
    all_res.extend(run_uiux())
    tot = time.perf_counter() - t0
    OUT_JSON.write_text(json.dumps({"total_wall_s": round(tot, 2), "engine": "ik_llama.cpp", "model": str(MODEL), "results": [asdict(r) for r in all_res]}, indent=2))
    print("\n" + "=" * 92)
    print(f"QWEN3.5-4B (ik_llama.cpp Q4_K_M) COMPLETE in {tot:.1f}s -> {OUT_JSON}")
    print("=" * 92)
    for r in all_res:
        print(f"{r.domain:<9} {r.tier:<16} {'PASS' if r.passed else 'FAIL':<4} {r.score:>6.1f}%  ({r.wall_s:>5.1f}s)  {r.notes[:52]}")


if __name__ == "__main__":
    main()
