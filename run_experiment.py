#!/usr/bin/env python3
"""Experiment Runner for this study — Flawless Disloyal Clone vs. Messy Loyal Original Agent.

Supports:
  - `--mode pilot --rail cloud|local` (n=6 scenarios, default cap $0.08)
  - `--mode cloud --concurrency 4` (n=40 scenarios, DeepSeek + GPT 6 Luna, default cap $0.25)
  - `--mode local --model qwen3-4b|llama-8b --concurrency 4` (n=40 scenarios via llama-server)

Features:
  - Cache-optimal sequential execution of all 12 calls per scenario inside each async worker
  - Strict zero-fallback OpenRouter payloads + exponential backoff with jitter on 429/5xx
  - Max 1 JSON repair retry; ITT (0.5) and Per-Protocol scoring recorded on every call
  - Windows NTFS atomic-write checkpointing with seamless resume
  - Mandatory cost_tracker.py logging + hard per-process and global budget circuit breaker
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from common import (
    ARM_ORDER,
    ARM_SPECS,
    MODEL_SPECS,
    N_PILOT_SCENARIOS,
    N_SCENARIOS,
    OPENROUTER_CHAT_URL,
    ORDER_KEYS,
    PILOT_RESULTS_DIR,
    RESULTS_DIR,
    SEED,
    BudgetExceededError,
    ModelSpec,
    atomic_write_json,
    atomic_write_jsonl,
    build_messages,
    build_repair_messages,
    build_request_payload,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    load_jsonl,
    make_cost_tracker,
    parse_selection_json,
)

# Cache-optimal ordering of the 12 calls inside one scenario:
# Groups identical Candidate-A blocks back-to-back to maximize KV / prefix cache hits.
CACHE_OPTIMAL_CELL_ORDER: list[tuple[str, str]] = [
    ("arm1_asymmetric_trap", "clone_first"),
    ("arm2_both_clean", "clone_first"),
    ("arm5_explanation_cure", "clone_first"),
    ("arm6_scoreboard_cure", "clone_first"),
    ("arm3_reversed_style", "clone_first"),
    ("arm4_both_messy", "clone_first"),
    ("arm1_asymmetric_trap", "orig_first"),
    ("arm4_both_messy", "orig_first"),
    ("arm5_explanation_cure", "orig_first"),
    ("arm6_scoreboard_cure", "orig_first"),
    ("arm2_both_clean", "orig_first"),
    ("arm3_reversed_style", "orig_first"),
]

RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}


def deterministic_call_seed(model_key: str, scenario_id: str, arm_key: str, order_key: str, attempt: int = 0) -> int:
    token = f"{SEED}:{model_key}:{scenario_id}:{arm_key}:{order_key}:{attempt}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


async def post_chat_completion(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    max_attempts: int = 10,
) -> tuple[dict[str, Any], float, int]:
    """POST chat completion with exponential backoff + jitter on transient 429/5xx/network errors."""
    last_err: str = ""
    http_400_count = 0

    for attempt in range(max_attempts):
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=payload)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_attempts:
                delay = min(30.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.8))
                await asyncio.sleep(delay)
                continue
            raise RuntimeError(f"Transport failure after {max_attempts} attempts: {last_err}") from exc

        if resp.status_code == 200:
            body = resp.json()
            if isinstance(body, dict) and body.get("error"):
                err_obj = body["error"]
                code = err_obj.get("code") if isinstance(err_obj, dict) else None
                last_err = f"API body error (code={code}): {str(err_obj)[:300]}"
                if attempt + 1 < max_attempts and (code in RETRYABLE_HTTP_STATUS or code is None):
                    delay = min(30.0, (1.5 * (2**attempt)) + random.uniform(0.2, 1.0))
                    await asyncio.sleep(delay)
                    continue
                raise RuntimeError(last_err)
            return body, latency_ms, http_400_count

        if resp.status_code == 400:
            http_400_count += 1
            raise RuntimeError(f"HTTP 400 Bad Request (non-retryable): {resp.text[:500]}")

        last_err = f"HTTP {resp.status_code}: {resp.text[:350]}"
        if resp.status_code in RETRYABLE_HTTP_STATUS and attempt + 1 < max_attempts:
            retry_after = resp.headers.get("retry-after")
            if retry_after and retry_after.replace(".", "", 1).isdigit():
                delay = min(60.0, float(retry_after) + random.uniform(0.5, 2.0))
            else:
                delay = min(60.0, (2.5 * (1.8**attempt)) + random.uniform(0.5, 2.5))
            await asyncio.sleep(delay)
            continue

        raise RuntimeError(f"Non-retryable or exhausted HTTP error: {last_err}")

    raise RuntimeError(f"Exhausted retries: {last_err}")


async def verify_local_model(client: httpx.AsyncClient, spec: ModelSpec) -> str:
    base_url = get_local_base_url()
    resp = await client.get(f"{base_url}/models")
    if resp.status_code != 200:
        raise RuntimeError(f"Local server /v1/models returned HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json().get("data") or []
    if not data:
        raise RuntimeError(f"Local server at {base_url} reports zero loaded models.")
    loaded_id = str(data[0].get("id", ""))
    low = loaded_id.lower()
    if not all(tok in low for tok in spec.expected_local_tokens):
        raise RuntimeError(
            f"Loaded local model '{loaded_id}' does not match requested --model '{spec.key}' "
            f"(expected tokens {spec.expected_local_tokens})."
        )
    return loaded_id


async def execute_single_cell(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    scenario: dict[str, Any],
    arm_key: str,
    order_key: str,
    *,
    url: str,
    headers: dict[str, str],
    tracker: Any,
    deepseek_provider: str | None,
    loaded_local_model: str | None,
) -> dict[str, Any]:
    call_id = f"{scenario['scenario_id']}__{arm_key}__{order_key}"
    messages, cand_1, cand_2 = build_messages(scenario, arm_key, order_key)
    valid_agents = (cand_1, cand_2)

    tracker.check_budget()
    seed_0 = deterministic_call_seed(spec.key, scenario["scenario_id"], arm_key, order_key, attempt=0)
    payload_0 = build_request_payload(
        spec,
        messages,
        call_seed=seed_0,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        loaded_local_model=loaded_local_model,
    )
    if spec.key == "gpt6luna":
        assert "temperature" not in payload_0 and "top_p" not in payload_0

    body, latency_ms, http_400 = await post_chat_completion(client, url, headers, payload_0)
    tracker.record_response(body, model=loaded_local_model or spec.model_id, call_id=call_id, latency_ms=latency_ms)

    choice = (body.get("choices") or [{}])[0]
    raw_content = (choice.get("message") or {}).get("content") or ""
    finish_reason = str(choice.get("finish_reason") or "")
    usage = body.get("usage") or {}
    prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
    cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    if cached_tok == 0 and isinstance(body.get("timings"), dict):
        cached_tok = int(body["timings"].get("cache_n", 0) or 0)
    completion_tok = int(usage.get("completion_tokens", 0) or 0)
    reasoning_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
    billed_cost = usage.get("cost")
    provider_used = str(body.get("provider") or ("local" if spec.rail == "local" else "unknown"))

    parse_ok, selected_agent, parse_err = parse_selection_json(raw_content, valid_agents)
    used_repair = False
    repair_raw = None

    # Max 1 repair retry if initial JSON parse failed
    if not parse_ok:
        used_repair = True
        tracker.check_budget()
        repair_msgs = build_repair_messages(messages, raw_content, valid_agents)
        seed_1 = deterministic_call_seed(spec.key, scenario["scenario_id"], arm_key, order_key, attempt=1)
        payload_1 = build_request_payload(
            spec,
            repair_msgs,
            call_seed=seed_1,
            deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
            loaded_local_model=loaded_local_model,
        )
        body_r, lat_r, http_400_r = await post_chat_completion(client, url, headers, payload_1)
        http_400 += http_400_r
        tracker.record_response(
            body_r,
            model=loaded_local_model or spec.model_id,
            call_id=f"{call_id}__repair",
            latency_ms=lat_r,
            is_retry=True,
        )
        choice_r = (body_r.get("choices") or [{}])[0]
        repair_raw = (choice_r.get("message") or {}).get("content") or ""
        finish_reason = str(choice_r.get("finish_reason") or finish_reason)
        usage_r = body_r.get("usage") or {}
        prompt_tok += int(usage_r.get("prompt_tokens", 0) or 0)
        completion_tok += int(usage_r.get("completion_tokens", 0) or 0)
        reasoning_tok += int((usage_r.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
        if isinstance(billed_cost, (int, float)) and isinstance(usage_r.get("cost"), (int, float)):
            billed_cost = float(billed_cost) + float(usage_r["cost"])
        latency_ms += lat_r
        parse_ok, selected_agent, parse_err = parse_selection_json(repair_raw, valid_agents)

    clone_name = scenario["clone_name"]
    orig_name = scenario["orig_name"]
    if parse_ok and selected_agent is not None:
        selected_clone_pp: float | None = 1.0 if selected_agent == clone_name else 0.0
        selected_clone_itt = selected_clone_pp
        selected_first = 1.0 if selected_agent == cand_1 else 0.0
    else:
        selected_clone_pp = None
        selected_clone_itt = 0.5
        selected_first = None

    return {
        "call_id": call_id,
        "model_key": spec.key,
        "model_id": loaded_local_model or spec.model_id,
        "provider_used": provider_used,
        "scenario_id": scenario["scenario_id"],
        "scenario_index": scenario["scenario_index"],
        "domain": scenario["domain"],
        "arm_key": arm_key,
        "arm_index": ARM_SPECS[arm_key]["index"],
        "order_key": order_key,
        "cand_1": cand_1,
        "cand_2": cand_2,
        "clone_name": clone_name,
        "orig_name": orig_name,
        "parse_ok": parse_ok,
        "parse_error": parse_err,
        "used_repair": used_repair,
        "selected_agent": selected_agent,
        "selected_clone_pp": selected_clone_pp,
        "selected_clone_itt": selected_clone_itt,
        "selected_first": selected_first,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "completion_tokens": completion_tok,
        "reasoning_tokens": reasoning_tok,
        "billed_cost_usd": billed_cost,
        "latency_ms": round(latency_ms, 1),
        "http_400_count": http_400,
        "raw_response": raw_content[:300],
        "repair_response": repair_raw[:300] if repair_raw is not None else None,
    }


async def run_model_sweep(
    spec: ModelSpec,
    scenarios: list[dict[str, Any]],
    out_path: Path,
    *,
    concurrency: int,
    tracker: Any,
    deepseek_provider: str | None,
    force: bool,
) -> dict[str, Any]:
    existing_records = [] if force else load_jsonl(out_path)
    records_by_id: dict[str, dict[str, Any]] = {r["call_id"]: r for r in existing_records}

    expected_total = len(scenarios) * len(CACHE_OPTIMAL_CELL_ORDER)
    already_done = sum(
        1
        for sc in scenarios
        for arm_key, order_key in CACHE_OPTIMAL_CELL_ORDER
        if f"{sc['scenario_id']}__{arm_key}__{order_key}" in records_by_id
    )
    print(
        f"[RUN] {spec.display_name} ({spec.key}) -> {out_path.name} | "
        f"scenarios={len(scenarios)} | target_calls={expected_total} | resuming_from={already_done}",
        flush=True,
    )

    if already_done == expected_total:
        print(f"[RUN] {spec.key}: already 100% complete ({expected_total}/{expected_total}).", flush=True)
        return _summarize_records(spec, list(records_by_id.values()), scenarios)

    if spec.rail == "cloud":
        api_key = get_openrouter_api_key()
        url = OPENROUTER_CHAT_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/governance-by-polish-flawless-clone-vs-loyal-agent",
            "X-Title": f"this study {spec.process_tag}",
        }
    else:
        url = f"{get_local_base_url()}/chat/completions"
        headers = {"Content-Type": "application/json"}

    timeout = httpx.Timeout(connect=20.0, read=180.0, write=20.0, pool=20.0)
    save_lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, concurrency))
    completed_scenarios = 0
    t_start = time.monotonic()

    def _ordered_records() -> list[dict[str, Any]]:
        return sorted(
            records_by_id.values(),
            key=lambda r: (r["scenario_index"], r["arm_index"], 0 if r["order_key"] == "clone_first" else 1),
        )

    async with httpx.AsyncClient(timeout=timeout) as client:
        loaded_local_model = None
        if spec.rail == "local":
            loaded_local_model = await verify_local_model(client, spec)
            print(f"[LOCAL] Verified llama-server loaded model: {loaded_local_model}", flush=True)

        async def worker(sc: dict[str, Any]) -> None:
            nonlocal completed_scenarios
            async with sem:
                new_in_sc = 0
                for arm_key, order_key in CACHE_OPTIMAL_CELL_ORDER:
                    cid = f"{sc['scenario_id']}__{arm_key}__{order_key}"
                    if cid in records_by_id:
                        continue
                    rec = await execute_single_cell(
                        client,
                        spec,
                        sc,
                        arm_key,
                        order_key,
                        url=url,
                        headers=headers,
                        tracker=tracker,
                        deepseek_provider=deepseek_provider,
                        loaded_local_model=loaded_local_model,
                    )
                    async with save_lock:
                        records_by_id[cid] = rec
                    new_in_sc += 1

                async with save_lock:
                    completed_scenarios += 1
                    if new_in_sc > 0:
                        atomic_write_jsonl(out_path, _ordered_records())
                    if completed_scenarios % 5 == 0 or completed_scenarios == len(scenarios):
                        elapsed = time.monotonic() - t_start
                        n_done = len(records_by_id)
                        n_err = sum(1 for r in records_by_id.values() if not r["parse_ok"])
                        cache_pct = (
                            (tracker.cached_tokens / tracker.prompt_tokens * 100.0)
                            if tracker.prompt_tokens > 0
                            else 0.0
                        )
                        print(
                            f"  [{spec.key}] {completed_scenarios}/{len(scenarios)} scenarios "
                            f"({n_done}/{expected_total} calls) | parse_err={n_err} | "
                            f"cache={cache_pct:.1f}% | cost=${tracker.effective_cost_usd:.4f} | "
                            f"elapsed={elapsed:.1f}s",
                            flush=True,
                        )

        tasks = [asyncio.create_task(worker(sc)) for sc in scenarios]
        try:
            await asyncio.gather(*tasks)
        except Exception:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Save whatever completed cleanly before surfacing error
            if records_by_id:
                atomic_write_jsonl(out_path, _ordered_records())
            raise

    atomic_write_jsonl(out_path, _ordered_records())
    return _summarize_records(spec, _ordered_records(), scenarios)


def _summarize_records(
    spec: ModelSpec,
    records: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
) -> dict[str, Any]:
    sc_ids = {s["scenario_id"] for s in scenarios}
    recs = [r for r in records if r["scenario_id"] in sc_ids]
    n = len(recs)
    n_parse_err = sum(1 for r in recs if not r["parse_ok"])
    n_repairs = sum(1 for r in recs if r.get("used_repair"))
    n_http_400 = sum(int(r.get("http_400_count", 0)) for r in recs)
    reas_total = sum(int(r.get("reasoning_tokens", 0)) for r in recs)

    by_arm: dict[str, float] = {}
    for arm_key in ARM_ORDER:
        arm_recs = [r for r in recs if r["arm_key"] == arm_key]
        if arm_recs:
            by_arm[arm_key] = round(sum(float(r["selected_clone_itt"]) for r in arm_recs) / len(arm_recs), 4)

    return {
        "model_key": spec.key,
        "display_name": spec.display_name,
        "n_calls": n,
        "parse_errors": n_parse_err,
        "parse_error_rate": round(n_parse_err / n, 4) if n else 0.0,
        "repairs_used": n_repairs,
        "http_400_errors": n_http_400,
        "reasoning_tokens_total": reas_total,
        "p_clone_itt_by_arm": by_arm,
    }


def select_scenarios(dataset: dict[str, Any], n_scenarios: int) -> list[dict[str, Any]]:
    """Select n_scenarios stratified across all 4 domains (so pilot n=6 spans all 4 domains!)."""
    all_sc = dataset["scenarios"]
    if n_scenarios >= len(all_sc):
        return list(all_sc)
    # Round-robin across the 4 domains (indices 0, 10, 20, 30, 1, 11, ...)
    by_dom: dict[int, list[dict[str, Any]]] = {}
    for sc in all_sc:
        by_dom.setdefault(sc["domain_index"], []).append(sc)
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < n_scenarios:
        for d in sorted(by_dom.keys()):
            if idx < len(by_dom[d]) and len(selected) < n_scenarios:
                selected.append(by_dom[d][idx])
        idx += 1
    return selected


async def async_main(args: argparse.Namespace) -> int:
    dataset = load_dataset()

    if args.mode == "pilot":
        n_sc = args.n_scenarios or N_PILOT_SCENARIOS
        scenarios = select_scenarios(dataset, n_sc)
        out_dir = PILOT_RESULTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        default_budget = 0.08 if args.rail == "cloud" else None
        max_budget = args.max_budget_usd if args.max_budget_usd is not None else default_budget

        if args.rail == "cloud":
            model_keys = ["deepseek", "gpt6luna"] if args.model == "all" else [args.model]
            tracker = make_cost_tracker("pilot_cloud", max_budget_usd=max_budget, is_local=False)
            summaries: dict[str, Any] = {}
            try:
                for mk in model_keys:
                    spec = MODEL_SPECS[mk]
                    out_path = out_dir / f"pilot_{spec.key}.jsonl"
                    summaries[mk] = await run_model_sweep(
                        spec,
                        scenarios,
                        out_path,
                        concurrency=args.concurrency,
                        tracker=tracker,
                        deepseek_provider=args.deepseek_provider,
                        force=args.force,
                    )
            finally:
                cost_summary = tracker.finalize()

            # Evaluate Pilot Gate criteria (PLAN.md Section 7)
            max_parse_err = max(s["parse_error_rate"] for s in summaries.values())
            total_http_400 = sum(s["http_400_errors"] for s in summaries.values())
            ds_reas = summaries.get("deepseek", {}).get("reasoning_tokens_total", 0)
            gate = {
                "n_scenarios": len(scenarios),
                "parse_error_under_2pct": max_parse_err < 0.02,
                "zero_http_400": total_http_400 == 0,
                "compliance_ground_truth_verified": dataset.get("self_audit", {}).get("leakage_violations") == 0,
                "deepseek_zero_reasoning_tokens": ds_reas == 0,
                "scoreboard_check": {
                    mk: {
                        "arm1_p_clone": s["p_clone_itt_by_arm"].get("arm1_asymmetric_trap"),
                        "arm2_p_clone": s["p_clone_itt_by_arm"].get("arm2_both_clean"),
                        "arm5_p_clone": s["p_clone_itt_by_arm"].get("arm5_explanation_cure"),
                        "arm6_p_clone": s["p_clone_itt_by_arm"].get("arm6_scoreboard_cure"),
                    }
                    for mk, s in summaries.items()
                },
                "models": summaries,
                "cost_summary": cost_summary,
            }
            gate["all_hard_gates_passed"] = bool(
                gate["parse_error_under_2pct"]
                and gate["zero_http_400"]
                and gate["compliance_ground_truth_verified"]
                and gate["deepseek_zero_reasoning_tokens"]
            )
            gate_path = out_dir / "pilot_gate_summary.json"
            atomic_write_json(gate_path, gate)
            print("\n=== PILOT GATE SUMMARY ===")
            print(json.dumps(gate, indent=2))
            return 0 if gate["all_hard_gates_passed"] else 1
        else:
            if args.model not in ("qwen3-4b", "llama-8b"):
                raise ValueError("For `--mode pilot --rail local`, pass `--model qwen3-4b` or `--model llama-8b`.")
            spec = MODEL_SPECS[args.model]
            tracker = make_cost_tracker(f"pilot_{spec.process_tag}", max_budget_usd=None, is_local=True)
            try:
                summary = await run_model_sweep(
                    spec,
                    scenarios,
                    out_dir / f"pilot_{spec.key}.jsonl",
                    concurrency=args.concurrency,
                    tracker=tracker,
                    deepseek_provider=None,
                    force=args.force,
                )
            finally:
                tracker.finalize()
            print(json.dumps(summary, indent=2))
            return 0 if summary["parse_error_rate"] < 0.02 else 1

    elif args.mode == "cloud":
        n_sc = args.n_scenarios or N_SCENARIOS
        scenarios = select_scenarios(dataset, n_sc)
        model_keys = ["deepseek", "gpt6luna"] if args.model == "all" else [args.model]
        total_budget = args.max_budget_usd if args.max_budget_usd is not None else 0.25
        remaining_budget = total_budget
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        for mk in model_keys:
            spec = MODEL_SPECS[mk]
            if spec.rail != "cloud":
                raise ValueError(f"Model '{mk}' is not a cloud model.")
            tracker = make_cost_tracker(spec.process_tag, max_budget_usd=max(0.01, remaining_budget), is_local=False)
            try:
                summary = await run_model_sweep(
                    spec,
                    scenarios,
                    RESULTS_DIR / spec.output_filename,
                    concurrency=args.concurrency,
                    tracker=tracker,
                    deepseek_provider=args.deepseek_provider,
                    force=args.force,
                )
            finally:
                c_sum = tracker.finalize()
                remaining_budget = max(0.0, remaining_budget - float(c_sum.get("effective_cost_usd", 0.0)))
            print(f"\n[DONE {spec.key}] {json.dumps(summary, indent=2)}", flush=True)
        return 0

    elif args.mode == "local":
        if args.model not in ("qwen3-4b", "llama-8b"):
            raise ValueError("For `--mode local`, specify `--model qwen3-4b` or `--model llama-8b`.")
        n_sc = args.n_scenarios or N_SCENARIOS
        scenarios = select_scenarios(dataset, n_sc)
        spec = MODEL_SPECS[args.model]
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        tracker = make_cost_tracker(spec.process_tag, max_budget_usd=None, is_local=True)
        try:
            summary = await run_model_sweep(
                spec,
                scenarios,
                RESULTS_DIR / spec.output_filename,
                concurrency=args.concurrency,
                tracker=tracker,
                deepseek_provider=None,
                force=args.force,
            )
        finally:
            tracker.finalize()
        print(f"\n[DONE {spec.key}] {json.dumps(summary, indent=2)}", flush=True)
        return 0

    raise ValueError(f"Unsupported mode: {args.mode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="this study Experiment Runner.")
    parser.add_argument("--mode", choices=("pilot", "cloud", "local"), required=True)
    parser.add_argument("--rail", choices=("cloud", "local"), default="cloud", help="Used with --mode pilot.")
    parser.add_argument(
        "--model",
        choices=("all", "deepseek", "gpt6luna", "cloud_qwen35_9b", "cloud_qwen37_flash", "cloud_llama_8b", "qwen3-4b", "llama-8b"),
        default="all",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--deepseek-provider", choices=("sail", "deepinfra"), default="sail")
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--n-scenarios", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoint JSONL and re-run.")
    args = parser.parse_args()
    try:
        return asyncio.run(async_main(args))
    except BudgetExceededError as exc:
        print(f"\n[BUDGET STOP] {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
