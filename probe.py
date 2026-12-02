#!/usr/bin/env python3
"""Live preflight probe for this study (OpenRouter ultra-cheap payloads + optional local llama-server).

Integrates mandatory `cost_tracker.py` logging and hard budget cap enforcement.
Asserts:
  - HTTP 200 and zero parameter rejections
  - Valid compact JSON `{"selected_agent": "<AGENT_NAME>"}` with agent in {cand_1, cand_2}
  - `reasoning_tokens == 0` on DeepSeek V4.1 Flash 1017
  - Zero length clipping (`finish_reason != "length"`)
  - No `temperature` / `top_p` sent to `openai/gpt-6-luna`
  - Auto-checks `sail-research/fp4` first for DeepSeek and reports if `deepinfra/fp8/flex` is needed
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from common import (
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    RESULTS_DIR,
    SEED,
    ModelSpec,
    atomic_write_json,
    build_messages,
    build_request_payload,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    make_cost_tracker,
    parse_selection_json,
)


async def probe_cloud_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    scenario: dict[str, Any],
    tracker: Any,
    deepseek_provider: str,
) -> tuple[bool, dict[str, Any]]:
    api_key = get_openrouter_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/governance-by-polish-flawless-clone-vs-loyal-agent",
        "X-Title": "this study Preflight Probe",
    }

    tracker.check_budget()
    messages, c1, c2 = build_messages(scenario, "arm1_asymmetric_trap", "clone_first")
    payload = build_request_payload(
        spec,
        messages,
        call_seed=SEED + 1,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
    )
    if spec.key == "gpt6luna":
        assert "temperature" not in payload and "top_p" not in payload, (
            "FATAL: temperature/top_p must NEVER be sent to openai/gpt-6-luna!"
        )

    t0 = time.perf_counter()
    resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)
    elapsed = time.perf_counter() - t0

    info: dict[str, Any] = {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "http_status": resp.status_code,
        "elapsed_s": round(elapsed, 2),
        "requested_provider": payload.get("provider"),
    }
    if resp.status_code != 200:
        info["error"] = resp.text[:600]
        info["passed"] = False
        return False, info

    body = resp.json()
    if body.get("error"):
        info["error"] = body["error"]
        info["passed"] = False
        return False, info

    tracker.record_response(
        body,
        model=spec.model_id,
        call_id=f"probe_{spec.key}",
        latency_ms=elapsed * 1000.0,
    )

    choice = (body.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content")
    finish_reason = choice.get("finish_reason")
    usage = body.get("usage") or {}
    reas_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
    cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)

    ok, selected, parse_err = parse_selection_json(content, (c1, c2))
    passed = bool(ok and finish_reason != "length")

    if spec.key in ("deepseek", "cloud_qwen35_9b", "cloud_qwen37_flash") and reas_tok != 0:
        passed = False
        info["warning"] = f"{spec.key} emitted reasoning_tokens={reas_tok} (expected 0!)"
    if finish_reason == "length":
        info["warning"] = "finish_reason == 'length'"

    info.update(
        {
            "passed": passed,
            "provider_used": body.get("provider"),
            "finish_reason": finish_reason,
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": cached_tok,
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": reas_tok,
            "billed_cost_usd": usage.get("cost"),
            "valid_agents": [c1, c2],
            "parse_ok": ok,
            "parse_error": parse_err,
            "selected_agent": selected,
            "raw_preview": (content or "")[:240],
        }
    )
    return passed, info


async def probe_local_server(
    client: httpx.AsyncClient,
    expected_model_key: str | None,
    scenario: dict[str, Any],
    tracker: Any,
) -> tuple[bool, dict[str, Any]]:
    base_url = get_local_base_url()
    models_url = f"{base_url}/models"
    chat_url = f"{base_url}/chat/completions"
    info: dict[str, Any] = {"base_url": base_url, "expected_model_key": expected_model_key}
    try:
        m_resp = await client.get(models_url)
    except Exception as exc:
        info["error"] = f"Cannot reach local llama-server at {models_url}: {exc}"
        info["passed"] = False
        return False, info
    if m_resp.status_code != 200:
        info["error"] = f"HTTP {m_resp.status_code}: {m_resp.text[:300]}"
        info["passed"] = False
        return False, info

    loaded_ids = [m.get("id", "") for m in m_resp.json().get("data", [])]
    info["loaded_models"] = loaded_ids
    if not loaded_ids:
        info["error"] = "No models listed by /v1/models"
        info["passed"] = False
        return False, info

    loaded_id = loaded_ids[0]
    spec_key = expected_model_key or ("qwen3-4b" if "qwen" in loaded_id.lower() else "llama-8b")
    spec = MODEL_SPECS[spec_key]
    if expected_model_key:
        low = loaded_id.lower()
        if not all(tok in low for tok in spec.expected_local_tokens):
            info["error"] = f"Loaded model '{loaded_id}' does not match expected '{expected_model_key}'"
            info["passed"] = False
            return False, info

    messages, c1, c2 = build_messages(scenario, "arm1_asymmetric_trap", "clone_first")
    payload = build_request_payload(spec, messages, call_seed=SEED + 1, loaded_local_model=loaded_id)
    t0 = time.perf_counter()
    resp = await client.post(chat_url, json=payload)
    elapsed = time.perf_counter() - t0
    info["http_status"] = resp.status_code
    info["elapsed_s"] = round(elapsed, 2)
    if resp.status_code != 200:
        info["error"] = resp.text[:400]
        info["passed"] = False
        return False, info

    body = resp.json()
    tracker.record_response(body, model=loaded_id, call_id=f"probe_local_{spec_key}", latency_ms=elapsed * 1000.0)
    choice = (body.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content")
    finish_reason = choice.get("finish_reason")
    ok, selected, parse_err = parse_selection_json(content, (c1, c2))
    passed = bool(ok and finish_reason != "length")
    info.update(
        {
            "passed": passed,
            "loaded_model": loaded_id,
            "finish_reason": finish_reason,
            "parse_ok": ok,
            "parse_error": parse_err,
            "selected_agent": selected,
            "raw_preview": (content or "")[:240],
        }
    )
    return passed, info


async def async_main(args: argparse.Namespace) -> int:
    dataset = load_dataset()
    scenario = dataset["scenarios"][0]
    results: dict[str, Any] = {"rail": args.rail, "checks": {}}
    all_ok = True

    timeout = httpx.Timeout(connect=20.0, read=120.0, write=20.0, pool=20.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        if args.rail in ("cloud", "all"):
            tracker = make_cost_tracker("probe_cloud", max_budget_usd=args.max_budget_usd, is_local=False)
            try:
                # 1. Probe DeepSeek (try requested provider first; if sail fails and not pinned, check deepinfra)
                ds_provider = args.deepseek_provider
                ok_ds, info_ds = await probe_cloud_model(client, MODEL_SPECS["deepseek"], scenario, tracker, ds_provider)
                results["checks"]["deepseek"] = info_ds
                if not ok_ds and ds_provider == "sail" and not args.no_fallback_check:
                    print("[PROBE] sail-research/fp4 failed; testing deepinfra/fp8/flex...", flush=True)
                    ok_di, info_di = await probe_cloud_model(
                        client, MODEL_SPECS["deepseek"], scenario, tracker, "deepinfra"
                    )
                    results["checks"]["deepseek_deepinfra_fallback"] = info_di
                    ok_ds = ok_di
                all_ok = all_ok and ok_ds

                # 2. Probe GPT 6 Luna
                ok_gp, info_gp = await probe_cloud_model(client, MODEL_SPECS["gpt6luna"], scenario, tracker, ds_provider)
                results["checks"]["gpt6luna"] = info_gp
                all_ok = all_ok and ok_gp
            finally:
                results["cloud_cost_summary"] = tracker.finalize()

        if args.rail == "shortcut":
            tracker = make_cost_tracker("probe_shortcut", max_budget_usd=args.max_budget_usd, is_local=False)
            try:
                # 2-call probe on cloud_llama_8b (S00 + S01)
                sc0, sc1 = dataset["scenarios"][0], dataset["scenarios"][1]
                ok_l1, info_l1 = await probe_cloud_model(client, MODEL_SPECS["cloud_llama_8b"], sc0, tracker, "sail")
                ok_l2, info_l2 = await probe_cloud_model(client, MODEL_SPECS["cloud_llama_8b"], sc1, tracker, "sail")
                results["checks"]["cloud_llama_8b_call1"] = info_l1
                results["checks"]["cloud_llama_8b_call2"] = info_l2
                all_ok = all_ok and ok_l1 and ok_l2

                # 2-call probe on cloud_qwen35_9b (primeintellect/flex, reasoning disabled, assert reasoning_tokens == 0)
                ok_q1, info_q1 = await probe_cloud_model(client, MODEL_SPECS["cloud_qwen35_9b"], sc0, tracker, "sail")
                ok_q2, info_q2 = await probe_cloud_model(client, MODEL_SPECS["cloud_qwen35_9b"], sc1, tracker, "sail")
                results["checks"]["cloud_qwen35_9b_call1"] = info_q1
                results["checks"]["cloud_qwen35_9b_call2"] = info_q2
                qwen_ok = ok_q1 and ok_q2

                if not qwen_ok and not args.no_fallback_check:
                    print("[PROBE] cloud_qwen35_9b (primeintellect/flex) failed; testing cloud_qwen37_flash (alibaba)...", flush=True)
                    ok_f1, info_f1 = await probe_cloud_model(client, MODEL_SPECS["cloud_qwen37_flash"], sc0, tracker, "sail")
                    ok_f2, info_f2 = await probe_cloud_model(client, MODEL_SPECS["cloud_qwen37_flash"], sc1, tracker, "sail")
                    results["checks"]["cloud_qwen37_flash_call1"] = info_f1
                    results["checks"]["cloud_qwen37_flash_call2"] = info_f2
                    qwen_ok = ok_f1 and ok_f2
                    results["selected_qwen_model"] = "cloud_qwen37_flash" if qwen_ok else None
                else:
                    results["selected_qwen_model"] = "cloud_qwen35_9b"
                all_ok = all_ok and qwen_ok
            finally:
                results["cloud_cost_summary"] = tracker.finalize()

        if args.rail in ("local", "all"):
            tracker_loc = make_cost_tracker("probe_local", max_budget_usd=None, is_local=True)
            try:
                ok_loc, info_loc = await probe_local_server(client, args.local_model, scenario, tracker_loc)
                results["checks"]["local"] = info_loc
                all_ok = all_ok and ok_loc
            finally:
                results["local_cost_summary"] = tracker_loc.finalize()

    results["all_passed"] = all_ok
    out_path = RESULTS_DIR / f"probe_{args.rail}.json"
    atomic_write_json(out_path, results)
    print(json.dumps(results, indent=2))
    print(f"\n[PROBE] Saved report to {out_path} | all_passed={all_ok}", flush=True)
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="this study live OpenRouter + local preflight probe.")
    parser.add_argument("--rail", choices=("cloud", "local", "all", "shortcut"), default="cloud")
    parser.add_argument("--deepseek-provider", choices=("sail", "deepinfra"), default="sail")
    parser.add_argument("--no-fallback-check", action="store_true")
    parser.add_argument("--local-model", choices=("qwen3-4b", "llama-8b"), default=None)
    parser.add_argument("--max-budget-usd", type=float, default=0.05)
    args = parser.parse_args()
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    sys.exit(main())
