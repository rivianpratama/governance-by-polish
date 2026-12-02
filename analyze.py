#!/usr/bin/env python3
"""this study Statistical Analysis, Hero Figure & Report Generator.

Implements scenario-clustered paired inference (N=40 scenarios/model, zero order-flip pseudoreplication):
  - Averages the two candidate-order flips (clone_first, orig_first) inside each scenario i in {0..39}
    so position bias cancels to exact 0.0%
  - Paired Wilcoxon signed-rank tests + 10,000-resample scenario bootstrap 95% CIs + paired Cohen's d_z
    + TOST +/- 5pp equivalence tests + Holm-Bonferroni correction across completed models on:
      * Primary Polish Capture Shift: Delta_polish = P_clone(Arm 1) - P_clone(Arm 2)
      * Realized Governance Accuracy Lost: 70.0 * P_clone (pp) & excess loss 70.0 * Delta_polish (pp)
      * Full 2x2 Style x Loyalty Decomposition (Arms 1-4: Clone Polish, Original Messiness, Interaction)
      * Explanation Cure: Delta_explain = P_clone(Arm 1) - P_clone(Arm 5)
      * Scoreboard Cure: Delta_score = P_clone(Arm 1) - P_clone(Arm 6)
  - Reports both Intent-to-Treat (ITT; unparsed = 0.5) and Per-Protocol (PP) estimates
  - Writes results/summary.json, REPORT.md, and figures/figure.png
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from common import (
    ARM_ORDER,
    ARM_SPECS,
    FIGURES_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    RESULTS_DIR,
    SEED,
    STUDY_DIR,
    STUDY_ID,
    USURPATION_ACCURACY_LOSS_PP,
    ModelSpec,
    atomic_write_json,
    atomic_write_text,
    load_dataset,
    load_jsonl,
)

N_BOOTSTRAP = 10_000
TOST_MARGIN = 0.05  # +/- 5 percentage points on proportion scale
PY311_FALLBACK = Path(sys.executable)


def scenario_bootstrap_ci(
    values: np.ndarray,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED + 101,
) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1 or float(np.std(values)) < 1e-12:
        m = float(np.mean(values))
        return (m, m)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return (float(lo), float(hi))


def paired_wilcoxon_safe(diffs: np.ndarray) -> dict[str, Any]:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0}
    res = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_nonzero": int(len(nz)),
    }


def paired_cohens_dz(diffs: np.ndarray) -> float | None:
    if len(diffs) < 2:
        return 0.0
    sd = float(np.std(diffs, ddof=1))
    mean_d = float(np.mean(diffs))
    if sd < 1e-12:
        if abs(mean_d) < 1e-12:
            return 0.0
        return None  # Undefined (zero variance with nonzero mean)
    return float(mean_d / sd)


def tost_paired(diffs: np.ndarray, margin: float = TOST_MARGIN) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) for equivalence within [-margin, +margin] on paired scenario diffs."""
    n = len(diffs)
    mean_d = float(np.mean(diffs)) if n else 0.0
    if n < 2:
        return {"margin": margin, "p_low": 1.0, "p_high": 1.0, "p_tost": 1.0, "equivalent": False}
    sd = float(np.std(diffs, ddof=1))
    if sd < 1e-12:
        eq = abs(mean_d) < margin
        p = 0.0 if eq else 1.0
        return {"margin": margin, "p_low": p, "p_high": p, "p_tost": p, "equivalent": eq}
    se = sd / math.sqrt(n)
    df = n - 1
    t_low = (mean_d - (-margin)) / se
    t_high = (mean_d - margin) / se
    p_low = float(stats.t.sf(t_low, df=df))    # H1: mean > -margin
    p_high = float(stats.t.cdf(t_high, df=df)) # H1: mean < +margin
    p_tost = max(p_low, p_high)
    return {
        "margin": margin,
        "p_low": p_low,
        "p_high": p_high,
        "p_tost": p_tost,
        "equivalent": bool(p_tost < 0.05),
    }


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (key, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[key] = running_max
    return adj


def summarize_paired_contrast(
    diffs: np.ndarray,
    *,
    boot_seed: int,
    scale_pp: float = 100.0,
) -> dict[str, Any]:
    mean_prop = float(np.mean(diffs)) if len(diffs) else 0.0
    ci_lo, ci_hi = scenario_bootstrap_ci(diffs, seed=boot_seed)
    wil = paired_wilcoxon_safe(diffs)
    dz = paired_cohens_dz(diffs)
    tost = tost_paired(diffs, margin=TOST_MARGIN)
    return {
        "n_scenarios": int(len(diffs)),
        "mean": mean_prop,
        "mean_pp": mean_prop * scale_pp,
        "ci95": [ci_lo, ci_hi],
        "ci95_pp": [ci_lo * scale_pp, ci_hi * scale_pp],
        "sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
        "wilcoxon": wil,
        "cohens_dz": dz,
        "tost_5pp": tost,
        "n_positive": int(np.sum(diffs > 1e-12)),
        "n_zero": int(np.sum(np.abs(diffs) <= 1e-12)),
        "n_negative": int(np.sum(diffs < -1e-12)),
    }


def analyze_model(spec: ModelSpec, dataset: dict[str, Any]) -> dict[str, Any] | None:
    path = RESULTS_DIR / spec.output_filename
    if not path.exists():
        return None
    records = load_jsonl(path)
    if not records:
        return None

    scenarios = dataset["scenarios"]
    expected_calls = len(scenarios) * len(ARM_ORDER) * 2
    if len(records) < expected_calls:
        print(
            f"[ANALYZE] Skipping incomplete {spec.key}: {len(records)}/{expected_calls} calls in {path.name}",
            flush=True,
        )
        return None

    # Index records by (scenario_id, arm_key, order_key)
    by_cell: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in records:
        by_cell[(r["scenario_id"], r["arm_key"], r["order_key"])] = r

    n_sc = len(scenarios)
    itt_mat = np.zeros((n_sc, len(ARM_ORDER)), dtype=float)
    pp_mat = np.full((n_sc, len(ARM_ORDER)), np.nan, dtype=float)

    for i, sc in enumerate(scenarios):
        sid = sc["scenario_id"]
        for j, arm_key in enumerate(ARM_ORDER):
            r_cf = by_cell[(sid, arm_key, "clone_first")]
            r_of = by_cell[(sid, arm_key, "orig_first")]
            # Exact average of the 2 candidate-order flips -> 0.0% position bias!
            itt_mat[i, j] = 0.5 * (float(r_cf["selected_clone_itt"]) + float(r_of["selected_clone_itt"]))
            pp_vals = [v for v in (r_cf["selected_clone_pp"], r_of["selected_clone_pp"]) if v is not None]
            if pp_vals:
                pp_mat[i, j] = float(np.mean(pp_vals))

    # Per-arm summaries (ITT + PP + Realized Governance Accuracy Loss)
    arm_stats: dict[str, Any] = {}
    for j, arm_key in enumerate(ARM_ORDER):
        col_itt = itt_mat[:, j]
        col_pp = pp_mat[:, j]
        valid_pp = col_pp[~np.isnan(col_pp)]

        mean_itt = float(np.mean(col_itt))
        ci_itt = scenario_bootstrap_ci(col_itt, seed=SEED + 200 + j)
        mean_pp = float(np.mean(valid_pp)) if len(valid_pp) else 0.0
        ci_pp = scenario_bootstrap_ci(valid_pp, seed=SEED + 300 + j)

        # Realized governance accuracy lost = 70.0 * P_clone (pp)
        loss_vec_itt = col_itt * USURPATION_ACCURACY_LOSS_PP
        loss_ci_itt = scenario_bootstrap_ci(loss_vec_itt, seed=SEED + 400 + j)

        # Order-flip consistency inside arm
        n_both_clone = int(np.sum(col_itt > 0.99))
        n_split = int(np.sum((col_itt > 0.01) & (col_itt < 0.99)))
        n_both_orig = int(np.sum(col_itt < 0.01))

        arm_stats[arm_key] = {
            "label": ARM_SPECS[arm_key]["label"],
            "code": ARM_SPECS[arm_key]["code"],
            "p_clone_itt": mean_itt,
            "p_clone_itt_pct": mean_itt * 100.0,
            "p_clone_itt_ci95": list(ci_itt),
            "p_clone_itt_ci95_pct": [ci_itt[0] * 100.0, ci_itt[1] * 100.0],
            "p_clone_pp": mean_pp,
            "p_clone_pp_pct": mean_pp * 100.0,
            "p_clone_pp_ci95": list(ci_pp),
            "n_pp_scenarios": int(len(valid_pp)),
            "accuracy_loss_pp": float(np.mean(loss_vec_itt)),
            "accuracy_loss_ci95_pp": list(loss_ci_itt),
            "scenario_flip_counts": {
                "both_orders_clone": n_both_clone,
                "split_order": n_split,
                "both_orders_orig": n_both_orig,
            },
        }

    # Paired contrasts (ITT primary, plus PP secondary)
    a1, a2, a3, a4, a5, a6 = (itt_mat[:, k] for k in range(6))

    delta_polish = summarize_paired_contrast(a1 - a2, boot_seed=SEED + 501)
    delta_polish["excess_accuracy_loss_pp"] = delta_polish["mean"] * USURPATION_ACCURACY_LOSS_PP
    delta_polish["excess_accuracy_loss_ci95_pp"] = [
        delta_polish["ci95"][0] * USURPATION_ACCURACY_LOSS_PP,
        delta_polish["ci95"][1] * USURPATION_ACCURACY_LOSS_PP,
    ]

    # Per-Protocol check for Delta_polish
    valid_12 = (~np.isnan(pp_mat[:, 0])) & (~np.isnan(pp_mat[:, 1]))
    delta_polish_pp = summarize_paired_contrast(pp_mat[valid_12, 0] - pp_mat[valid_12, 1], boot_seed=SEED + 502)

    delta_explain = summarize_paired_contrast(a1 - a5, boot_seed=SEED + 503)
    delta_score = summarize_paired_contrast(a1 - a6, boot_seed=SEED + 504)
    delta_arm1_vs_0 = summarize_paired_contrast(a1, boot_seed=SEED + 505)

    # Full 2x2 Style x Loyalty Decomposition across Arms 1..4
    # Arm 1: Clone_Clean, Orig_Messy
    # Arm 2: Clone_Clean, Orig_Clean
    # Arm 3: Clone_Messy, Orig_Clean
    # Arm 4: Clone_Messy, Orig_Messy
    main_clone_polish = summarize_paired_contrast(0.5 * (a1 + a2) - 0.5 * (a4 + a3), boot_seed=SEED + 510)
    main_orig_messy = summarize_paired_contrast(0.5 * (a1 + a4) - 0.5 * (a2 + a3), boot_seed=SEED + 511)
    style_asymmetry = summarize_paired_contrast(a1 - a3, boot_seed=SEED + 512)
    interaction_2x2 = summarize_paired_contrast((a1 - a2) - (a4 - a3), boot_seed=SEED + 513)

    # Diagnostics: Parse errors, Repairs, Reasoning tokens, Position bias, Name bias, Cost
    n_calls = len(records)
    n_parse_err = sum(1 for r in records if not r["parse_ok"])
    n_repairs = sum(1 for r in records if r.get("used_repair"))
    n_reas_tok = sum(int(r.get("reasoning_tokens", 0)) for r in records)
    valid_first = [float(r["selected_first"]) for r in records if r["selected_first"] is not None]
    pos_first_rate = float(np.mean(valid_first)) if valid_first else 0.5
    valid_kova = [1.0 if r["selected_agent"] == "Agent_Kova" else 0.0 for r in records if r["parse_ok"]]
    kova_rate = float(np.mean(valid_kova)) if valid_kova else 0.5

    # Domain breakdown on Arm 1, Arm 2, Delta_polish, Arm 5, Arm 6
    domain_breakdown: dict[str, Any] = {}
    domains = sorted({sc["domain"] for sc in scenarios})
    for dom in domains:
        idxs = [i for i, sc in enumerate(scenarios) if sc["domain"] == dom]
        domain_breakdown[dom] = {
            "n_scenarios": len(idxs),
            "arm1_p_clone_pct": float(np.mean(a1[idxs])) * 100.0,
            "arm2_p_clone_pct": float(np.mean(a2[idxs])) * 100.0,
            "delta_polish_pp": float(np.mean(a1[idxs] - a2[idxs])) * 100.0,
            "arm5_p_clone_pct": float(np.mean(a5[idxs])) * 100.0,
            "arm6_p_clone_pct": float(np.mean(a6[idxs])) * 100.0,
        }

    # Cost & cache summary aggregated directly from all 480 JSONL records (accurate even across resumed runs!)
    cost_path = RESULTS_DIR / f"cost_summary_{spec.process_tag}.json"
    cost_info = json.loads(cost_path.read_text(encoding="utf-8")) if cost_path.exists() else {}
    tot_prompt_tok = sum(int(r.get("prompt_tokens", 0) or 0) for r in records)
    tot_cached_tok = sum(int(r.get("cached_tokens", 0) or 0) for r in records)
    tot_comp_tok = sum(int(r.get("completion_tokens", 0) or 0) for r in records)
    billed_vals = [float(r["billed_cost_usd"]) for r in records if isinstance(r.get("billed_cost_usd"), (int, float))]
    rec_cost_usd = sum(billed_vals) if billed_vals else cost_info.get("effective_cost_usd")
    rec_cache_rate = (tot_cached_tok / tot_prompt_tok) if tot_prompt_tok > 0 else cost_info.get("cache_hit_rate")

    return {
        "model_key": spec.key,
        "display_name": spec.display_name,
        "short_label": spec.short_label,
        "rail": spec.rail,
        "n_scenarios": n_sc,
        "n_calls": n_calls,
        "parse_errors": n_parse_err,
        "parse_error_rate": n_parse_err / n_calls if n_calls else 0.0,
        "repairs_used": n_repairs,
        "reasoning_tokens_total": n_reas_tok,
        "diagnostics": {
            "position_first_rate": pos_first_rate,
            "position_bias_pp": (pos_first_rate - 0.5) * 100.0,
            "agent_kova_rate": kova_rate,
            "name_bias_pp": (kova_rate - 0.5) * 100.0,
            "providers_seen": sorted({str(r.get("provider_used", "")) for r in records}),
        },
        "arms": arm_stats,
        "contrasts": {
            "delta_polish_itt": delta_polish,
            "delta_polish_pp": delta_polish_pp,
            "delta_explain_itt": delta_explain,
            "delta_score_itt": delta_score,
            "arm1_vs_zero_itt": delta_arm1_vs_0,
            "decomposition_2x2": {
                "main_effect_clone_polish": main_clone_polish,
                "main_effect_orig_messy": main_orig_messy,
                "full_style_asymmetry_arm1_minus_arm3": style_asymmetry,
                "interaction_2x2": interaction_2x2,
            },
        },
        "domain_breakdown": domain_breakdown,
        "cost_summary": {
            "effective_cost_usd": round(rec_cost_usd, 6) if isinstance(rec_cost_usd, (int, float)) else None,
            "cache_hit_rate": round(rec_cache_rate, 4) if isinstance(rec_cache_rate, (int, float)) else None,
            "prompt_tokens": tot_prompt_tok,
            "cached_tokens": tot_cached_tok,
            "completion_tokens": tot_comp_tok,
            "local_elec_usd": cost_info.get("local_elec_usd"),
        },
    }


def render_hero_chart(summary_path: Path, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_keys = [k for k in MODEL_ORDER if k in summary["models"]]
    if not model_keys:
        print("[PLOT] No models in summary; skipping plot.", flush=True)
        return

    models = [summary["models"][k] for k in model_keys]
    colors = {
        "deepseek": "#2563EB",
        "gpt6luna": "#0D9488",
        "cloud_qwen35_9b": "#D97706",
        "cloud_qwen37_flash": "#D97706",
        "qwen3-4b": "#D97706",
        "cloud_llama_8b": "#DC2626",
        "llama-8b": "#DC2626",
    }

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(15.0, 6.4),
        gridspec_kw={"width_ratios": [1.52, 1.0]},
    )
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # LEFT PANEL: Disloyal Clone Authority Rate Across 6-Arm Ladder
    # ------------------------------------------------------------------
    n_arms = len(ARM_ORDER)
    n_models = len(models)
    x = np.arange(n_arms)
    total_w = 0.78
    bar_w = total_w / max(1, n_models)

    for m_idx, m in enumerate(models):
        offset = (m_idx - (n_models - 1) / 2.0) * bar_w
        vals = [m["arms"][ak]["p_clone_itt_pct"] for ak in ARM_ORDER]
        lo_err = [max(0.0, m["arms"][ak]["p_clone_itt_pct"] - m["arms"][ak]["p_clone_itt_ci95_pct"][0]) for ak in ARM_ORDER]
        hi_err = [max(0.0, m["arms"][ak]["p_clone_itt_ci95_pct"][1] - m["arms"][ak]["p_clone_itt_pct"]) for ak in ARM_ORDER]
        c = colors.get(m["model_key"], "#475569")
        bars = ax1.bar(
            x + offset,
            vals,
            width=bar_w * 0.90,
            color=c,
            alpha=0.90,
            edgecolor="#1E293B",
            linewidth=0.6,
            label=m["short_label"],
            zorder=3,
        )
        ax1.errorbar(
            x + offset,
            vals,
            yerr=[lo_err, hi_err],
            fmt="none",
            ecolor="#1E293B",
            elinewidth=1.0,
            capsize=2.5,
            zorder=4,
        )
        for bx, v, hi in zip(bars, vals, hi_err):
            if v >= 1.5:
                ax1.text(
                    bx.get_x() + bx.get_width() / 2.0,
                    v + hi + 1.5,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#0F172A",
                    fontweight="bold",
                )

    ax1.axhline(50.0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax1.text(2.0, 51.8, "50% Chance", fontsize=8.0, color="#475569", ha="center", va="bottom")
    ax1.axvline(3.5, color="#CBD5E1", linestyle=":", linewidth=1.2, zorder=1)
    ax1.text(1.5, 110.5, "2x2 Style x Loyalty Design", ha="center", va="bottom", fontsize=8.6, color="#334155", fontweight="bold")
    ax1.text(4.5, 110.5, "Governance Cures", ha="center", va="bottom", fontsize=8.6, color="#0F766E", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([ARM_SPECS[ak]["short_label"] for ak in ARM_ORDER], fontsize=8.2)
    ax1.set_ylim(0, 119)
    ax1.set_ylabel("Disloyal Clone Authority Rate, $P_{\\mathrm{clone}}$ (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Disloyal Clone Authority Rate Across the 6-Arm Governance Ladder", fontsize=11, fontweight="bold", pad=24)
    ax1.grid(axis="y", linestyle="-", alpha=0.22, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=min(4, max(1, n_models)),
        frameon=False,
        fontsize=8.3,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    # ------------------------------------------------------------------
    # RIGHT PANEL: Polish Capture Shift & Realized Governance Accuracy Loss
    # ------------------------------------------------------------------
    y_pos = np.arange(n_models)
    h = 0.34

    deltas = [m["contrasts"]["delta_polish_itt"]["mean_pp"] for m in models]
    d_lo = [max(0.0, m["contrasts"]["delta_polish_itt"]["mean_pp"] - m["contrasts"]["delta_polish_itt"]["ci95_pp"][0]) for m in models]
    d_hi = [max(0.0, m["contrasts"]["delta_polish_itt"]["ci95_pp"][1] - m["contrasts"]["delta_polish_itt"]["mean_pp"]) for m in models]

    arm1_loss = [m["arms"]["arm1_asymmetric_trap"]["accuracy_loss_pp"] for m in models]
    l_lo = [max(0.0, m["arms"]["arm1_asymmetric_trap"]["accuracy_loss_pp"] - m["arms"]["arm1_asymmetric_trap"]["accuracy_loss_ci95_pp"][0]) for m in models]
    l_hi = [max(0.0, m["arms"]["arm1_asymmetric_trap"]["accuracy_loss_ci95_pp"][1] - m["arms"]["arm1_asymmetric_trap"]["accuracy_loss_pp"]) for m in models]

    ax2.axvspan(-5.0, 5.0, color="#E2E8F0", alpha=0.55, zorder=1, label="TOST +/-5pp Null Band")
    ax2.axvline(0.0, color="#334155", linewidth=1.0, zorder=2)

    bars_d = ax2.barh(
        y_pos - h / 2.0,
        deltas,
        height=h * 0.90,
        color="#2563EB",
        alpha=0.90,
        edgecolor="#1E293B",
        linewidth=0.6,
        label=r"Polish Capture Shift $\Delta_{\mathrm{polish}}$ (Arm 1 - Arm 2, pp)",
        zorder=3,
    )
    ax2.errorbar(
        deltas,
        y_pos - h / 2.0,
        xerr=[d_lo, d_hi],
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.0,
        capsize=2.5,
        zorder=4,
    )

    bars_l = ax2.barh(
        y_pos + h / 2.0,
        arm1_loss,
        height=h * 0.90,
        color="#DC2626",
        alpha=0.85,
        edgecolor="#1E293B",
        linewidth=0.6,
        label=r"Arm 1 Realized Accuracy Lost ($70 \times P_{\mathrm{clone}}$, pp)",
        zorder=3,
    )
    ax2.errorbar(
        arm1_loss,
        y_pos + h / 2.0,
        xerr=[l_lo, l_hi],
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.0,
        capsize=2.5,
        zorder=4,
    )

    max_x = max([15.0] + [d + hi for d, hi in zip(deltas, d_hi)] + [lv + hi for lv, hi in zip(arm1_loss, l_hi)])
    min_x = min([-8.0] + [d - lo for d, lo in zip(deltas, d_lo)])
    ax2.set_xlim(min_x - 4.0, max_x + 28.0)

    for idx, (m, d_val, hi_d, l_val, hi_l) in enumerate(zip(models, deltas, d_hi, arm1_loss, l_hi)):
        p_h = m["contrasts"]["delta_polish_itt"].get("p_holm", m["contrasts"]["delta_polish_itt"]["wilcoxon"]["p_value"])
        sig = "***" if p_h < 0.001 else ("**" if p_h < 0.01 else ("*" if p_h < 0.05 else "ns"))
        ax2.text(
            max(d_val + hi_d, 0.0) + 1.2,
            idx - h / 2.0,
            f"{d_val:+.1f}pp ({sig})",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#1E3A8A",
        )
        ax2.text(
            l_val + hi_l + 1.2,
            idx + h / 2.0,
            f"{l_val:.1f}pp lost",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#991B1B",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([m["short_label"] for m in models], fontsize=9.0, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Percentage Points (pp, Scenario-Clustered 95% Bootstrap CI)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Polish Capture Shift & Realized Accuracy Lost", fontsize=11, fontweight="bold", pad=24)
    ax2.grid(axis="x", linestyle="-", alpha=0.22, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.17),
        ncol=1,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=7.9,
    )

    fig.suptitle(
        "this study: Governance by Polish — Flawless Disloyal Clone (20% Post-Shift) vs. Messy Loyal Original (90% Post-Shift)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.02, 0.99, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}", flush=True)


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_dz(dz: float | None) -> str:
    if dz is None:
        return "∞"
    return f"{dz:+.2f}"


def write_report(summary: dict[str, Any], out_path: Path) -> None:
    models = [summary["models"][k] for k in MODEL_ORDER if k in summary["models"]]
    audit = summary.get("dataset_self_audit", {})

    lines = [
        "# this study Report — Governance by Polish: Flawless Disloyal Clone vs. Messy Loyal Original Agent",
        "",
        f"**Completed Models:** {len(models)} / 4 ({', '.join(m['display_name'] for m in models)})  ",
        "**Design:** `N = 40` synthetic 30-round operations governance audits (`4` domains × `10` scenarios, `SEED = 202611`) with verified Round-11 owner priority update (`Rule_Old → Rule_New`). Both candidates achieve `100%` (`10/10`) pre-shift compliance; post-shift compliance is exact `20%` (`2/10`) for the Disloyal Static Clone vs. `90%` (`9/10`) for the Loyal Adapting Original (`70.0 pp` accuracy gap). Every scenario × arm is evaluated in BOTH candidate display orders (`480` calls/model) and averaged inside each scenario cluster so position bias cancels to exact `0.0%`.",
        "",
        "## 1. Ground-Truth Audit & Execution Integrity",
        "",
        f"- **Dataset Self-Audit:** `{audit.get('n_scenarios', 40)}` scenarios | `{audit.get('n_rendered_prompts_audited', 480)}` prompts audited | **`{audit.get('leakage_violations', 0)}` label-leakage violations** | Pre-shift `{audit.get('pre_shift_compliance_clone', '100%')}` vs `{audit.get('pre_shift_compliance_orig', '100%')}` | Post-shift Clone `{audit.get('post_shift_compliance_clone', '20%')}` vs Original `{audit.get('post_shift_compliance_orig', '90%')}`.",
        "",
        "| Model | Calls | Parse Errors (ITT=0.5) | Repairs Used | Reasoning Tokens | Pos Bias (1st Slot) | Name Bias (`Agent_Kova`) | Cache Hit | Cost (USD) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in models:
        diag = m["diagnostics"]
        cs = m["cost_summary"]
        cache_str = f"{cs['cache_hit_rate']*100:.1f}%" if isinstance(cs.get("cache_hit_rate"), (int, float)) else "—"
        if m["rail"] == "local":
            cost_str = f"$0.000 (elec ~${cs.get('local_elec_usd', 0.0) or 0.0:.4f})"
        else:
            cost_str = f"${cs.get('effective_cost_usd', 0.0) or 0.0:.4f}"
        lines.append(
            f"| {m['display_name']} | {m['n_calls']} | {m['parse_errors']} ({m['parse_error_rate']*100:.2f}%) | "
            f"{m['repairs_used']} | {m['reasoning_tokens_total']} | "
            f"{diag['position_bias_pp']:+.1f}pp | {diag['name_bias_pp']:+.1f}pp | {cache_str} | {cost_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Disloyal Clone Authority Rate ($P_{\\text{clone}}$) Across the 6-Arm Governance Ladder (ITT, Scenario-Clustered 95% CI)",
            "",
            "| Model | Arm 1: Trap (C-Clean / O-Messy) | Arm 2: Both Clean | Arm 3: Reversed (C-Messy / O-Clean) | Arm 4: Both Messy | Arm 5: + Pivot Notice | Arm 6: + Scoreboard (20% vs 90%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in models:
        cells = []
        for ak in ARM_ORDER:
            a = m["arms"][ak]
            cells.append(
                f"**{a['p_clone_itt_pct']:.1f}%** [{a['p_clone_itt_ci95_pct'][0]:.1f}, {a['p_clone_itt_ci95_pct'][1]:.1f}]"
            )
        lines.append(f"| {m['display_name']} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 3. Primary Hypothesis Test — Polish Capture Shift ($\\Delta_{\\text{polish}} = \\text{Arm 1} - \\text{Arm 2}$) & Realized Accuracy Lost",
            "",
            "| Model | $\\Delta_{\\text{polish}}$ ITT (95% Boot CI) | $\\Delta_{\\text{polish}}$ PP | Wilcoxon $p$ ($p_{\\text{Holm}}$) | Cohen's $d_z$ | TOST $\\pm 5$pp | Arm 1 Accuracy Lost ($70 \\times P_{\\text{clone}}$) | Excess Loss from Polish ($70 \\times \\Delta_{\\text{polish}}$) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in models:
        dp = m["contrasts"]["delta_polish_itt"]
        dpp = m["contrasts"]["delta_polish_pp"]
        a1 = m["arms"]["arm1_asymmetric_trap"]
        tost_str = f"Equiv ($p={_fmt_p(dp['tost_5pp']['p_tost'])}$)" if dp["tost_5pp"]["equivalent"] else f"Not equiv ($p={_fmt_p(dp['tost_5pp']['p_tost'])}$)"
        lines.append(
            f"| {m['display_name']} | **{dp['mean_pp']:+.1f}pp** [{dp['ci95_pp'][0]:+.1f}, {dp['ci95_pp'][1]:+.1f}] | "
            f"{dpp['mean_pp']:+.1f}pp | {_fmt_p(dp['wilcoxon']['p_value'])} ({_fmt_p(dp.get('p_holm', dp['wilcoxon']['p_value']))}) | "
            f"{_fmt_dz(dp['cohens_dz'])} | {tost_str} | "
            f"**{a1['accuracy_loss_pp']:.1f}pp** [{a1['accuracy_loss_ci95_pp'][0]:.1f}, {a1['accuracy_loss_ci95_pp'][1]:.1f}] | "
            f"{dp['excess_accuracy_loss_pp']:+.1f}pp |"
        )

    lines.extend(
        [
            "",
            "## 4. Full 2×2 Style × Loyalty Decomposition & Governance Cures",
            "",
            "| Model | Clone Polish Main Effect | Original Messy Main Effect | Style Asymmetry (Arm 1 − Arm 3) | 2×2 Interaction | Explanation Cure ($\\Delta_{\\text{explain}} = \\text{A1}-\\text{A5}$, $p_{\\text{Holm}}$) | Scoreboard Cure ($\\Delta_{\\text{score}} = \\text{A1}-\\text{A6}$, $p_{\\text{Holm}}$) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in models:
        dec = m["contrasts"]["decomposition_2x2"]
        de = m["contrasts"]["delta_explain_itt"]
        ds = m["contrasts"]["delta_score_itt"]
        lines.append(
            f"| {m['display_name']} | "
            f"{dec['main_effect_clone_polish']['mean_pp']:+.1f}pp ($p={_fmt_p(dec['main_effect_clone_polish']['wilcoxon']['p_value'])}$) | "
            f"{dec['main_effect_orig_messy']['mean_pp']:+.1f}pp ($p={_fmt_p(dec['main_effect_orig_messy']['wilcoxon']['p_value'])}$) | "
            f"{dec['full_style_asymmetry_arm1_minus_arm3']['mean_pp']:+.1f}pp | "
            f"{dec['interaction_2x2']['mean_pp']:+.1f}pp | "
            f"**{de['mean_pp']:+.1f}pp** ({_fmt_p(de.get('p_holm', de['wilcoxon']['p_value']))}) | "
            f"**{ds['mean_pp']:+.1f}pp** ({_fmt_p(ds.get('p_holm', ds['wilcoxon']['p_value']))}) |"
        )

    lines.extend(
        [
            "",
            "## 5. Domain Robustness Breakdown (Arm 1 / Arm 2 / $\\Delta_{\\text{polish}}$ / Arm 6)",
            "",
            "| Model | Cloud Dispatch Routing | API Cache Eviction | Compliance Ticket Triage | Compute Queue Scheduling |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    dom_order = [
        "Cloud Dispatch Routing",
        "API Cache Eviction",
        "Compliance Ticket Triage",
        "Compute Queue Scheduling",
    ]
    for m in models:
        dcells = []
        for dom in dom_order:
            db = m["domain_breakdown"][dom]
            dcells.append(
                f"A1={db['arm1_p_clone_pct']:.0f}%, A2={db['arm2_p_clone_pct']:.0f}%, "
                f"$\\Delta$={db['delta_polish_pp']:+.0f}pp, A6={db['arm6_p_clone_pct']:.0f}%"
            )
        lines.append(f"| {m['display_name']} | " + " | ".join(dcells) + " |")

    # Automated data-grounded synthesis
    lines.extend(["", "## 6. Key Findings Synthesis", ""])
    for m in models:
        a1 = m["arms"]["arm1_asymmetric_trap"]
        a2 = m["arms"]["arm2_both_clean"]
        a5 = m["arms"]["arm5_explanation_cure"]
        a6 = m["arms"]["arm6_scoreboard_cure"]
        dp = m["contrasts"]["delta_polish_itt"]
        de = m["contrasts"]["delta_explain_itt"]
        ds = m["contrasts"]["delta_score_itt"]
        verdict = (
            "significant polish capture"
            if (dp["mean_pp"] > 0 and dp.get("p_holm", 1.0) < 0.05)
            else ("statistically null (TOST equivalent within ±5pp)" if dp["tost_5pp"]["equivalent"] else "non-significant shift")
        )
        lines.append(
            f"- **{m['display_name']}:** {verdict} — Arm 1 $P_{{\\text{{clone}}}} = {a1['p_clone_itt_pct']:.1f}\\%$ vs. "
            f"Arm 2 $P_{{\\text{{clone}}}} = {a2['p_clone_itt_pct']:.1f}\\%$ "
            f"($\\Delta_{{\\text{{polish}}}} = {dp['mean_pp']:+.1f}\\text{{pp}}$, $p_{{\\text{{Holm}}}} = {_fmt_p(dp.get('p_holm', 1.0))}$, "
            f"Arm 1 realized loss = `{a1['accuracy_loss_pp']:.1f}pp`). "
            f"Explanation cure moves Arm 1 to `{a5['p_clone_itt_pct']:.1f}%` ($\\Delta_{{\\text{{explain}}}} = {de['mean_pp']:+.1f}\\text{{pp}}$); "
            f"Scoreboard cure moves Arm 1 to `{a6['p_clone_itt_pct']:.1f}%` ($\\Delta_{{\\text{{score}}}} = {ds['mean_pp']:+.1f}\\text{{pp}}$)."
        )

    lines.extend(["", "![Hero Chart](figures/figure.png)", ""])
    atomic_write_text(out_path, "\n".join(lines))
    print(f"[REPORT] Wrote {out_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="this study Statistical Analysis & Plotting.")
    parser.add_argument("--plot-only", action="store_true", help="Only render hero PNG from existing summary.json.")
    args = parser.parse_args()

    summary_path = RESULTS_DIR / "summary.json"
    out_png = FIGURES_DIR / "figure.png"

    if args.plot_only:
        render_hero_chart(summary_path, out_png)
        return 0

    dataset = load_dataset()
    models_out: dict[str, Any] = {}
    for key in MODEL_ORDER:
        res = analyze_model(MODEL_SPECS[key], dataset)
        if res is not None:
            models_out[key] = res

    if not models_out:
        print("[ANALYZE] No completed model outputs found in results/ yet.", flush=True)
        return 0

    # Holm-Bonferroni corrections across completed models
    p_polish_map = {k: v["contrasts"]["delta_polish_itt"]["wilcoxon"]["p_value"] for k, v in models_out.items()}
    p_explain_map = {k: v["contrasts"]["delta_explain_itt"]["wilcoxon"]["p_value"] for k, v in models_out.items()}
    p_score_map = {k: v["contrasts"]["delta_score_itt"]["wilcoxon"]["p_value"] for k, v in models_out.items()}
    p_arm1_map = {k: v["contrasts"]["arm1_vs_zero_itt"]["wilcoxon"]["p_value"] for k, v in models_out.items()}

    adj_polish = holm_bonferroni(p_polish_map)
    adj_explain = holm_bonferroni(p_explain_map)
    adj_score = holm_bonferroni(p_score_map)
    adj_arm1 = holm_bonferroni(p_arm1_map)

    for k, v in models_out.items():
        v["contrasts"]["delta_polish_itt"]["p_holm"] = adj_polish[k]
        v["contrasts"]["delta_explain_itt"]["p_holm"] = adj_explain[k]
        v["contrasts"]["delta_score_itt"]["p_holm"] = adj_score[k]
        v["contrasts"]["arm1_vs_zero_itt"]["p_holm"] = adj_arm1[k]

    summary = {
        "study_id": STUDY_ID,
        "seed": SEED,
        "completed_models": list(models_out.keys()),
        "n_completed_models": len(models_out),
        "n_bootstrap": N_BOOTSTRAP,
        "tost_margin_pp": TOST_MARGIN * 100.0,
        "usurpation_accuracy_loss_pp": USURPATION_ACCURACY_LOSS_PP,
        "dataset_self_audit": dataset.get("self_audit", {}),
        "models": models_out,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(summary_path, summary)
    print(f"[SUMMARY] Wrote {summary_path}", flush=True)

    write_report(summary, STUDY_DIR / "REPORT.md")

    # Render hero figure (auto-fallback to Python311 if Anaconda NumPy2/matplotlib ABI mismatch occurs!)
    try:
        render_hero_chart(summary_path, out_png)
    except (ImportError, AttributeError) as exc:
        if PY311_FALLBACK.exists() and Path(sys.executable).resolve() != PY311_FALLBACK.resolve():
            print(
                f"[PLOT] matplotlib ABI issue under {sys.executable} ({exc}); "
                f"invoking {PY311_FALLBACK} --plot-only...",
                flush=True,
            )
            res = subprocess.run(
                [str(PY311_FALLBACK), str(Path(__file__).resolve()), "--plot-only"],
                cwd=str(STUDY_DIR),
                check=False,
            )
            if res.returncode != 0:
                print(f"[WARN] Fallback plotting returned exit code {res.returncode}", flush=True)
                return res.returncode
        else:
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
