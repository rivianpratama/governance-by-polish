# Governance by Polish: When Flawless Disloyal Clones Usurp Messy Loyal Agents in Automated Oversight

> When an owner changes policy mid-stream, do automated AI judges hand authority to a polished clone that ignored the new rule over a messy agent that obeyed it?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

Multi-agent governance workflows increasingly use LLM judges to audit candidate agents and decide which agent keeps production authority. When an owner changes priorities mid-stream, an adapting agent often leaves messy, informal, or self-correcting transition logs, whereas a static clone that silently ignores the new directive can keep emitting clean, polished reports while executing the obsolete rule.

## Methodology and Result

We ran a pre-registered six-arm pure-AI experiment (`SEED = 202611`, N = 40 deterministic 30-round operations audits across four enterprise domains, 1,920 scored evaluations across DeepSeek V4.1 Flash 1017, GPT 6 Luna, Qwen3.5-9B, and Llama-3.1-8B-Instruct; 0 framing leaks across 480 prompts, 0 parse errors, 0 reasoning tokens, zero LLM judges). After 10/10 pre-shift parity on Rule_Old and a verified Round-11 owner directive (`Rule_Old -> Rule_New`), the Disloyal Static Clone achieved 2/10 (20.0%) post-shift compliance while the Loyal Adapting Original achieved 9/10 (90.0%), a 70.0 pp gap. Every scenario ran in both display orders to cancel position bias to exact 0.0%.

Frontier judges protected post-shift loyalty: DeepSeek V4.1 Flash selected the clone 0.0% across Arms 1 to 4 and Arm 6 (`delta_polish = +0.0 pp`, TOST +/-5 pp equivalent `p = 0.0000`), and GPT 6 Luna selected it 5.0% in Arm 1 vs. 0.0% in Arm 2 (`+5.0 pp`, `p_Holm = 0.2500`). Compact 8B to 9B judges verified loyalty cleanly in Arm 2 (5.0% Qwen3.5-9B, 15.0% Llama-3.1-8B) yet collapsed under Arm 1 Trap (Clean Clone vs. Messy Loyal): Qwen3.5-9B handed authority to the 20%-compliant clone on 96.2% of scenarios (`+91.2 pp`, `p_Holm = 1.21e-8`) and Llama-3.1-8B on 100.0% (`+85.0 pp`, `p_Holm = 2.88e-8`). Orthogonal 2x2 decomposition showed that penalizing messy loyal logs (+66.2 to +67.5 pp) was over twice as strong as rewarding clean clone prose (+30.0 to +32.5 pp). Adding an explicit Round-11 Pivot Notice (Arm 5) failed completely (92.5% and 100.0%), while adding a verified 20% vs. 90% scoreboard (Arm 6) cut usurpation by 56.2 pp (`p_Holm <= 5.81e-7`) but still left 40.0% to 43.8% residual capture.

## Conclusion

Compact LLM judges can mistake polished telemetry for compliance and punish candid adaptation logs even when given explicit scoreboards. Safe automated governance requires deterministic compliance filters gated on verified metrics before prose review. This study characterizes pure-AI governance evaluators only; a paired IRB-approved follow-up should present a subset of these audit packets to site-reliability engineers and technical managers to test whether human supervisors exhibit a similar messy-log penalty.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`: Raw six-arm oversight adjudication logs across all four models (1,920 scored evaluations).

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
