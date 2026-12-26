"""Aggregate v1 & v2 stage JSON reports into a comprehensive 4-condition ablation report (Markdown + JSON)."""
from __future__ import annotations

import json
from pathlib import Path

ART_DIR = Path(r"C:\Users\matsu\.gemini\antigravity\scratch\lfm25-2d-loop-moe\artifacts")


def load_json(name: str):
    p = ART_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt_acc(task_dict, key):
    if not task_dict or key not in task_dict:
        return "—"
    return f"{task_dict[key]['acc']*100:.1f}%"


def fmt_metric(task_dict, key, field):
    if not task_dict or key not in task_dict:
        return "—"
    v = task_dict[key].get(field)
    return "—" if v is None else f"{v}"


def main():
    s0 = load_json("stage0_report.json")
    base = load_json("baseline_report.json")
    s1a = load_json("stage1a_report.json")
    v1_s1b = load_json("stage1b_report.json")
    v1_s2 = load_json("stage2_report.json")
    v2_s1b = load_json("v2_stage1b_report.json")
    v2_s2 = load_json("v2_stage2_k2_report.json") or load_json("v2_stage2_report.json")
    v2_s2_k3 = load_json("v2_stage2_report.json")

    c1 = base["tasks"] if base else {}
    v2_c2 = v2_s1b["eval_normal"]["tasks"] if v2_s1b and "eval_normal" in v2_s1b else {}
    v2_c3 = v2_s1b["eval_zero_ablation"]["tasks"] if v2_s1b and "eval_zero_ablation" in v2_s1b else {}
    v2_c4 = v2_s2["eval_stage2_dynamic"]["tasks"] if v2_s2 and "eval_stage2_dynamic" in v2_s2 else {}

    v1_c2 = v1_s1b["eval_normal"]["tasks"] if v1_s1b and "eval_normal" in v1_s1b else {}
    v1_c3 = v1_s1b["eval_zero_ablation"]["tasks"] if v1_s1b and "eval_zero_ablation" in v1_s1b else {}
    v1_c4 = v1_s2["eval_stage2_dynamic"]["tasks"] if v1_s2 and "eval_stage2_dynamic" in v1_s2 else {}

    tasks = ["synth_chain_id", "synth_chain_ood", "synth_var_id", "synth_var_ood", "gsm8k", "math500", "bbh", "hellaswag"]

    lines = [
        "# LFM2.5-8B-A1B-Base 2軸ループMoE（交互型ハイブリッド）最終実験レポート",
        "",
        "## 1. v2 最終 4 条件アブレーション比較（正答率）",
        "",
        "| Task | 1. Baseline (1-pass) | 2. v2 Stage 1-B (固定2軸) | 3. v2 Stage 1-B (ゼロ置換) | 4. v2 Stage 2 (2D動的停止) | v2 vs Baseline | ゼロ置換 Drop |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tasks:
        b_s, c2_s, c3_s, c4_s = fmt_acc(c1, t), fmt_acc(v2_c2, t), fmt_acc(v2_c3, t), fmt_acc(v2_c4, t)
        delta_b = f"{(v2_c2[t]['acc'] - c1[t]['acc'])*100:+.1f} pt" if (t in v2_c2 and t in c1) else "—"
        drop_z = f"{(v2_c3[t]['acc'] - v2_c2[t]['acc'])*100:+.1f} pt" if (t in v2_c3 and t in v2_c2) else "—"
        lines.append(f"| `{t}` | {b_s} | **{c2_s}** | {c3_s} | **{c4_s}** | {delta_b} | {drop_z} |")

    lines += [
        "",
        "## 2. v2 Stage 2（2D動的停止）の計算コスト・ルーティング詳細",
        "",
        "| Task | Acc | Avg `T_vec` | Avg `K` | Avg Memo Tok | Overlap `k0 vs k1` | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tasks:
        if t in v2_c4:
            lines.append(
                f"| `{t}` | {fmt_acc(v2_c4, t)} | {fmt_metric(v2_c4, t, 'avg_T_vec')} | "
                f"{fmt_metric(v2_c4, t, 'avg_K')} | {fmt_metric(v2_c4, t, 'avg_memo_tokens')} | "
                f"{fmt_metric(v2_c4, t, 'overlap_k0_k1')} | {fmt_metric(v2_c4, t, 'avg_latency_ms')} |"
            )

    lines += [
        "",
        "## 3. v1（SharedExpertなし・140 step）vs v2（LoopSharedExpert増設・KLキャッシュ・260 step）比較",
        "",
        "| Task | 1. Baseline | v1 Stage 1-B | v1 Stage 2 | v2 Stage 1-B | v2 Stage 2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for t in tasks:
        lines.append(f"| `{t}` | {fmt_acc(c1, t)} | {fmt_acc(v1_c2, t)} | {fmt_acc(v1_c4, t)} | **{fmt_acc(v2_c2, t)}** | **{fmt_acc(v2_c4, t)}** |")

    out_md = ART_DIR / "v2_final_ablation_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json = ART_DIR / "v2_final_ablation_report.json"
    out_json.write_text(
        json.dumps(
            {
                "stage0": s0,
                "baseline": base,
                "v1_stage1a": s1a,
                "v1_stage1b": v1_s1b,
                "v1_stage2": v1_s2,
                "v2_stage1b": v2_s1b,
                "v2_stage2": v2_s2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out_md} and {out_json}")


if __name__ == "__main__":
    main()
