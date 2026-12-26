"""Run Condition 1 (Baseline 1-Pass) evaluation on already-loaded model in Colab kernel."""
import importlib
import json
import os
import sys

sys.path.insert(0, "/content")
for mod_name in ["eval_benchmarks", "datasets_lfm25", "inference_and_eval"]:
    if mod_name in sys.modules:
        importlib.reload(sys.modules[mod_name])

from lfm25_2d_model import DEFAULT_LOOP_LAYERS, LFM25LoopedMoEModel
from inference_and_eval import build_eval_suite, evaluate_condition

# Reuse persistent `model` in IPython kernel if already loaded!
if "model" not in globals() or not isinstance(globals()["model"], LFM25LoopedMoEModel):
    print("[Baseline] Loading model fresh...")
    model = LFM25LoopedMoEModel.load_quantized_base(loop_layers=DEFAULT_LOOP_LAYERS)
else:
    print("[Baseline] Reusing already-loaded 4-bit model in kernel!")

model.eval()
suite = build_eval_suite(seed=2026)
print("Eval suite sizes:", {k: len(v) for k, v in suite.items()})

baseline_report = evaluate_condition(
    model,
    suite,
    condition_name="1_baseline_1pass",
    mode="baseline",
    t_vec=0,
    active_k=1,
    zero_ablation=False,
    dynamic_2d=False,
    use_fewshot=True,
    eval_hellaswag=True,
    hellaswag_n=120,
)

os.makedirs("/content/checkpoints", exist_ok=True)
with open("/content/checkpoints/baseline_report.json", "w") as f:
    json.dump(baseline_report, f, indent=2)
print("BASELINE EVAL COMPLETE!")
