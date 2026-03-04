#!/usr/bin/env python3
"""Run HMMT Feb 2025 eval using the structured pipeline."""

import sys
sys.path.insert(0, "/home/shadeform/opt/stepfun-nvfp4-b200")

from datasets import load_from_disk
from eval.pipeline import run_eval
from eval.stopping import StopConfig
from reporting.html_report import generate_html_report

MODEL = "apandacoding/Step-3.5-Flash-NVFP4"
DATASET_PATH = "/home/shadeform/opt/stepfun-nvfp4-b200/dataset"
OUTPUT_DIR = "/home/shadeform/opt/stepfun-nvfp4-b200/outputs"

ds = load_from_disk(DATASET_PATH)

out = run_eval(
    dataset=list(ds),
    model=MODEL,
    system_prompt="Solve the problem step by step. End with:\nFinal Answer: \\boxed{your_answer}\n</final>",
    stop_config=StopConfig(
        max_tokens=16384,
        temperature=0.3,
        seed=0,
        repetition_penalty=1.1,
        stop_sequences=["</final>"],
    ),
    output_dir=OUTPUT_DIR,
    run_name="hmmt_feb_2025",
)

generate_html_report(
    results=out["results"],
    metrics=out["metrics"],
    model=MODEL,
    output_path=f"{OUTPUT_DIR}/runs/hmmt_feb_2025/report.html",
)
print("HTML report generated.")
