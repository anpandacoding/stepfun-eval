#!/bin/bash
# Run eval on any HF dataset
# Usage: ./scripts/run_hf_dataset.sh MathArena/hmmt_feb_2025
set -e

DATASET=${1:-"MathArena/hmmt_feb_2025"}
MODEL=${2:-"apandacoding/Step-3.5-Flash-NVFP4"}

cd "$(dirname "$0")/.."

python3 -c "
import sys
sys.path.insert(0, '.')
from datasets import load_dataset
from eval.pipeline import run_eval
from eval.stopping import StopConfig

ds = load_dataset('$DATASET', split='train')
run_eval(
    dataset=list(ds),
    model='$MODEL',
    stop_config=StopConfig(max_tokens=256, temperature=0.0),
    output_dir='outputs',
)
"
