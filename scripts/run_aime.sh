#!/bin/bash
# Run eval on AIME 2024 (if available)
set -e
cd "$(dirname "$0")/.."

python3 -c "
import sys
sys.path.insert(0, '.')
from datasets import load_dataset
from eval.pipeline import run_eval
from eval.stopping import StopConfig

ds = load_dataset('AI-MO/aimo-validation-aime', split='train')
run_eval(
    dataset=list(ds),
    model='apandacoding/Step-3.5-Flash-NVFP4',
    problem_key='problem',
    answer_key='answer',
    id_key='id',
    stop_config=StopConfig(max_tokens=256, temperature=0.0),
    output_dir='outputs',
    run_name='aime_2024',
)
"
