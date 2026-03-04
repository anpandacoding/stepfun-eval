#!/bin/bash
# Launch vLLM server for Step-3.5-Flash-NVFP4
python3 -m vllm.entrypoints.openai.api_server \
    --model apandacoding/Step-3.5-Flash-NVFP4 \
    --quantization modelopt \
    --tensor-parallel-size 2 \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 16384
