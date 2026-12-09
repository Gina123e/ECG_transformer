#!/usr/bin/env bash
set -euo pipefail
/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 /Users/s441944/Documents/ChatGPT/ML_code/baseline_bench/benchmark.py --project-dir /Users/s441944/Documents/ChatGPT/ML_code --protocol baseline_bench/protocols/matched_main_v2_trainloss_best.yaml --runs baseline_bench/protocols/matched_main_v2_trainloss_best.available_runs.json --output baseline_bench/comparisons/matched_main_v2_trainloss_best/interim_v2_resnet --bootstrap-repetitions 1000 --skip-secondary-georgia --allow-incomplete
