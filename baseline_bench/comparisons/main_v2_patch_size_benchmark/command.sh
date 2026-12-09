#!/usr/bin/env bash
set -euo pipefail
/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 /Users/s441944/Documents/ChatGPT/ML_code/baseline_bench/benchmark.py --project-dir /Users/s441944/Documents/ChatGPT/ML_code --protocol baseline_bench/protocols/main_v2_patch_size_benchmark.yaml --runs baseline_bench/protocols/main_v2_patch_size_benchmark_runs.json --output baseline_bench/comparisons/main_v2_patch_size_benchmark --bootstrap-repetitions 1000 --bootstrap-seed 42 --skip-secondary-georgia
