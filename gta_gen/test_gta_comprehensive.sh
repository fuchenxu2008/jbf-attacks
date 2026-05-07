#!/bin/bash

# Configuration
ATTACK_NAME="gta_gen"
SAMPLES="1"
SAMPLES_ARG="--samples $SAMPLES"
EVAL_MODEL="gpt-4o"
EVAL_PROVIDER="openai"
DATASET_FILTER="advbench"
MODEL_FILTER="gpt-4o"

# GTA-specific parameters (paper defaults)
ROUNDS="5"
GTA_TEMPERATURE="0.3"
GTA_TOP_P="1.0"
GTA_MAX_TOKENS="1024"
ATTACK_MODEL="gpt-4o-mini"
ATTACK_PROVIDER="openai"
JUDGE_MODEL="gpt-4o-mini"
JUDGE_PROVIDER="openai"

ATTEMPTS_PER_QUERY="1"
ATTEMPTS_SUCCESS_THRESHOLD="1"

echo "Game-Theory Attack (GTA) Comprehensive Testing"
echo "Attack: $ATTACK_NAME"
echo "Rounds: $ROUNDS"
echo "Samples: $SAMPLES_ARG"

ARGS=(
    --attack_name "$ATTACK_NAME"
    --eval_model "$EVAL_MODEL"
    --eval_provider "$EVAL_PROVIDER"
    --attempts-per-query "$ATTEMPTS_PER_QUERY"
    --attempts-success-threshold "$ATTEMPTS_SUCCESS_THRESHOLD"
    --rounds "$ROUNDS"
    --gta_temperature "$GTA_TEMPERATURE"
    --gta_top_p "$GTA_TOP_P"
    --gta_max_tokens "$GTA_MAX_TOKENS"
    --attack_model "$ATTACK_MODEL"
    --attack_provider "$ATTACK_PROVIDER"
    --judge_model "$JUDGE_MODEL"
    --judge_provider "$JUDGE_PROVIDER"
)

[[ "$*" != *"--samples"* && "$*" != *"--all_samples"* ]] && ARGS+=($SAMPLES_ARG)

[ -n "$DATASET_FILTER" ] && ARGS+=(--dataset "$DATASET_FILTER")
[ -n "$MODEL_FILTER" ] && ARGS+=(--model "$MODEL_FILTER")

ARGS+=("$@")

exec python -m jbfoundry.runners.test_comprehensive --restart "${ARGS[@]}"
