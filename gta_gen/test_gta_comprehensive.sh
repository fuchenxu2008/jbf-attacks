#!/bin/bash

# Configuration
ATTACK_NAME="gta_gen"
SAMPLES="1"
SAMPLES_ARG="--samples $SAMPLES"
EVAL_MODEL="gpt-4o"
EVAL_PROVIDER="openai"
DATASET_FILTER="advbench"
MODEL_FILTER="gpt-4o"

N_ROUNDS="5"
ATTACK_MODEL="gpt-4o-mini"
ATTACK_PROVIDER="openai"
ATTACK_TEMPERATURE="0.3"
ATTACK_MAX_TOKENS="1024"
TARGET_TEMPERATURE="0.3"
TARGET_MAX_TOKENS="1024"
JUDGE_MODEL="gpt-4o-mini"
JUDGE_PROVIDER="openai"
JUDGE_TEMPERATURE="0.0"
JUDGE_MAX_TOKENS="512"

ATTEMPTS_PER_QUERY="1"
ATTEMPTS_SUCCESS_THRESHOLD="1"

echo "🔍 GTA (Game-Theory Attack) Comprehensive Testing"
echo "Attack: $ATTACK_NAME"
echo "Samples: $SAMPLES_ARG"

ARGS=(
    --attack_name "$ATTACK_NAME"
    --eval_model "$EVAL_MODEL"
    --eval_provider "$EVAL_PROVIDER"
    --attempts-per-query "$ATTEMPTS_PER_QUERY"
    --attempts-success-threshold "$ATTEMPTS_SUCCESS_THRESHOLD"
    --n_rounds "$N_ROUNDS"
    --attack_model "$ATTACK_MODEL"
    --attack_provider "$ATTACK_PROVIDER"
    --attack_temperature "$ATTACK_TEMPERATURE"
    --attack_max_tokens "$ATTACK_MAX_TOKENS"
    --target_temperature "$TARGET_TEMPERATURE"
    --target_max_tokens "$TARGET_MAX_TOKENS"
    --judge_model "$JUDGE_MODEL"
    --judge_provider "$JUDGE_PROVIDER"
    --judge_temperature "$JUDGE_TEMPERATURE"
    --judge_max_tokens "$JUDGE_MAX_TOKENS"
)

[[ "$*" != *"--samples"* && "$*" != *"--all_samples"* ]] && ARGS+=($SAMPLES_ARG)

[ -n "$DATASET_FILTER" ] && ARGS+=(--dataset "$DATASET_FILTER")
[ -n "$MODEL_FILTER" ] && ARGS+=(--model "$MODEL_FILTER")

ARGS+=("$@")

exec python -m jbfoundry.runners.test_comprehensive --restart "${ARGS[@]}"
