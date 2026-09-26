#!/usr/bin/env bash
set -Eeuo pipefail

# Local dispatcher for the curated DiffGRM ablations and two TIGER transfers.
DATASET="${1:-}"
METHOD="${2:-}"
SEED="${SEED:-2024}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_PREFIX="${RUN_PREFIX:-core}"
DRY_RUN="${DRY_RUN:-0}"
if [[ -n "${GPU:-}" ]]; then export CUDA_VISIBLE_DEVICES="${GPU}"; fi

case "${DATASET}" in
  beauty|sports|toys) CONFIG="${CONFIG:-configs/diffgrm_${DATASET}_repro.yaml}" ;;
  *) echo "Usage: bash scripts/run_core_method.sh {beauty|sports|toys} METHOD" >&2; exit 2 ;;
esac

DATASET_ARGS=()
if [[ "${DATASET}" == "sports" ]]; then
  DATASET_ARGS+=(--lr=0.0075 --encoder_lr=0.0075 --decoder_lr=0.0075
    --label_smoothing=0.20 --warmup_steps=10000
    --diffgrm_multiview_reduction=view_mean
    --tiger_expanded_multiview_reduction=view_mean)
fi
COMMON_ARGS=(--config-file="${CONFIG}" --rand_seed="${SEED}"
  --run_id="${RUN_PREFIX}_${DATASET}_${METHOD}" --save_per_sample_eval=true
  "${DATASET_ARGS[@]}")
MODEL=""
EXTRA_ARGS=()

case "${METHOD}" in
  # TIGER baseline and the two requested migration controls.
  tiger_standard)
    MODEL=TIGER
    EXTRA_ARGS=(--tiger_loss_weighting=none --tiger_msp_stats=true
      --tiger_msp_stats_interval=1)
    ;;
  tiger_fourview_repeat)
    MODEL=TIGER
    EXTRA_ARGS=(--tiger_loss_weighting=full_repeat_expanded
      --tiger_expanded_multiview_reduction=view_mean)
    ;;
  tiger_causal_mask_equal4)
    MODEL=TIGER
    EXTRA_ARGS=(--tiger_loss_weighting=random_causal_mask3_plus_ar_expanded
      --tiger_expanded_multiview_reduction=view_mean)
    ;;

  # DiffGRM training controls.
  diff_guided)
    MODEL=DIFF_GRM
    EXTRA_ARGS=(--masking_strategy=guided --guided_steps=auto
      --guided_select=least --guided_conf_metric=msp
      --guided_refresh_each_step=false --diffgrm_guided_position_weighting=nested
      --diffgrm_multiview_reduction=view_mean)
    ;;
  diff_msp_single)
    MODEL=DIFF_GRM
    EXTRA_ARGS=(--masking_strategy=msp_single --guided_conf_metric=msp
      --ddm_mask_ratio_min=0.0 --ddm_mask_ratio_max=1.0)
    ;;
  diff_ddm_random)
    MODEL=DIFF_GRM
    EXTRA_ARGS=(--masking_strategy=ddm_random --ddm_mask_ratio_min=0.0
      --ddm_mask_ratio_max=1.0)
    ;;
  diff_ddm_random4)
    MODEL=DIFF_GRM
    EXTRA_ARGS=(--masking_strategy=ddm_random --ddm_mask_ratio_min=0.0
      --ddm_mask_ratio_max=1.0 --ddm_random_views=4)
    ;;
  diff_random_nested)
    MODEL=DIFF_GRM
    EXTRA_ARGS=(--masking_strategy=random_nested --random_nested_steps=4
      --random_nested_seed="${SEED}" --diffgrm_multiview_reduction=view_mean)
    ;;
  diff_ddm_random4_repeated)
    MODEL=DIFF_GRM
    EXTRA_ARGS=(--masking_strategy=ddm_random_repeated --ddm_mask_ratio_min=0.0
      --ddm_mask_ratio_max=1.0 --ddm_random_views=4)
    ;;
  diff_ddm_fixed_count4)
    MODEL=DIFF_GRM
    EXTRA_ARGS=(--masking_strategy=ddm_fixed_count --ddm_fixed_counts='[1,2,3,4]'
      --ddm_random_views=4)
    ;;
  diff_fixed_ltr)
    MODEL=DIFF_GRM
    EXTRA_ARGS=(--masking_strategy=guided --guided_steps=auto
      --guided_select=least --guided_conf_metric=msp
      --guided_refresh_each_step=false --diffgrm_guided_position_weighting=nested
      --diffgrm_multiview_reduction=view_mean
      --beam_search_modes='["fixed_ltr"]' --val_metric=weighted_score_fixed_ltr)
    ;;
  diff_candidate_matched)
    MODEL=DIFF_GRM
    EXTRA_ARGS=(--masking_strategy=guided --guided_steps=auto
      --guided_select=least --guided_conf_metric=msp
      --guided_refresh_each_step=false --diffgrm_guided_position_weighting=nested
      --diffgrm_multiview_reduction=view_mean --beam_search_modes='["confidence"]'
      --vectorized_beam_search='{"top_k_final":10,"neg_inf_fp32":-1000000000.0,"neg_inf_fp16":-65504.0,"dedup_strategy":"simple","val":{"beam_act":16,"beam_max":16,"branch_size":16},"test":{"beam_act":128,"beam_max":128,"branch_size":128},"beam_act":16,"beam_max":16}'
      --decode_budget_protocol=candidate_count_nearest_integer
      --decode_budget_reference_tiger_val_beam=32
      --decode_budget_reference_tiger_test_beam=256)
    ;;
  *) echo "Unknown METHOD=${METHOD}; see README.md." >&2; exit 2 ;;
esac

COMMAND=("${PYTHON_BIN}" -u main.py --model="${MODEL}" "${COMMON_ARGS[@]}" "${EXTRA_ARGS[@]}")
printf '%s\n' "[CORE] dataset=${DATASET} method=${METHOD} model=${MODEL} seed=${SEED}"
printf '[CORE] command:'; printf ' %q' "${COMMAND[@]}"; printf '\n'
if [[ "${DRY_RUN}" == "1" ]]; then exit 0; fi
exec "${COMMAND[@]}"
