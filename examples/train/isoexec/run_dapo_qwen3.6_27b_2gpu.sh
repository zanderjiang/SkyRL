set -ex
set -o pipefail

# Colocated DAPO training+generation for dense Qwen3.6-27B on DAPO with Megatron and IsoExec
# (https://github.com/zanderjiang/IsoExec): every step, the trainer's logprob of each trainable response
# token equals, bit for bit, the logprob vLLM sampled it with, and the step fails otherwise.
# Runs on 1 node of 2xB200s (180GB each), with the optimizer offloaded to host memory (~600GB).
#
# IsoExec runs from its own runtime, which pins this repository's dependencies:
#   make -C /path/to/IsoExec setup ISOEXEC_ROOT=/path/to/isoexec-runtime
#   bash examples/train/algorithms/dapo/prepare_dapo_data.sh
# Then launch (from the SkyRL repository root):
#   ISOEXEC_ROOT=/path/to/isoexec-runtime bash examples/train/isoexec/run_dapo_qwen3.6_27b_2gpu.sh
#
# Apart from `trainer.override_entrypoint` and `isoexec`, every setting is SkyRL's DAPO recipe as run
# without IsoExec. IsoExec runs the vLLM engine on Model Runner V2 with FULL_AND_PIECEWISE CUDA graphs
# captured without torch.compile.

: "${ISOEXEC_ROOT:?set ISOEXEC_ROOT to the IsoExec runtime created by make setup}"
MODEL_NAME="Qwen/Qwen3.6-27B"
DATA_DIR="${DATA_DIR:-$HOME/data/dapo}"
TRAIN_FILE="$DATA_DIR/dapo-math-17k-cleaned.parquet"
TEST_FILE="$DATA_DIR/aime-2024-cleaned.parquet"
NUM_NODES=1
NUM_GPUS_PER_NODE=2
# One engine with TP=2 holds the 27B weights (~27GB/GPU) with a 48GB KV cache per GPU.
NUM_INFERENCE_ENGINES=1
INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE=2
LOGGER="${LOGGER:-wandb}"

CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28
# use token mean loss reduction
LOSS_REDUCTION="token_mean"
# applies overlong filtering (but not soft overlong punishment)
APPLY_OVERLONG_FILTERING=true
# apply soft overlong punishment with custom trainer impl in main_dapo.py
OVERLONG_BUFFER_LEN=$((1024 * 4))
OVERLONG_BUFFER_PENALTY_FACTOR=1.0

# other DAPO parameters
USE_KL_LOSS=false
TEMPERATURE=1.0
TOP_P=1.0
EVAL_TOP_P=0.7
CLIP_RATIO_C=10.0
MAX_PROMPT_LENGTH=$((1024 * 2))
MAX_RESPONSE_LENGTH=$((1024 * 8))

# repro run parameters
TRAIN_BATCH_SIZE=32
MINI_BATCH_SIZE=32
N_SAMPLES_PER_PROMPT=8
EVAL_N_SAMPLES_PER_PROMPT=16
ENFORCE_EAGER=false # CUDA graphs on for throughput
LR=1e-6
MAX_TRAINING_STEPS="${MAX_TRAINING_STEPS:-50}"

# megatron config -- Qwen3.6-27B is a dense model, so no expert parallelism.
# TP=1, PP=1, CP=2 => DP=1: context parallelism splits each 10K-token sequence across both GPUs.
MEGATRON_TP=1
MEGATRON_PP=1
MEGATRON_CP=2
MEGATRON_EP=1
MEGATRON_ETP=1

# optimizer offload -- the fp32 Adam states of 27B parameters do not fit next to the weights and
# activations on 2 GPUs, so the optimizer steps on the CPU.
OPTIMIZER_OFFLOAD=true
OPTIMIZER_OFFLOAD_FRACTION=1.0

# TIS parameters
TIS_IMP_RATIO_CAP=2.0
TIS_TYPE=token

# Qwen3.6 flags
REMOVE_MICROBATCH_PADDING=true
# Continuous batching up to 256 sequences in 8K-token chunked-prefill steps over a fixed 48GB KV cache.
ENGINE_INIT_KWARGS='{"gdn_prefill_backend": "triton", "max_model_len": 10240, "max_num_seqs": 256, "kv_cache_memory_bytes": 51539607552, "enable_chunked_prefill": true}'
MAX_NUM_BATCHED_TOKENS=8192
DISTRIBUTED_EXECUTOR_BACKEND="mp"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
# IsoExec compiles its kernels on first use, which can exceed the default engine startup timeout.
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=1200

RUN_NAME="${RUN_NAME:-isoexec_dapo_qwen3_6_27b_2xb200_tp${MEGATRON_TP}_pp${MEGATRON_PP}_cp${MEGATRON_CP}}"

"$ISOEXEC_ROOT/venv/bin/python" -m examples.train.algorithms.dapo.main_dapo \
  trainer.override_entrypoint=isoexec.integrations.skyrl.entrypoint \
  isoexec='{"model_package": "isoexec.models.qwen3_5"}' \
  data.train_data="['$TRAIN_FILE']" \
  data.val_data="['$TEST_FILE']" \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.algorithm.policy_loss_type="dual_clip" \
  trainer.algorithm.overlong_buffer_len=$OVERLONG_BUFFER_LEN \
  trainer.algorithm.overlong_buffer_penalty_factor=$OVERLONG_BUFFER_PENALTY_FACTOR \
  trainer.algorithm.loss_reduction=$LOSS_REDUCTION \
  trainer.algorithm.grpo_norm_by_std=true \
  generator.inference_engine.enforce_eager=$ENFORCE_EAGER \
  generator.apply_overlong_filtering=$APPLY_OVERLONG_FILTERING \
  generator.sampling_params.temperature=$TEMPERATURE \
  generator.sampling_params.top_p=$TOP_P \
  generator.sampling_params.additional_kwargs='{"min_tokens": 1}' \
  generator.eval_sampling_params.top_p=$EVAL_TOP_P \
  generator.eval_sampling_params.temperature=$TEMPERATURE \
  generator.eval_sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  generator.eval_sampling_params.additional_kwargs='{"min_tokens": 1}' \
  trainer.algorithm.use_kl_loss=$USE_KL_LOSS \
  trainer.algorithm.clip_ratio_c=$CLIP_RATIO_C \
  trainer.policy.model.path="$MODEL_NAME" \
  trainer.policy.language_model_only=true \
  trainer.ref.language_model_only=true \
  trainer.placement.colocate_all=true \
  trainer.strategy=megatron \
  generator.inference_engine.distributed_executor_backend="$DISTRIBUTED_EXECUTOR_BACKEND" \
  generator.inference_engine.language_model_only=true \
  generator.inference_engine.enable_prefix_caching=false \
  generator.inference_engine.max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS \
  trainer.placement.policy_num_nodes=$NUM_NODES \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS_PER_NODE \
  trainer.placement.ref_num_gpus_per_node=$NUM_GPUS_PER_NODE \
  generator.inference_engine.engine_init_kwargs="$ENGINE_INIT_KWARGS" \
  generator.inference_engine.num_engines=$NUM_INFERENCE_ENGINES \
  generator.inference_engine.tensor_parallel_size=$INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE \
  trainer.policy.megatron_config.tensor_model_parallel_size=$MEGATRON_TP \
  trainer.policy.megatron_config.pipeline_model_parallel_size=$MEGATRON_PP \
  trainer.policy.megatron_config.context_parallel_size=$MEGATRON_CP \
  trainer.policy.megatron_config.expert_model_parallel_size=$MEGATRON_EP \
  trainer.policy.megatron_config.expert_tensor_parallel_size=$MEGATRON_ETP \
  trainer.ref.megatron_config.tensor_model_parallel_size=$MEGATRON_TP \
  trainer.ref.megatron_config.context_parallel_size=$MEGATRON_CP \
  trainer.policy.megatron_config.empty_cuda_cache=true \
  trainer.ref.megatron_config.empty_cuda_cache=true \
  trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32=false \
  trainer.policy.megatron_config.optimizer_config_kwargs.overlap_cpu_optimizer_d2h_h2d=$OPTIMIZER_OFFLOAD \
  trainer.policy.megatron_config.optimizer_config_kwargs.use_precision_aware_optimizer=$OPTIMIZER_OFFLOAD \
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload=$OPTIMIZER_OFFLOAD \
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction=$OPTIMIZER_OFFLOAD_FRACTION \
  trainer.algorithm.off_policy_correction.tis_ratio_type=$TIS_TYPE \
  trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=$TIS_IMP_RATIO_CAP \
  trainer.remove_microbatch_padding=$REMOVE_MICROBATCH_PADDING \
  trainer.epochs=10 \
  trainer.max_training_steps=$MAX_TRAINING_STEPS \
  trainer.algorithm.eps_clip_low=$CLIP_RATIO_LOW \
  trainer.algorithm.eps_clip_high=$CLIP_RATIO_HIGH \
  trainer.eval_batch_size=1024 \
  trainer.eval_before_train=false \
  trainer.eval_interval=5 \
  trainer.update_epochs_per_batch=1 \
  trainer.train_batch_size=$TRAIN_BATCH_SIZE \
  trainer.policy_mini_batch_size=$MINI_BATCH_SIZE \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.ckpt_interval=-1 \
  trainer.max_prompt_length=$MAX_PROMPT_LENGTH \
  generator.sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  trainer.policy.optimizer_config.lr=$LR \
  trainer.policy.optimizer_config.num_warmup_steps=5 \
  trainer.policy.optimizer_config.weight_decay=0.1 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.async_engine=true \
  generator.batched=true \
  environment.env_class=aime \
  generator.n_samples_per_prompt=$N_SAMPLES_PER_PROMPT \
  generator.eval_n_samples_per_prompt=$EVAL_N_SAMPLES_PER_PROMPT \
  generator.inference_engine.gpu_memory_utilization=0.5 \
  trainer.logger="$LOGGER" \
  trainer.project_name="skyrl-27b" \
  trainer.run_name="$RUN_NAME" \
  trainer.export_path="$HOME/exports/$RUN_NAME" \
  trainer.hf_save_interval=-1 \
  trainer.resume_mode=none \
  trainer.max_ckpts_to_keep=3 \
  trainer.ckpt_path="$HOME/ckpts/$RUN_NAME" \
  $@
