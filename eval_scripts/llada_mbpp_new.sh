export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export HF_ENDPOINT=https://hf-mirror.com
cd ~/Codes/d3LLM/utils/utils_LLaDA
accelerate launch \
    --multi_gpu \
    --num_processes 4 \
    --main_process_port 29601 \
    eval_llada.py \
    --tasks mbpp \
    --num_fewshot 3 \
    --confirm_run_unsafe_code \
    --model llada_dist \
    --model_args "model_path=d3LLM/d3LLM_LLaDA,gen_length=256,steps=256,block_length=32,show_speed=True,threshold=0.4,task=mbpp,generation_method=generate_multi_block_kv_cache,cache_delay_iter=1,refresh_interval=10000,block_add_threshold=0.1,decoded_token_threshold=0.95,early_stop=True" \
    --output_path ./evals_results/d3llm/mbpp-final-check \
    --log_samples