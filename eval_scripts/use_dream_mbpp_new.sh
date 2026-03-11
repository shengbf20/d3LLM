export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 # 前4条为断网指令
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export HF_ALLOW_CODE_EVAL=1
export HF_ENDPOINT=https://hf-mirror.com
cd ~/Codes/d3LLM/utils/utils_Dream/eval_instruct
accelerate launch \
    --multi_gpu \
    --num_processes 4 \
    --main_process_port 29588 \
    -m lm_eval --model diffllm \
    --model_args "torch_compile=False,pretrained=/home/u-shengbf/.cache/huggingface/hub/models--d3LLM--d3LLM_Dream/snapshots/572f88114c74ecdfea524d423bf7d67ecd7d0c90/,trust_remote_code=True,local_files_only=True,max_new_tokens=256,diffusion_steps=256,dtype=bfloat16,temperature=0.,alg=entropy_threshold,dParallel=False,threshold=0.45,generation_method=generation_multi_block,block_add_threshold=0.1,decoded_token_threshold=0.95,block_length=32,cache_delay_iter=2,refresh_interval=10000,early_stop=True" \
    --tasks mbpp_instruct \
    --device cuda \
    --batch_size 1 \
    --num_fewshot 4 \
    --output_path ./evals_results/mbpp/d3llm_final_results \
    --log_samples \
    --confirm_run_unsafe_code \
    --apply_chat_template