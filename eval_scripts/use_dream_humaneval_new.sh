#!/bin/bash

# 1. 设置通用的环境变量
export HF_ALLOW_CODE_EVAL=1
export CUDA_VISIBLE_DEVICES="0,1,2,3" # 根据你的显卡情况调整
cd ~/Codes/d3LLM/utils/utils_Dream/eval_instruct
export PYTHONPATH=.

# --- 选一个或多个你想要运行的配置 ---

# 配置 A: 原始 Dream 基准测试 (TPF=1.0)
# 修复后的脚本片段
echo "Running Original Dream Baseline..."
accelerate launch \
    --num_processes 4 \
    --num_machines 1 \
    --mixed_precision bf16 \
    --dynamo_backend no \
    --main_process_port 12334 \
    -m lm_eval \
    --model diffllm \
    --model_args "torch_compile=False,pretrained=Dream-org/Dream-v0-Instruct-7B,trust_remote_code=True,max_new_tokens=256,diffusion_steps=256,dtype=bfloat16,do_sample=False,alg=entropy,dParallel=False" \
    --tasks humaneval_instruct \
    --device cuda --batch_size 1 --num_fewshot 0 \
    --output_path ./eval_results/humaneval_instruct/dream_org_baseline --log_samples --confirm_run_unsafe_code --apply_chat_template

# 配置 B: 运行你训练的 d3LLM-Dream (开启并行加速)
'''
echo "Running d3LLM-Dream with Multi-Block Acceleration..."
accelerate launch --main_process_port 46666 -m lm_eval \
    --model diffllm \
    --model_args torch_compile=False,pretrained=d3LLM/d3LLM_Dream,trust_remote_code=True,max_new_tokens=256,diffusion_steps=256,dtype=bfloat16,temperature=0.1,alg=entropy_threshold,dParallel=False,threshold=0.5,generation_method=generation_multi_block,block_add_threshold=0.1,decoded_token_threshold=0.95,block_length=32,cache_delay_iter=2,early_stop=True,refresh_interval=10000 \
    --tasks humaneval_instruct \
    --device cuda --batch_size 1 --num_fewshot 0 \
    --output_path ./eval_results/humaneval_instruct/d3llm_dream_fast --log_samples --confirm_run_unsafe_code --apply_chat_template
'''