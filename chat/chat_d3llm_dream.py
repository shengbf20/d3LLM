import sys
from pathlib import Path
import types
import time
import torch
import tqdm
from transformers import AutoTokenizer

# Add project root to sys.path to enable imports 将当前脚本父目录的上一级目录添加到 Python 的搜索路径中
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# 导入 Dream 模型的具体实现类（模型架构定义）
from utils.utils_Dream.model.modeling_dream import DreamModel
# 导入 Dream 模型的配置类（模型配置定义），用于管理超参数（如层数、隐藏层维度等）
from utils.utils_Dream.model.configuration_dream import DreamConfig

# Add d3llm_DREAM for multi-block generation (already added above) 导入 d3LLM-Dream 的多块生成实用工具
from d3llm.d3llm_DREAM.d3llm_dream_generate_util import (
    DreamGenerationMixin as D3LLMGenerationMixin,
)

# Model path 指定模型路径
m = "d3LLM/d3LLM_Dream"
# m = "d3LLM/d3LLM_Dream_Coder"

tokenizer = AutoTokenizer.from_pretrained(m, trust_remote_code=True) # 从路径 m 加载分词器，trust_remote_code=True 表示允许执行该模型目录下自定义的 tokenization 脚本
device = torch.device("cuda:0") # 指定使用第一块显卡进行计算

# Load Dream model using original DreamModel (not dInfer wrapper) 加载 Dream 模型（原始实现，非 dInfer 包装）
print("Loading Dream model...")
model_config = DreamConfig.from_pretrained(m, trust_remote_code=True) # 加载 Dream 模型的配置（模型架构定义）

# Enable Flash Attention 2 in config 在配置中启用 Flash Attention 2，这是一种高效的注意力机制算法，能大幅降低显存占用并加速推理
try:
    model_config._attn_implementation = "flash_attention_2"
    print("Flash Attention 2 configuration set")
except Exception as e:
    print(f"Warning: Could not set Flash Attention 2 in config: {e}")

model = DreamModel.from_pretrained(
    m, config=model_config, trust_remote_code=True, torch_dtype=torch.bfloat16
) # 从路径 m 加载模型，使用配置 model_config，trust_remote_code=True 表示允许执行该模型目录下自定义的代码，torch_dtype=torch.bfloat16 表示使用 bfloat16 数据类型（半精度浮点数）
model = model.to(device).eval() # 将模型移动到指定设备并设置为评估模式

# print("Compiling model with torch.compile...") # 使用 torch.compile 编译模型，提高推理速度，但是需要模型支持torch.compile
# model = torch.compile(model, mode="reduce-overhead") # 使用 torch.compile 编译模型，mode="reduce-overhead" 表示减少推理过程中的开销
print("Model compilation complete.")



# 将 d3LLM-Dream 的多块生成实用工具中的方法绑定到模型实例上（方法注入，Monkey Patching）
# 多块生成函数：用于生成多块的输出，每个块包含多个 token
# 采样函数：用于从模型输出中采样下一个 token
# KV缓存函数：用于缓存模型的键值对，减少重复计算
# 输入准备函数：用于准备模型的输入，包括 token 和注意力掩码

# 这意味着模型在调用生成时，走的是 d3LLM 优化的并行路径，而不是原生 Transformers 的单步路径
model.generate_multi_block = types.MethodType(
    D3LLMGenerationMixin.generate_multi_block, model
)
model._sample_multi_block = types.MethodType(
    D3LLMGenerationMixin._sample_multi_block, model
)
model._sample_multi_block_kv_cache = types.MethodType(
    D3LLMGenerationMixin._sample_multi_block_kv_cache, model
)
model._prepare_inputs = types.MethodType(D3LLMGenerationMixin._prepare_inputs, model)


# Multi-block generation parameters 配置加速推理参数
multi_block_params = {
    "attention_mask": None,
    "max_new_tokens": 256,
    "output_history": False,
    "return_dict_in_generate": True,
    "steps": 256,
    "temperature": 0.0, # 使用贪心搜索，确保生成结果的确定性
    "alg": "entropy_threshold",
    "threshold": 0.5, # 基于信息熵（Entropy）的启发式算法。当模型对某个 Token 的预测不确定度（熵）超过 0.5 时，停止当前块的并行增长，转回验证模式
    "block_size": 32, # 单次尝试并行生成的最大长度（块大小）
    "block_add_threshold": 0.1,
    "decoded_token_threshold": 0.95,
    "cache_delay_iter": 10000,
    "early_stop": True, # 早停法
}

print("\n" + "=" * 80)
print("d3LLM-Dream Chat Mode (type 'quit' or 'exit' to end)")
print("=" * 80)

# Warmup model 
test_questions_path = (
    Path(__file__).parent.parent / "utils" / "serve" / "test_question.txt"
) # 加载测试问题，用于预热模型
test_questions = []
try:
    with open(test_questions_path, "r") as f:
        content = f.read()
        # Split by empty lines to get individual questions
        questions = [q.strip() for q in content.split("\n\n") if q.strip()]
        test_questions = questions
except Exception as e:
    print(f"Warning: Could not load test questions: {e}. Using fallback warmup.")
    test_questions = ["Write a hello world program in Python."] * 10

with torch.no_grad(): # 自动化预热循环
    num_warmups = min(10, len(test_questions))
    for i in tqdm.tqdm(range(num_warmups), desc="Warming up model"): # 使用进度条显示预热进度
        prompt_text = test_questions[i % len(test_questions)] # 获取预热题目
        inputs = tokenizer(prompt_text, return_tensors="pt") # 将预热题目转换为模型可读的张量
        input_ids = inputs["input_ids"].to(device) # 将输入张量移动到指定设备
        attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).to(
            device
        ) # 创建注意力掩码，确保模型在预热期间不关注填充 token
        output, nfe = model.generate_multi_block(input_ids, **multi_block_params) # 执行关键计算。通过调用刚刚注入的 generate_multi_block 方法，让显卡加载权重、分配 KV Cache 空间并激活并行生成算子
print("Warmup complete.\n")







print(
    "\033[31mNote that because our distillation data primarily consists of **coding** and **math reasoning** tasks, acceleration may only appear on prompts of these tasks.\033[0m"
)

messages = []
while True:
    # Get user input
    user_input = input("\nYou: ").strip()
    if user_input.lower() in ["quit", "exit", "q"]:
        print("Goodbye!")
        break
    if not user_input:
        continue

    # Add user message to conversation history
    messages = [{"role": "user", "content": user_input}]

    # Prepare input
    prompt_text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"].to(device)

    # Generate response
    # print("\nAssistant: ", end="", flush=True)
    start_time = time.time()
    with torch.no_grad():
        output, nfe = model.generate_multi_block(input_ids, **multi_block_params)
    end_time = time.time()

    # Decode response
    full_response = tokenizer.decode(output.sequences[0], skip_special_tokens=True)
    # Extract only the assistant's last response
    assistant_response = (
        full_response.split(tokenizer.eos_token)[0].split("assistant\n")[-1].strip()
    )

    print("\n\033[34mAssistant:\n \033[0m")
    print("\033[34m" + assistant_response + "\033[0m")

    # Calculate statistics - use tokenizer to count actual tokens
    num_generated_tokens = len(
        tokenizer.encode(assistant_response, add_special_tokens=False)
    )
    elapsed_time = end_time - start_time
    tps = (
        num_generated_tokens / elapsed_time if elapsed_time > 0 else 0
    )  # Token per second
    tpf = num_generated_tokens / nfe if nfe > 0 else 0  # Token per forward

    print(
        f"\n[Stats] Tokens: {num_generated_tokens} | Time: {elapsed_time:.2f}s | "
        f"NFE: {nfe} | TPS (token/s): {tps:.2f} | TPF (token/forward): {tpf:.2f}"
    )
