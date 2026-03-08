import json
import matplotlib
# 关键一步：设置无界面后端，防止报错
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

# 读取数据 (保持你的代码逻辑不变)
file_path = 'd3LLM_DREAM_local_0214_020026/checkpoint-5739/trainer_state.json'
with open(file_path, 'r') as f:
    data = json.load(f)

history = data['log_history']
steps = [entry['step'] for entry in history if 'loss' in entry]
losses = [entry['loss'] for entry in history if 'loss' in entry]

# 绘制曲线
plt.figure(figsize=(12, 6))
plt.plot(steps, losses, label='Training Loss', color='blue', linewidth=1)
plt.xlabel('Steps')
plt.ylabel('Loss')
plt.title('Training Loss Distribution (d3LLM)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# 替换 plt.show() 为保存文件
save_path = 'training_loss_plot.png'
plt.savefig(save_path, dpi=300) # 设置 300dpi 保证清晰度
print(f"图像已成功保存至: {save_path}")