import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 提取关键数据用于可视化
data = {
    'Dataset': ['StreamSpot']*5 + ['Trace']*4 + ['Wget']*4,
    'Layers': [4, 3, 4, 5, 4] + [3, 2, 3, 4] + [4, 3, 4, 5],
    'Hidden_Dim': [128, 256, 256, 256, 384] + [32, 64, 64, 64] + [128, 256, 256, 256],
    'F1_Score': [0.9815, 0.9827, 0.9819, 0.9831, 0.9825, 0.9938, 0.9738, 0.9930, 0.9864, 0.8407, 0.8401, 0.8376, 0.8276],
    'Training_Time': [28.60, 39.46, 39.28, 52.58, 138.89, 187.29, 270.70, 283.25, 455.79, 25.35, 32.58, 40.02, 46.93]
}
df = pd.DataFrame(data)

# 设置学术绘图风格
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# 图 A: 时间与性能的权衡 (帕累托最优分析)
sns.scatterplot(data=df, x='Training_Time', y='F1_Score', hue='Dataset', style='Dataset', s=150, ax=ax1)
ax1.set_title('(a) Performance vs. Computational Cost', fontweight='bold')
ax1.set_xlabel('Training Time (Seconds)')
ax1.set_ylabel('F1-Score')

# 图 B: 编码器层数对性能的影响 (过平滑现象)
# 筛选固定维度的数据 (StreamSpot:256, Trace:64, Wget:256)
layer_df = df[((df['Dataset'] == 'StreamSpot') & (df['Hidden_Dim'] == 256)) |
              ((df['Dataset'] == 'Trace') & (df['Hidden_Dim'] == 64)) |
              ((df['Dataset'] == 'Wget') & (df['Hidden_Dim'] == 256))]

sns.lineplot(data=layer_df, x='Layers', y='F1_Score', hue='Dataset', marker='o', markersize=10, linewidth=2, ax=ax2)
ax2.set_title('(b) Impact of GraphSAGE Depth', fontweight='bold')
ax2.set_xlabel('Number of Encoder Layers')
ax2.set_ylabel('F1-Score')
ax2.set_xticks([2, 3, 4, 5])

plt.tight_layout()
plt.savefig('hyperparameter_analysis.pdf', dpi=300, bbox_inches='tight')
plt.show()