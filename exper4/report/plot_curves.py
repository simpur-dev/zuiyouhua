import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# --- 原始数据 ---
epochs_A  = list(range(1, 21))
loss_A   = [0.337281,0.166083,0.116349,0.0885531,0.0691501,0.0550306,0.0440707,0.0350249,0.0286486,0.0232692,0.0180441,0.0146719,0.0113605,0.00933407,0.00744118,0.00663923,0.0049914,0.00498468,0.00311942,0.00199921]
acc_tr_A = [90.7217,95.225,96.6733,97.4783,98.0133,98.3983,98.7983,99.0667,99.245,99.4367,99.6367,99.7233,99.815,99.855,99.8967,99.895,99.945,99.935,99.9783,99.9933]
acc_te_A = [92.15,97.10,97.35,97.20,97.55,97.15,97.30,97.60,97.50,97.55,97.55,97.75,97.15,97.80,97.70,97.70,97.65,97.25,97.65,97.70]

epochs_B  = list(range(1, 21))
loss_B   = [0.319851,0.155121,0.103508,0.0737718,0.0548476,0.0420987,0.0307561,0.0237592,0.0175859,0.0132781,0.00905764,0.00776635,0.00604533,0.00378713,0.00422687,0.00444747,0.00160658,0.000800084,0.00822831,0.00182267]
acc_tr_B = [90.87,95.465,97.0133,97.845,98.43,98.7767,99.155,99.375,99.5617,99.7283,99.855,99.8583,99.8867,99.97,99.9267,99.9217,99.9867,99.9967,99.7383,99.9833]
acc_te_B = [94.30,97.05,96.75,96.95,97.50,97.25,97.35,97.30,97.55,97.75,97.40,97.55,97.05,97.80,97.45,97.30,97.40,97.70,96.80,97.55]

epochs_C  = list(range(1, 21))
loss_C   = [0.304656,0.149291,0.0965895,0.0682057,0.0484037,0.035407,0.0269739,0.0191202,0.0147666,0.0110126,0.0080273,0.00686808,0.00511966,0.00578187,0.0055379,0.00142647,0.00602051,0.00511686,0.000656852,0.000296765]
acc_tr_C = [91.1633,95.5633,97.075,97.955,98.5333,98.95,99.2,99.4717,99.5917,99.7,99.805,99.8267,99.885,99.8417,99.8533,99.985,99.8067,99.8383,99.9983,100.00]
acc_te_C = [95.40,96.65,96.20,97.00,97.10,97.40,97.25,97.30,97.90,97.65,97.90,97.75,97.20,97.90,97.90,97.80,97.90,97.80,97.90,97.90]

epochs_D  = list(range(1, 21))
loss_D   = [1.37999,1.32772,1.22785,1.03253,1.02182,0.950489,0.930354,0.938834,0.84361,0.773742,0.724057,0.685051,0.716107,0.726905,0.698625,0.607133,0.623915,0.583262,0.615141,0.594034]
acc_tr_D = [83.2967,87.2517,88.7283,90.1083,90.3533,91.0817,91.6433,91.9483,92.6933,93.0017,93.2483,93.6967,93.5317,93.6083,93.8517,94.3533,94.2617,94.5433,94.49,94.5567]
acc_te_D = [77.90,88.90,91.75,92.45,88.00,90.45,90.80,91.75,92.45,92.50,90.00,86.55,92.35,91.95,93.45,92.25,91.10,92.60,92.35,93.85]

epochs_E  = list(range(1, 21))
loss_E   = [2.35249,2.32685,1.99111,1.89659,1.82413,1.77697,1.67397,1.5213,1.51971,1.42302,1.33716,1.39371,1.28336,1.26944,1.23914,1.16167,1.11312,1.12483,1.09418,1.05481]
acc_tr_E = [81.9383,85.1017,87.4333,88.1767,88.615,89.2317,89.9933,90.7667,90.825,91.495,92.0167,91.7883,92.2933,92.3667,92.725,93.0867,93.2417,93.29,93.4617,93.685]
acc_te_E = [77.45,85.55,86.10,90.30,86.00,85.20,90.40,77.65,84.25,92.55,90.40,91.90,89.20,92.50,90.90,92.45,90.90,89.60,86.65,88.70]

plt.rcParams['font.family'] = ['DejaVu Sans', 'WenQuanYi Micro Hei', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# --- 图1: 训练损失 ---
ax = axes[0]
ax.semilogy(epochs_A, loss_A, 'o-', color='#2196F3', label='A: h128-Adam',   lw=1.5, ms=4)
ax.semilogy(epochs_B, loss_B, 's-', color='#4CAF50', label='B: h256-Adam',  lw=1.5, ms=4)
ax.semilogy(epochs_C, loss_C, '^-', color='#FF5722', label='C: h512-Adam',  lw=1.5, ms=4)
ax.semilogy(epochs_D, loss_D, 'D-', color='#9C27B0', label='D: h256-SGD',   lw=1.5, ms=4)
ax.semilogy(epochs_E, loss_E, 'v-', color='#FF9800', label='E: h512-SGD',  lw=1.5, ms=4)
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Training Loss (log scale)', fontsize=12)
ax.set_title('Training Loss Curve', fontsize=13)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlim(1, 20)
ax.set_xticks([1,5,10,15,20])

# --- 图2: 训练准确率 ---
ax = axes[1]
ax.plot(epochs_A, acc_tr_A, 'o-', color='#2196F3', label='A: h128-Adam', lw=1.5, ms=4)
ax.plot(epochs_B, acc_tr_B, 's-', color='#4CAF50', label='B: h256-Adam', lw=1.5, ms=4)
ax.plot(epochs_C, acc_tr_C, '^-', color='#FF5722', label='C: h512-Adam', lw=1.5, ms=4)
ax.plot(epochs_D, acc_tr_D, 'D-', color='#9C27B0', label='D: h256-SGD',  lw=1.5, ms=4)
ax.plot(epochs_E, acc_tr_E, 'v-', color='#FF9800', label='E: h512-SGD',  lw=1.5, ms=4)
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Training Accuracy (%)', fontsize=12)
ax.set_title('Training Accuracy Curve', fontsize=13)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlim(1, 20)
ax.set_xticks([1,5,10,15,20])
ax.set_ylim(78, 101)

# --- 图3: 测试子集准确率 ---
ax = axes[2]
ax.plot(epochs_A, acc_te_A, 'o-', color='#2196F3', label='A: h128-Adam', lw=1.5, ms=4)
ax.plot(epochs_B, acc_te_B, 's-', color='#4CAF50', label='B: h256-Adam', lw=1.5, ms=4)
ax.plot(epochs_C, acc_te_C, '^-', color='#FF5722', label='C: h512-Adam', lw=1.5, ms=4)
ax.plot(epochs_D, acc_te_D, 'D-', color='#9C27B0', label='D: h256-SGD',  lw=1.5, ms=4)
ax.plot(epochs_E, acc_te_E, 'v-', color='#FF9800', label='E: h512-SGD',  lw=1.5, ms=4)
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Test Subset Accuracy (%)', fontsize=12)
ax.set_title('Test Accuracy Curve (2000 samples)', fontsize=13)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlim(1, 20)
ax.set_xticks([1,5,10,15,20])
ax.set_ylim(72, 100)

plt.tight_layout()
plt.savefig('/home/ubuntu/test1/zuiyouhua/exper4/report/training_curves.png', dpi=150, bbox_inches='tight')
print('Saved: training_curves.png')

# --- 图4: 最终结果对比柱状图 ---
fig2, ax2 = plt.subplots(figsize=(10, 5))
labels = ['A: h128\nAdam', 'B: h256\nAdam', 'C: h512\nAdam', 'D: h256\nSGD', 'E: h512\nSGD']
test_accs = [97.82, 98.06, 98.33, 95.24, 90.82]
colors = ['#2196F3','#4CAF50','#FF5722','#9C27B0','#FF9800']
bars = ax2.bar(labels, test_accs, color=colors, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, test_accs):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1, f'{val:.2f}%',
             ha='center', va='bottom', fontsize=11, fontweight='bold')
ax2.set_ylabel('Full Test Set Accuracy (%)', fontsize=12)
ax2.set_title('Final Test Accuracy Comparison', fontsize=13)
ax2.set_ylim(88, 100)
ax2.grid(True, axis='y', alpha=0.3)
ax2.axhline(y=95, color='gray', linestyle='--', alpha=0.6, label='95% baseline')
ax2.legend()
plt.tight_layout()
plt.savefig('/home/ubuntu/test1/zuiyouhua/exper4/report/accuracy_comparison.png', dpi=150, bbox_inches='tight')
print('Saved: accuracy_comparison.png')
