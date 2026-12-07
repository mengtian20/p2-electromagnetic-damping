from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '数值结果' / '00_理论模型示意图.png'
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['SimSun', 'Times New Roman', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False

fig = plt.figure(figsize=(11.6, 7.4), dpi=240)
gs = fig.add_gridspec(2, 2, height_ratios=[2.55, 1.0], width_ratios=[1.55, 1.0], hspace=0.08, wspace=0.12)
ax = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[0, 1])
axc = fig.add_subplot(gs[1, :])

# (a) Physical device and coordinates
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')
ax.set_title('(a) 装置与坐标', loc='left', fontsize=12, fontweight='bold', pad=2)
ax.plot([1.7, 5.0], [9.35, 9.35], color='black', lw=1.8)
for xx in np.linspace(1.8, 4.9, 12):
    ax.plot([xx - 0.09, xx + 0.09], [9.47, 9.35], color='black', lw=0.8)
xs = [3.35]
ys = [9.35]
for i in range(11):
    xs.append(3.35 + (0.27 if i % 2 == 0 else -0.27))
    ys.append(9.12 - i * 0.17)
xs.extend([3.35, 3.35])
ys.extend([7.20, 6.98])
ax.plot(xs, ys, color='black', lw=1.4)
ax.text(4.10, 8.25, '弹簧 $k$', fontsize=11)

magnet_y = 6.05
ax.add_patch(Rectangle((2.72, magnet_y), 1.26, 0.94, facecolor='white', edgecolor='black', lw=1.3))
ax.add_patch(Rectangle((2.72, magnet_y + 0.47), 1.26, 0.47, facecolor='#C95656', edgecolor='none'))
ax.add_patch(Rectangle((2.72, magnet_y), 1.26, 0.47, facecolor='#557FAE', edgecolor='none'))
ax.text(3.35, magnet_y + 0.70, 'N', ha='center', va='center', color='white', fontsize=10, fontweight='bold')
ax.text(3.35, magnet_y + 0.23, 'S', ha='center', va='center', color='white', fontsize=10, fontweight='bold')
ax.text(2.55, 7.20, '磁体 $m,\\mu_m$', fontsize=11, ha='right')
ax.plot([2.15, 4.55], [6.52, 6.52], ls='--', lw=0.9, color='0.35')
ax.text(0.12, 6.90, '平衡位置 $x=0$', fontsize=10, ha='left', va='center')
ax.annotate('', xy=(4.38, 5.65), xytext=(4.38, 7.30), arrowprops=dict(arrowstyle='<->', lw=1.2))
ax.text(4.38, 7.52, '$x(t)$', fontsize=12, va='center', ha='center')

coil_y = 3.35
for dy in np.linspace(-0.40, 0.40, 6):
    ax.add_patch(Ellipse((3.35, coil_y + dy), 3.20, 0.55, fill=False, edgecolor='#A9611C', lw=1.25))
ax.text(0.12, 3.00, '线圈 $N,a,L_c$', fontsize=11, ha='left')
ax.annotate('', xy=(1.30, coil_y), xytext=(1.30, 6.52), arrowprops=dict(arrowstyle='<->', lw=1.0))
ax.text(1.08, 4.92, '$X_c$', fontsize=12, ha='right', va='center')
ax.annotate('', xy=(5.20, coil_y - 0.45), xytext=(5.20, coil_y + 0.45), arrowprops=dict(arrowstyle='<->', lw=0.9))
ax.text(5.38, coil_y, '$L_c$', fontsize=11, va='center')
ax.annotate('', xy=(2.03, 2.62), xytext=(4.67, 2.62), arrowprops=dict(arrowstyle='<->', lw=0.9))
ax.text(3.35, 2.34, '直径 $2a$', fontsize=10, ha='center')

# Closed RL circuit
ax.plot([4.95, 6.65], [coil_y, coil_y], color='black', lw=1.3)
ax.plot([6.65, 6.65], [coil_y, 4.55], color='black', lw=1.3)
rx = [6.65]
ry = [4.55]
for i in range(8):
    rx.append(6.65 + (0.17 if i % 2 == 0 else -0.17))
    ry.append(4.65 + i * 0.14)
rx.append(6.65)
ry.append(5.86)
ax.plot(rx, ry, color='black', lw=1.2)
ax.text(7.05, 5.15, '$R$', fontsize=12)
ax.plot([6.65, 6.65], [5.86, 6.25], color='black', lw=1.3)
theta = np.linspace(np.pi, 0, 50)
for i in range(4):
    cx = 6.27 - i * 0.34
    ax.plot(cx + 0.17 * np.cos(theta), 6.25 + 0.17 * np.sin(theta), color='black', lw=1.2)
ax.plot([4.92, 5.12], [6.25, 6.25], color='black', lw=1.3)
ax.plot([4.92, 4.92], [6.25, 3.95], color='black', lw=1.3)
ax.plot([4.92, 5.12], [3.95, 3.65], color='black', lw=1.3)
ax.text(5.72, 6.63, '$L$', fontsize=12, ha='center')
ax.annotate('', xy=(6.16, 4.10), xytext=(6.16, 3.58), arrowprops=dict(arrowstyle='->', lw=1.0))
ax.text(6.34, 3.83, '$I$', fontsize=12)
ax.text(5.10, 1.15, '机械量：$x,k,m,c_0$', fontsize=10.5, ha='center')
ax.text(5.10, 0.63, '电磁量：$\\Psi_m,G,I,R,L$', fontsize=10.5, ha='center')

# (b) Center and offset geometries
axb.set_xlim(0, 10)
axb.set_ylim(0, 10)
axb.axis('off')
axb.set_title('(b) 中心与偏置', loc='left', fontsize=12, fontweight='bold', pad=2)

def mini(ax0, cx, magnet_center, coil_center, title, subtitle):
    ax0.plot([cx, cx], [1.25, 8.95], color='0.65', lw=0.8, ls=':')
    ax0.plot([cx - 1.2, cx + 1.2], [magnet_center, magnet_center], color='0.35', lw=0.9, ls='--')
    ax0.add_patch(Rectangle((cx - 0.55, magnet_center - 0.55), 1.10, 1.10, facecolor='#E7E7E7', edgecolor='black', lw=1.0))
    ax0.add_patch(Rectangle((cx - 0.55, magnet_center), 1.10, 0.55, facecolor='#C95656', edgecolor='none'))
    ax0.add_patch(Rectangle((cx - 0.55, magnet_center - 0.55), 1.10, 0.55, facecolor='#557FAE', edgecolor='none'))
    for dy in [-0.20, 0.0, 0.20]:
        ax0.add_patch(Ellipse((cx, coil_center + dy), 2.65, 0.56, fill=False, edgecolor='#A9611C', lw=1.2))
    ax0.annotate('', xy=(cx + 1.65, magnet_center), xytext=(cx + 1.65, coil_center), arrowprops=dict(arrowstyle='<->', lw=0.9))
    ax0.text(cx, 8.55, title, ha='center', fontsize=11, fontweight='bold')
    ax0.text(cx, 1.00, subtitle, ha='center', fontsize=10.5)

mini(axb, 2.55, 5.10, 5.10, '中心 $X_c=0$', '平衡位置：$g=0$')
mini(axb, 7.35, 6.45, 3.80, '偏置 $X_c\\neq0$', '平衡位置：$g\\neq0$')
axb.text(5.0, 2.05, '虚线：磁体平衡位置', ha='center', fontsize=10, color='0.30')

# (c) Causal chain
axc.set_xlim(0, 12)
axc.set_ylim(0, 2.4)
axc.axis('off')
axc.set_title('(c) 建模因果链', loc='left', fontsize=12, fontweight='bold', pad=0)
labels = [
    '磁体运动\n$x(t),\\dot{x}(t)$',
    '磁通变化\n$\\Psi_m(x)$',
    '感应电流\n$I(t)$',
    '电磁阻力\n$F_{em}$',
    '能量耗散\n$I^2R$',
]
positions = [0.15, 2.55, 4.95, 7.35, 9.75]
colors = ['#EDF3F8', '#F7F2E8', '#F7F2E8', '#F9ECE7', '#F1F1F1']
for i, (x0, label) in enumerate(zip(positions, labels)):
    box = FancyBboxPatch((x0, 0.48), 1.95, 1.10, boxstyle='round,pad=0.04,rounding_size=0.06', facecolor=colors[i], edgecolor='0.25', lw=0.9)
    axc.add_patch(box)
    axc.text(x0 + 0.975, 1.03, label, ha='center', va='center', fontsize=10.5, linespacing=1.25)
    if i < len(labels) - 1:
        axc.annotate('', xy=(x0 + 2.34, 1.03), xytext=(x0 + 1.98, 1.03), arrowprops=dict(arrowstyle='->', lw=1.0, color='0.25'))
axc.text(6.0, 0.13, '核心耦合量：$G(x)=\\mathrm{d}\\Psi_m/\\mathrm{d}x$，阻尼取决于磁通梯度的平方', ha='center', fontsize=10.5)

fig.savefig(OUT, bbox_inches='tight', facecolor='white')
print(OUT)
