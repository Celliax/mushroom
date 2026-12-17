import os
import pandas as pd
import matplotlib.pyplot as plt

# 맥(Mac) 환경에서 한글이 깨지지 않도록 AppleGothic 설정
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

os.makedirs('figures', exist_ok=True)

# 1. Train 데이터만 불러오기 (데이터 누수 방지)
train_df = pd.read_csv('data/train.csv')

# ----------------------------------------------------------------
# 그래프 1: 열별 결측 비율 막대그래프
# ----------------------------------------------------------------
missing_ratio = (train_df.isna().mean() * 100).sort_values(ascending=True)
missing_only = missing_ratio[missing_ratio > 0]

plt.figure(figsize=(8, 5))
colors = ['#ef4444' if v >= 80 else '#3b82f6' for v in missing_only.values]
plt.barh(missing_only.index, missing_only.values, color=colors)
plt.axvline(80, color='black', linestyle='--', linewidth=1, label='삭제 기준 (80%)')
plt.xlabel('결측 비율 (%)')
plt.title('열별 결측 비율 (Train 기준)')
plt.legend()
plt.tight_layout()
plt.savefig('figures/eda_missing.png', dpi=150)
plt.close()

# ----------------------------------------------------------------
# 그래프 2: 독버섯(p) vs 식용(e)별 갓 지름(cap-diameter) 분포
# ----------------------------------------------------------------
plt.figure(figsize=(8, 5))
p_diam = train_df[train_df['class'] == 'p']['cap-diameter']
e_diam = train_df[train_df['class'] == 'e']['cap-diameter']

plt.hist(e_diam, bins=40, alpha=0.55, label='식용 (e)', color='#3b82f6', density=True)
plt.hist(p_diam, bins=40, alpha=0.55, label='독버섯 (p)', color='#ef4444', density=True)
plt.xlim(0, 30)
plt.xlabel('갓 지름 (cm)')
plt.ylabel('밀도')
plt.title('독버섯·식용별 갓 지름 분포 (Train 기준)')
plt.legend()
plt.tight_layout()
plt.savefig('figures/eda_cap_diameter.png', dpi=150)
plt.close()

print('그래프 저장 완료: figures/eda_missing.png, figures/eda_cap_diameter.png')
print(f'갓 지름 중앙값 - 식용(e): {e_diam.median():.2f}cm, 독버섯(p): {p_diam.median():.2f}cm')
