# 보고서용 그림 4개를 figures/ 에 저장한다. (test.csv는 읽지 않음)
# 먼저 split_data.py, baseline.py, models.py 를 실행해 두어야 한다.
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

os.makedirs('figures', exist_ok=True)

# 그림에 쓸 색과 글꼴 (AppleGothic 은 맥에 있는 한글 글꼴)
BLUE, ORANGE, INK, GRAY, GRID = '#257de0', '#e8590c', '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({
    'font.family': 'AppleGothic', 'axes.unicode_minus': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRAY,
    'axes.labelcolor': GRAY, 'xtick.color': GRAY, 'ytick.color': INK, 'text.color': INK,
})


def save(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'{path} 저장 완료')


# ----------------------------------------------------------------
# 그림 1: 순위표 (Valid 재현율 0.95를 지킬 때 버려지는 식용 비율)
# ----------------------------------------------------------------
rows = []
for _, r in pd.read_csv('scoreboard.csv').iterrows():
    # 'Valid 점수' 칸의 글자에서 재현율과 버림 숫자를 꺼낸다
    recall, waste = map(float, re.findall(r'\d\.\d+', r['Valid 점수']))
    # 재현율 0.95에 맞춘 값이 있으면 그것을 쓴다 (기준선 2개는 임계값이 없어 비어 있다)
    if pd.notna(r['Valid 버림@임계값']):
        recall, waste = r['Valid 재현율@임계값'], r['Valid 버림@임계값']
    rows.append({'모델': r['모델'], '재현율': recall, '버림': waste, '달성': recall >= 0.95})
board = pd.DataFrame(rows).sort_values(['달성', '버림'], ascending=[False, True], kind='stable').reset_index(drop=True)
print('순위표 (Valid):')
print(board.to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 5.4))
for ok, style, label in [
    (True, {'color': BLUE}, '재현율 0.95 이상 달성'),
    (False, {'color': 'white', 'edgecolor': GRAY, 'hatch': '///'}, '재현율 미달 (순위에서 제외)'),
]:
    part = board[board['달성'] == ok]
    ax.bar(part.index, part['버림'], width=0.55, zorder=2, label=label, **style)
    for i, r in part.iterrows():
        text = f"{r['버림'] * 100:.2f}%" + ('' if ok else f"\n(재현율 {r['재현율']:.2f})")
        ax.text(i, r['버림'] + 0.015, text, ha='center', va='bottom', fontsize=10)
ax.set_xticks(range(len(board)), board['모델'])
ax.set_yticks([0, .2, .4, .6, .8, 1], ['0%', '20%', '40%', '60%', '80%', '100%'])
ax.set_ylim(0, 1.1)
ax.set_ylabel('버려지는 식용 버섯 비율 (낮을수록 좋음)')
ax.grid(axis='y', color=GRID, zorder=0)
ax.tick_params(length=0)
fig.suptitle('독버섯 재현율 0.95를 지킬 때 버려지는 식용 비율 (Valid)', y=0.98)
fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.91))
save(fig, 'figures/scoreboard_valid_waste.png')

# ----------------------------------------------------------------
# 모델 준비 (입력 열, 전처리, 설정은 models.py 와 똑같다)
# ----------------------------------------------------------------
train_df = pd.read_csv('data/train.csv', low_memory=False)
valid_df = pd.read_csv('data/valid.csv', low_memory=False)
drop_cols = ['class', 'species_id', 'veil-type', 'spore-print-color', 'veil-color', 'stem-root']
X_tr, X_va = train_df.drop(columns=drop_cols), valid_df.drop(columns=drop_cols)
y_tr = (train_df['class'] == 'p').astype(int)
y_va = (valid_df['class'] == 'p').astype(int)
num_cols = ['cap-diameter', 'stem-height', 'stem-width']
cat_cols = [c for c in X_tr.columns if c not in num_cols]


def fit_pipe(model):
    """전처리와 모델을 묶어 Train 으로 학습한다."""
    prep = ColumnTransformer([
        ('cat', Pipeline([
            ('fill', SimpleImputer(strategy='constant', fill_value='모름')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]), cat_cols),
        ('num', StandardScaler(), num_cols),
    ])
    return Pipeline([('prep', prep), ('model', model)]).fit(X_tr, y_tr)


def auc(pipe, X, y):
    return roc_auc_score(y, pipe.predict_proba(X)[:, 1])


# ----------------------------------------------------------------
# 그림 2: 과적합 실험 (로지스틱 회귀의 C 를 바꿔 가며 Train·Valid AUC 비교)
# ----------------------------------------------------------------
C_list = [0.001, 0.01, 0.1, 1, 10, 100]
pipes = {C: fit_pipe(LogisticRegression(C=C, max_iter=1000, random_state=42)) for C in C_list}
c_df = pd.DataFrame({
    'C': C_list,
    'Train AUC': [auc(pipes[C], X_tr, y_tr) for C in C_list],
    'Valid AUC': [auc(pipes[C], X_va, y_va) for C in C_list],
})
print('C 실험:')
print(c_df.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))
for col, color, marker in [('Train AUC', BLUE, 'o'), ('Valid AUC', ORANGE, 's')]:
    ax.plot(c_df['C'], c_df[col], color=color, marker=marker, linewidth=2, markersize=8, label=col, zorder=3)
    for x, y in zip(c_df['C'], c_df[col]):
        ax.annotate(f'{y:.4f}', (x, y), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9)
ax.axhline(0.5, color=GRAY, linestyle='--', linewidth=1)
ax.text(0.001, 0.505, '찍기 수준 (0.5)', color=GRAY, fontsize=9, va='bottom')
ax.set_xscale('log')
ax.set_xticks(C_list, [str(C) for C in C_list])
ax.minorticks_off()
ax.set_ylim(0.45, 1.05)
ax.set_xlabel('C (로그 눈금, 작을수록 규제가 강함)')
ax.set_ylabel('AUC')
ax.set_title('로지스틱 회귀: C에 따른 Train·Valid AUC')
ax.grid(axis='y', color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc='center right', bbox_to_anchor=(1, 0.6))
fig.tight_layout()
save(fig, 'figures/logreg_C_auc.png')

# ----------------------------------------------------------------
# 그림 3, 4 준비: 인코딩된 열마다 중요도와 계수 모으기
# ----------------------------------------------------------------
lgbm = fit_pipe(LGBMClassifier(random_state=42, verbose=-1))
logreg = pipes[1]   # C=1 이 models.py 의 기본값
print(f'LightGBM Valid AUC: {auc(lgbm, X_va, y_va):.4f}')

# 원-핫 인코딩된 열은 '원래 열 = 값' 으로 이름을 붙이고, 어느 열에서 나왔는지도 적어 둔다
categories = lgbm['prep'].named_transformers_['cat']['onehot'].categories_
pairs = [(col, f'{col} = {v}') for col, values in zip(cat_cols, categories) for v in values]
pairs += [(col, col) for col in num_cols]
booster = lgbm['model'].booster_
feat = pd.DataFrame({
    '원래 열': [p[0] for p in pairs],
    '열': [p[1] for p in pairs],
    'split': booster.feature_importance('split'),   # 나무가 질문에 쓴 횟수
    'gain': booster.feature_importance('gain'),     # 독·식용을 가르는 데 준 도움
    '계수': logreg['model'].coef_[0],
})
feat['gain'] = feat['gain'] / feat['gain'].sum() * 100   # 전체에서 차지하는 비율(%)
merged = feat.groupby('원래 열')[['split', 'gain']].sum()


def hbar(ax, labels, values, title, xlabel, fmt, colors=BLUE):
    """가로 막대그래프. 음수가 있으면 왼쪽으로도 뻗는다."""
    values = np.asarray(values)
    big = np.abs(values).max()
    ax.barh(range(len(values)), values, height=0.6, color=colors, zorder=2)
    ax.set_yticks(range(len(values)), labels)
    ax.invert_yaxis()
    for i, v in enumerate(values):
        ax.text(v + (0.02 if v >= 0 else -0.02) * big, i, fmt.format(v),
                va='center', ha='left' if v >= 0 else 'right', fontsize=9)
    ax.set_xlim(-1.2 * big if values.min() < 0 else 0, 1.2 * big)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.grid(axis='x', color=GRID, zorder=0)
    ax.tick_params(length=0)


# ----------------------------------------------------------------
# 그림 3: LightGBM 특성 중요도 상위 10개
# ----------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
for row, (key, kind, xlabel, fmt) in enumerate([
    ('split', '사용 횟수', '질문에 쓴 횟수 (split)', '{:.0f}'),
    ('gain', '도움 정도', '전체 gain 중 비율 (%)', '{:.1f}%'),
]):
    top = feat.sort_values(key, ascending=False).head(10)
    top_merged = merged.sort_values(key, ascending=False).head(10)
    hbar(axes[row, 0], top['열'], top[key], f'인코딩된 열 그대로: {kind}', xlabel, fmt)
    hbar(axes[row, 1], top_merged.index, top_merged[key], f'원래 열로 합침: {kind}', xlabel, fmt)
    print(f'LightGBM {kind} 상위 10개:')
    print(top[['열', key]].round(2).to_string(index=False))
    print(top_merged[[key]].round(2).to_string())
fig.suptitle('LightGBM 특성 중요도 상위 10개 (Train으로 학습)')
fig.tight_layout()
save(fig, 'figures/lgbm_importance.png')

# ----------------------------------------------------------------
# 그림 4: 로지스틱 회귀 계수 (절댓값이 큰 순서로 10개)
# ----------------------------------------------------------------
coef = feat.sort_values('계수', key=abs, ascending=False).head(10)
print('로지스틱 회귀 계수 상위 10개:')
print(coef[['열', '계수']].round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(8.5, 5.4))
hbar(ax, coef['열'], coef['계수'], '로지스틱 회귀 계수 크기 상위 10개 (Train으로 학습)',
     '계수 (파랑, 음수: 식용 쪽 / 주황, 양수: 독버섯 쪽)', '{:+.2f}',
     [ORANGE if v > 0 else BLUE for v in coef['계수']])
ax.axvline(0, color=GRAY, linewidth=1)
fig.tight_layout()
save(fig, 'figures/logreg_coef.png')
