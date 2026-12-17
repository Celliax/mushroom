import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_score
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier

# 1. Train, Valid 데이터만 불러오기 (test.csv는 절대 읽지 않음)
train_df = pd.read_csv('data/train.csv', low_memory=False)
valid_df = pd.read_csv('data/valid.csv', low_memory=False)

# 2. 모델 입력 X 만들기
#    - class: 정답이므로 뺀다.
#    - species_id: 종 번호. 처음 보는 종을 맞히는 게 목표라서 절대 넣으면 안 된다.
#    - veil-type, spore-print-color, veil-color, stem-root: 삭제하기로 정한 열
drop_cols = ['class', 'species_id', 'veil-type', 'spore-print-color', 'veil-color', 'stem-root']
X_tr = train_df.drop(columns=drop_cols)
X_va = valid_df.drop(columns=drop_cols)
y_tr = (train_df['class'] == 'p').astype(int)   # 독버섯 = 1, 식용 = 0
y_va = (valid_df['class'] == 'p').astype(int)

num_cols = ['cap-diameter', 'stem-height', 'stem-width']           # 숫자 열
cat_cols = [c for c in X_tr.columns if c not in num_cols]           # 나머지는 범주 열

# 3. 전처리 (기준값은 fit 할 때 Train 에서만 구해진다)
#    - 범주 열: 빈칸을 '모름' 이라는 글자로 채운 뒤 원-핫 인코딩
#              Valid 에 Train 에 없던 값이 나오면 무시(모두 0)한다.
#    - 숫자 열: 평균 0, 표준편차 1 이 되도록 크기를 맞춘다.
preprocess = ColumnTransformer([
    ('cat', Pipeline([
        ('fill', SimpleImputer(strategy='constant', fill_value='모름')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ]), cat_cols),
    ('num', StandardScaler(), num_cols),
])

# 4. 비교할 모델 4개 (설정은 기본값, random_state=42)
models = {
    '로지스틱 회귀': (LogisticRegression(max_iter=1000, random_state=42), '기본값, max_iter=1000'),
    '결정 트리': (DecisionTreeClassifier(random_state=42), '기본값 (깊이 제한 없음)'),
    '랜덤 포레스트': (RandomForestClassifier(random_state=42, n_jobs=-1), '기본값 (트리 100개)'),
    'LightGBM': (LGBMClassifier(random_state=42, verbose=-1), '기본값'),
}


def eval_metrics(y_true, proba, threshold=0.5):
    """독버섯 확률이 임계값 이상이면 독버섯으로 판정하고 점수를 계산한다."""
    pred = (proba >= threshold).astype(int)
    prec = precision_score(y_true, pred, zero_division=0)
    rec = recall_score(y_true, pred, zero_division=0)
    f1 = f1_score(y_true, pred, zero_division=0)
    wasted = (pred[y_true == 0] == 1).mean()   # 식용인데 독버섯으로 판정해 버린 비율
    auc = roc_auc_score(y_true, proba)
    return prec, rec, f1, wasted, auc


def find_threshold(y_true, proba, target_recall=0.95):
    """재현율이 target_recall 이상이 되는 '가장 높은' 임계값을 찾는다.
    임계값이 높을수록 독버섯 판정을 덜 하므로 버려지는 식용이 줄어든다.
    독버섯들의 확률을 큰 순서로 세웠을 때, 위에서 k번째 값(k = 독버섯 수의 95%, 올림)을
    임계값으로 하면 독버섯이 딱 95% 이상 걸린다."""
    pos = np.sort(proba[y_true == 1])[::-1]
    k = int(np.ceil(target_recall * len(pos)))
    return pos[k - 1]


results = []
cv_rows = []
groups_tr = train_df['species_id']   # GroupKFold 에서 같은 종이 한 겹에만 들어가게 하는 용도 (입력 특성 아님)
for name, (clf, setting) in models.items():
    pipe = Pipeline([('prep', preprocess), ('model', clf)])
    pipe.fit(X_tr, y_tr)

    proba_va = pipe.predict_proba(X_va)[:, 1]
    tr = eval_metrics(y_tr.to_numpy(), pipe.predict_proba(X_tr)[:, 1])
    va = eval_metrics(y_va.to_numpy(), proba_va)
    print(f'[{name}]')
    for split, s in [('Train', tr), ('Valid', va)]:
        print(f'  {split} -> 정밀도: {s[0]:.4f}, 재현율: {s[1]:.4f}, F1: {s[2]:.4f}, '
              f'버려지는 식용: {s[3]:.4f}, AUC: {s[4]:.4f}')

    # (가) Valid 에서 재현율 0.95 이상이 되는 가장 높은 임계값 찾기
    th = find_threshold(y_va.to_numpy(), proba_va)
    va_th = eval_metrics(y_va.to_numpy(), proba_va, threshold=th)
    print(f'  Valid 임계값 {th:.4f} -> 재현율: {va_th[1]:.4f}, 버려지는 식용: {va_th[3]:.4f}')

    # (나) Train 안에서 종 단위 5겹 교차 검증 AUC (같은 종은 한 겹에만 들어간다)
    cv_auc = cross_val_score(Pipeline([('prep', preprocess), ('model', clf)]),
                             X_tr, y_tr, groups=groups_tr,
                             cv=GroupKFold(n_splits=5), scoring='roc_auc')
    print(f'  Train GroupKFold(5) AUC -> 평균: {cv_auc.mean():.4f}, 표준편차: {cv_auc.std():.4f}, '
          f'겹별: {np.round(cv_auc, 4).tolist()}')
    cv_rows.append((name, cv_auc.mean(), cv_auc.std()))

    results.append({
        '모델': name,
        '설정': f'{setting}, 임계값 0.5',
        '분할 방식': '종 단위, 독·식용 따로 (104/34/35)',
        'Train 점수': f'재현율 {tr[1]:.4f} / 버림 {tr[3]:.4f}',
        'Valid 점수': f'재현율 {va[1]:.4f} / 버림 {va[3]:.4f}',
        'Train AUC': f'{tr[4]:.4f}',
        'Valid AUC': f'{va[4]:.4f}',
        'Valid 임계값(재현율≥0.95)': f'{th:.4f}',
        'Valid 재현율@임계값': f'{va_th[1]:.4f}',
        'Valid 버림@임계값': f'{va_th[3]:.4f}',
    })

# 5. scoreboard.csv 에 기록 (같은 이름의 모델 줄이 있으면 새 결과로 바꾼다)
sb_path = 'scoreboard.csv'
sb_df = pd.DataFrame(results)
if os.path.exists(sb_path):
    old = pd.read_csv(sb_path, dtype=str)
    old = old[~old['모델'].isin(sb_df['모델'])]
    sb_df = pd.concat([old, sb_df], ignore_index=True)
sb_df.to_csv(sb_path, index=False)
print('scoreboard.csv 저장 완료')
