# 최종 판정: test.csv 를 읽는 코드는 이 파일 한 곳에만 있다.
# Test 결과를 보고 모델이나 임계값을 바꾸지 않는다.
# (1차 판정 뒤 다시 실행할 때는 출력만 추가했고, 혼동행렬이 1차와 다르면 멈춘다)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

# 1. 데이터 불러오기
train_df = pd.read_csv('data/train.csv', low_memory=False)
valid_df = pd.read_csv('data/valid.csv', low_memory=False)
test_df = pd.read_csv('data/test.csv', low_memory=False)   # ← test.csv 를 읽는 유일한 줄

# 2. 모델 입력 X 만들기 (models.py 와 똑같이: 정답 class, 종 번호 species_id, 삭제하기로 한 4개 열을 뺀다)
drop_cols = ['class', 'species_id', 'veil-type', 'spore-print-color', 'veil-color', 'stem-root']
X_tr, X_va, X_te = (d.drop(columns=drop_cols) for d in (train_df, valid_df, test_df))
y_tr, y_va, y_te = ((d['class'] == 'p').astype(int).to_numpy() for d in (train_df, valid_df, test_df))

num_cols = ['cap-diameter', 'stem-height', 'stem-width']
cat_cols = [c for c in X_tr.columns if c not in num_cols]

# 3. 전처리 + LightGBM (기본값, random_state=42). 기준값은 Train 에서만 구한다.
preprocess = ColumnTransformer([
    ('cat', Pipeline([
        ('fill', SimpleImputer(strategy='constant', fill_value='모름')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ]), cat_cols),
    ('num', StandardScaler(), num_cols),
])
pipe = Pipeline([('prep', preprocess), ('model', LGBMClassifier(random_state=42, verbose=-1))])
pipe.fit(X_tr, y_tr)

# 4. 임계값은 Valid 에서 정한 값을 그대로 쓴다.
#    (models.py 와 같은 방법으로 Valid 에서 다시 구해, 반올림하면 0.0019 인지 확인한다)
proba_va = pipe.predict_proba(X_va)[:, 1]
pos = np.sort(proba_va[y_va == 1])[::-1]
th = pos[int(np.ceil(0.95 * len(pos))) - 1]
assert round(th, 4) == 0.0019, f'Valid 임계값이 0.0019 가 아님: {th}'
print(f'Valid 에서 정한 임계값: {th:.6f} (반올림 0.0019)')

# 5. Test 평가 (딱 한 번)
proba_te = pipe.predict_proba(X_te)[:, 1]
pred_te = (proba_te >= th).astype(int)   # 확률이 임계값 이상이면 '먹으면 안 됨(p)'

tn, fp, fn, tp = confusion_matrix(y_te, pred_te, labels=[0, 1]).ravel()
print(f'Test 종 수: {test_df["species_id"].nunique()}')
print(f'Test 행 수: {len(test_df)}')
print(f'Test 독버섯 행 수: {tp + fn}  (식용 행 수: {tn + fp})')
print(f'잡아낸 독버섯 수: {tp}  (놓친 독버섯: {fn})')
print(f'Test 재현율: {tp / (tp + fn):.4f}')
print(f'Test 버려진 식용 비율: {fp / (tn + fp):.4f}  ({fp} / {tn + fp})')
print('Test 혼동행렬 (행=실제, 열=판정, 순서 e, p):')
print(pd.DataFrame([[tn, fp], [fn, tp]], index=['실제 e', '실제 p'], columns=['판정 e', '판정 p']))

# 5-1. 1차 판정 때와 혼동행렬이 똑같은지 확인 (다르면 여기서 멈춘다)
assert (tn, fp, fn, tp) == (43, 5605, 307, 6400), '혼동행렬이 1차 판정과 다름'
print('혼동행렬이 1차 판정과 같음')

# 5-2. Test 예측 결과를 한 줄씩 저장
result = pd.DataFrame({
    'species_id': test_df['species_id'],
    '실제 class': test_df['class'],
    '독버섯 확률': proba_te,
    '판정': np.where(pred_te == 1, 'p', 'e'),
})
result.to_csv('test_predictions.csv', index=False)
print(f'test_predictions.csv 저장 완료 ({len(result)}행)')

# 5-3. 예산 K: '먹어도 됨(e)' 더미에서 독버섯 확률이 가장 높은 K개를 전문가에게 보낸다
K = 4
pile = result[result['판정'] == 'e'].sort_values('독버섯 확률', ascending=False, kind='stable')
picked = pile.head(K)
found = (picked['실제 class'] == 'p').sum()
n_poison = (pile['실제 class'] == 'p').sum()
expected = K * n_poison / len(pile)   # 무작위로 K개 뽑을 때 기댓값 = K × (더미 속 독버섯 비율)
print(f"'먹어도 됨' 더미: {len(pile)}개 (독버섯 {n_poison}개, 비율 {n_poison / len(pile):.4f})")
print(f'감정 K={K}개 중 실제 독버섯: {found}개')
print(f'무작위 {K}개의 기댓값: {expected:.4f}개, 무작위 대비 {found / expected:.4f}배')
print(f'감정 후에도 남는 놓친 독버섯: {n_poison - found}개')
print(picked.to_string())
print('K번째와 K+1번째 확률:', pile['독버섯 확률'].iloc[K - 1], pile['독버섯 확률'].iloc[K])

# 5-4. 놓친 독버섯을 종별로 세고 종 이름 붙이기
#      primary_data.csv 의 행 번호(0부터)가 종 번호와 같다. (Train·Valid 138종으로 확인함)
primary = pd.read_csv('data/primary_data.csv', sep=';')
missed = pile[pile['실제 class'] == 'p'].groupby('species_id').size().rename('놓친 수').reset_index()
missed['종 전체 행 수'] = missed['species_id'].map(result['species_id'].value_counts())
missed['놓친 비율'] = (missed['놓친 수'] / missed['종 전체 행 수']).round(4)
missed = missed.merge(primary[['name', 'family', 'class']], left_on='species_id', right_index=True)
assert (missed['class'] == 'p').all(), '종 번호와 primary_data 행이 맞지 않음'
missed = missed.drop(columns='class').sort_values('놓친 수', ascending=False)
assert missed['놓친 수'].sum() == fn
print('놓친 독버섯 종별 표 (Test):')
print(missed.to_string(index=False))

# 6. 혼동행렬 그림 저장 (한글 글꼴 문제를 피하려고 그림 글자는 영어로)
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(np.array([[tn, fp], [fn, tp]]),
                       display_labels=['e (edible)', 'p (poison)']).plot(ax=ax, cmap='Blues', values_format='d')
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title(f'LightGBM, Test, threshold {th:.4f}')
fig.tight_layout()
fig.savefig('confusion_matrix_test.png', dpi=150)
print('confusion_matrix_test.png 저장 완료')
