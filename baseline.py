import os
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# 1. Train, Valid 데이터만 불러오기 (test.csv는 절대 읽지 않음)
train_df = pd.read_csv('data/train.csv', low_memory=False)
valid_df = pd.read_csv('data/valid.csv', low_memory=False)

y_tr = (train_df['class'] == 'p').astype(int)
y_va = (valid_df['class'] == 'p').astype(int)


def eval_metrics(y_true, y_pred):
    """정밀도, 재현율, F1, 버려지는 식용 버섯 비율(FPR)을 계산한다."""
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    # 식용(0)인데 독버섯(1)으로 잘못 판정해 버린 비율
    edible_mask = (y_true == 0)
    wasted_edible = (y_pred[edible_mask] == 1).mean()
    return prec, rec, f1, wasted_edible


# 2. 기준선 1: 아무것도 안 함 (전부 독버섯 p=1 로 판정)
pred_all_p_tr = pd.Series(1, index=train_df.index)
pred_all_p_va = pd.Series(1, index=valid_df.index)

# 3. 기준선 2: 사람 규칙 (화려한 색의 갓이면 독버섯으로 판정)
# 빨강(e), 주황(o), 노랑(y), 초록(r), 분홍(p), 보라(u)
bright_colors = {'e', 'o', 'y', 'r', 'p', 'u'}
pred_rule_tr = train_df['cap-color'].isin(bright_colors).astype(int)
pred_rule_va = valid_df['cap-color'].isin(bright_colors).astype(int)

results = []
for name, setting, p_tr, p_va in [
    ('아무것도 안 함', '전부 독버섯(p) 판정', pred_all_p_tr, pred_all_p_va),
    ('사람 규칙', '화려한 갓 색(e,o,y,r,p,u)->p', pred_rule_tr, pred_rule_va),
]:
    tr_p, tr_r, tr_f1, tr_w = eval_metrics(y_tr, p_tr)
    va_p, va_r, va_f1, va_w = eval_metrics(y_va, p_va)
    # AUC: 독버섯에 더 높은 점수를 주는지 보는 값 (0.5 = 찍기 수준, 1.0 = 완벽)
    # 기준선은 점수가 0/1 뿐이라 판정 결과를 그대로 점수로 쓴다.
    # '전부 p' 는 모두 같은 점수라서 순서를 매길 수 없으므로 AUC 가 0.5 가 된다.
    tr_auc = roc_auc_score(y_tr, p_tr)
    va_auc = roc_auc_score(y_va, p_va)
    print(f'[{name}]')
    print(f'  Train -> 정밀도: {tr_p:.4f}, 재현율: {tr_r:.4f}, F1: {tr_f1:.4f}, 버려지는 식용: {tr_w:.4f}, AUC: {tr_auc:.4f}')
    print(f'  Valid -> 정밀도: {va_p:.4f}, 재현율: {va_r:.4f}, F1: {va_f1:.4f}, 버려지는 식용: {va_w:.4f}, AUC: {va_auc:.4f}')
    results.append({
        '모델': name,
        '설정': setting,
        '분할 방식': '종 단위, 독·식용 따로 (104/34/35)',
        'Train 점수': f'재현율 {tr_r:.4f} / 버림 {tr_w:.4f}',
        'Valid 점수': f'재현율 {va_r:.4f} / 버림 {va_w:.4f}',
        'Train AUC': f'{tr_auc:.4f}',
        'Valid AUC': f'{va_auc:.4f}',
    })

# 4. scoreboard.csv 에 기록 남기기
#    같은 이름의 모델 줄이 이미 있으면 지우고 새로 적는다 (다시 실행해도 줄이 겹치지 않게)
sb_path = 'scoreboard.csv'
sb_df = pd.DataFrame(results)
if os.path.exists(sb_path):
    old = pd.read_csv(sb_path, dtype=str)
    old = old[~old['모델'].isin(sb_df['모델'])]
    sb_df = pd.concat([sb_df, old], ignore_index=True)
sb_df.to_csv(sb_path, index=False)
print('scoreboard.csv 저장 완료')
