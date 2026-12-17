import numpy as np
import pandas as pd

# 1. 원본 데이터 불러오기 (세미콜론으로 구분된 파일)
df = pd.read_csv('data/secondary_data.csv', sep=';')

# 2. 353행씩 한 종이므로, 행 번호를 353으로 나눈 몫으로 종 번호(0~172) 만들기
df['species_id'] = df.index // 353

# 3. 종마다 독버섯(p)인지 식용(e)인지 알아내기 (한 종 안에서는 정답이 모두 같아야 함)
species_class = df.groupby('species_id')['class'].agg(['nunique', 'first'])
assert (species_class['nunique'] == 1).all(), '한 종 안에 p와 e가 섞여 있음'
poison_sp = species_class.index[species_class['first'] == 'p'].to_numpy()
edible_sp = species_class.index[species_class['first'] == 'e'].to_numpy()

# 4. 독버섯 종과 식용 종을 '각각 따로' 섞어서 60 / 20 / 20 으로 나누기
#    → 세 분할 모두 독버섯 종 비율이 비슷해진다.
rng = np.random.RandomState(42)


def split_60_20_20(species):
    """종 번호 묶음을 섞은 뒤 60% / 20% / 나머지(약 20%)로 나눈다."""
    shuffled = rng.permutation(species)
    n_train = round(len(shuffled) * 0.6)
    n_valid = round(len(shuffled) * 0.2)
    return (shuffled[:n_train],
            shuffled[n_train:n_train + n_valid],
            shuffled[n_train + n_valid:])


p_tr, p_va, p_te = split_60_20_20(poison_sp)
e_tr, e_va, e_te = split_60_20_20(edible_sp)

# 독버섯 쪽과 식용 쪽을 합쳐서 최종 분할 만들기
train_sp = set(p_tr) | set(e_tr)
valid_sp = set(p_va) | set(e_va)
test_sp = set(p_te) | set(e_te)

# 5. 종 번호에 따라 데이터 나누기
#    주의: species_id 열은 '어느 종인지' 확인하려고 파일에 남겨 두는 것이다.
#    모델 입력 특성(X)을 만들 때는 반드시 species_id 를 빼야 한다.
#    (처음 보는 종을 맞히는 게 목표이므로 종 번호를 보면 안 된다.)
train_df = df[df['species_id'].isin(train_sp)].reset_index(drop=True)
valid_df = df[df['species_id'].isin(valid_sp)].reset_index(drop=True)
test_df = df[df['species_id'].isin(test_sp)].reset_index(drop=True)

# 6. data/ 폴더에 저장하기
train_df.to_csv('data/train.csv', index=False)
valid_df.to_csv('data/valid.csv', index=False)
test_df.to_csv('data/test.csv', index=False)


def show(name, sp_set, part_df):
    n_poison = part_df.groupby('species_id')['class'].first().eq('p').sum()
    print(f'{name}: {len(sp_set)}종, 독버섯 {n_poison}종, 독버섯 종 비율 {n_poison / len(sp_set):.3f}')


show('Train', train_sp, train_df)
show('Valid', valid_sp, valid_df)
print(f'Test : {len(test_sp)}종 (저장은 완료했고, 최종 판정 전까지 내용은 보지 않음)')
