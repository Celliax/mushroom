# 처음 보는 종의 버섯, 먹으면 안 되는지 판별하기

겉모습만 보고 '먹으면 안 됨(p)'인지 판별합니다.
독버섯 재현율 0.95 이상을 지키면서 버려지는 식용 버섯을 줄이는 것이 목표입니다.

## 준비
Python 3.12에서 실행했습니다. `project/` 폴더에서 아래 명령을 실행합니다.

```bash
source ../venv/bin/activate
pip install -r ../requirements.txt
```

원본 데이터 `data/secondary_data.csv`와 `data/primary_data.csv`가 있어야 합니다.

## 실행 순서
| 순서 | 명령 | 하는 일 | 만드는 파일 |
|---|---|---|---|
| 1 | `python split_data.py` | 종 단위로 Train/Valid/Test 나누기 | `data/train.csv`, `data/valid.csv`, `data/test.csv` |
| 2 | `python eda.py` | 탐색 그래프 (Train만 사용) | `figures/eda_missing.png`, `figures/eda_cap_diameter.png` |
| 3 | `python baseline.py` | 기준선 2개 평가 | `scoreboard.csv` |
| 4 | `python models.py` | 모델 4개 비교, Valid로 임계값 찾기 | `scoreboard.csv` |
| 5 | `python final_test.py` | 최종 판정 (Test를 읽는 유일한 파일) | `test_predictions.csv`, `confusion_matrix_test.png` |
| 6 | `python plots.py` | 순위표, C 실험, 특성 중요도, 계수 그림 (Test는 읽지 않음) | `figures/scoreboard_valid_waste.png`, `figures/logreg_C_auc.png`, `figures/lgbm_importance.png`, `figures/logreg_coef.png` |

`final_test.py`의 결과를 보고 모델이나 임계값을 바꾸지 않습니다.

## matplotlib 실행 오류 해결 (macOS)
`Symbol not found: _XML_SetAllocTrackerActivationThreshold` 오류가 나면
macOS에 들어 있는 libexpat이 Homebrew Python과 맞지 않는 것입니다.
아래 명령을 먼저 실행한 뒤 같은 터미널에서 다시 실행합니다.

```bash
brew install expat   # 이미 있으면 생략
export DYLD_LIBRARY_PATH="$(brew --prefix expat)/lib"
```

`eda.py`와 `plots.py`의 한글 글꼴(AppleGothic)은 macOS용입니다.
