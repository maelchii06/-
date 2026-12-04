from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_PATH = SCRIPT_DIR.parent / "dataset" / "expense_data.csv"
MODEL_PATH = SCRIPT_DIR.parent / "models" / "expense_model.joblib"

# 1. 디테일한 금액 기반 가계부 데이터셋 생성 (500명 데이터)
DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
np.random.seed(42)
n_samples = 500

fixed_cost = np.random.randint(30, 120, n_samples) * 10000          # 월 고정비 (월세, 관리비, 통신비 등)
food_cost = np.random.randint(15, 60, n_samples) * 10000            # 월 식비 (외식, 배달, 장보기 금액)
shopping_cost = np.random.randint(0, 50, n_samples) * 10000         # 월 쇼핑 지출액 (의류, 뷰티, 온라인쇼핑 금액)
cafe_snack_cost = np.random.randint(1, 20, n_samples) * 10000       # 월 카페/간식/편의점 지출액
leisure_cost = np.random.randint(5, 40, n_samples) * 10000          # 월 여가/모임/문화생활 지출액
impulse_score = np.random.randint(1, 6, n_samples)                  # 평소 충동구매 성향 (1점: 매우 계획적 ~ 5점: 매우 충동적)

# 다음 달 총지출액(target) 생성 로직:
# 고정비는 그대로 유지되나, 변동비(식비/쇼핑/여가)는 충동구매 성향에 따라 다음 달에 5~25% 가량 증감하는 현실 패턴 반영
noise = np.random.normal(0, 25000, n_samples)
next_month_expense = (
    fixed_cost * 1.0
    + food_cost * 1.05
    + shopping_cost * (0.9 + impulse_score * 0.06)
    + cafe_snack_cost * 1.02
    + leisure_cost * 1.08
    + (impulse_score * 15000)
    + noise
)

sample_df = pd.DataFrame({
    "next_month_expense": next_month_expense.round(-2),
    "fixed_cost": fixed_cost,
    "food_cost": food_cost,
    "shopping_cost": shopping_cost,
    "cafe_snack_cost": cafe_snack_cost,
    "leisure_cost": leisure_cost,
    "impulse_score": impulse_score,
})
sample_df.to_csv(DATASET_PATH, index=False)
print(f"데이터셋 생성 완료: {DATASET_PATH}")

# 2. 데이터 로드 및 전처리
df = pd.read_csv(DATASET_PATH)
numeric_columns = list(sample_df.columns)
df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=numeric_columns)

features = [
    "fixed_cost",
    "food_cost",
    "shopping_cost",
    "cafe_snack_cost",
    "leisure_cost",
    "impulse_score",
]
X = df[features]
y = df["next_month_expense"]

# 3. 학습/테스트 데이터 분할 (8:2) 및 모델 학습
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

model = LinearRegression()
model.fit(X_train, y_train)

# 4. 모델 평가 및 정확도(R²) 검증
predictions = model.predict(X_test)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("-" * 40)
print(f"평균 제곱근 오차(RMSE): {rmse:,.0f}원")
print(f"모델 설명력/정확도(R²): {r2:.3f} ({r2 * 100:.1f}%)")
print("-" * 40)

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"모델 저장 완료: {MODEL_PATH}")
