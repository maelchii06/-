import math
from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "expense_model.joblib"
DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset" / "expense_data.csv"

def read_number(prompt, minimum, maximum, is_int=False):
    while True:
        try:
            raw = input(prompt)
            value = int(raw) if is_int else float(raw)
        except ValueError:
            print("올바른 숫자를 입력해 주세요.")
            continue

        if not math.isfinite(value) or not minimum <= value <= maximum:
            print(f"{minimum:,}부터 {maximum:,}까지의 숫자를 입력해 주세요.")
        else:
            return value

def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(
            f"모델 파일이 없습니다: {MODEL_PATH}\n"
            "먼저 train_expense_model.py를 실행하여 모델을 생성해 주세요."
        )

    if not DATASET_PATH.is_file():
        raise SystemExit(f"비교용 데이터 파일이 없습니다: {DATASET_PATH}")

    model = joblib.load(MODEL_PATH)
    dataset = pd.read_csv(DATASET_PATH).dropna()
    average_expense = dataset["next_month_expense"].mean()

    print("<AI 기반 다음 달 생활비 정밀 예측기>")
    print("이번 달 카테고리별 지출 금액(원)을 입력하면 다음 달 예상 지출을 분석해 드립니다.\n")

    user_data = {
        "fixed_cost": read_number(
            "1. 월 고정 지출액 (월세, 관리비, 통신비, 구독료 등 / 원): ",
            0, 10000000
        ),
        "food_cost": read_number(
            "2. 월 식비 총액 (외식, 배달음식, 식재료비 포함 / 원): ",
            0, 10000000
        ),
        "shopping_cost": read_number(
            "3. 월 쇼핑 지출액 (의류, 뷰티, 잡화, 온라인쇼핑 총액 / 원): ",
            0, 10000000
        ),
        "cafe_snack_cost": read_number(
            "4. 월 카페/디저트/편의점 지출액 (원): ",
            0, 5000000
        ),
        "leisure_cost": read_number(
            "5. 월 여가/모임/문화생활 지출액 (술자리, 영화, 취미 등 / 원): ",
            0, 10000000
        ),
        "impulse_score": read_number(
            "6. 평소 충동구매 성향 점수 (1: 매우 계획적 ~ 5: 매우 충동적): ",
            1, 5, is_int=True
        ),
    }

    target_budget = read_number(
        "\n▶ 다음 달 목표 예산 금액 (원): ",
        0, 20000000
    )

    # 모델 예측 수행
    input_df = pd.DataFrame([user_data])
    predicted_expense = model.predict(input_df)[0]

    # 변동비 항목 중 가장 지출이 큰 카테고리 찾기
    variable_costs = {
        "식비(외식/배달)": user_data["food_cost"],
        "쇼핑비(의류/온라인)": user_data["shopping_cost"],
        "카페/간식비": user_data["cafe_snack_cost"],
        "여가/모임비": user_data["leisure_cost"],
    }
    top_category = max(variable_costs, key=variable_costs.get)
    top_amount = variable_costs[top_category]

    print("\n" + "=" * 52)
    print(f"■ 다음 달 예상 총지출액: 약 {predicted_expense:,.0f}원")

    # 1. 전체 데이터 평균과 비교
    diff_avg = predicted_expense - average_expense
    if diff_avg > 0:
        print(f"■ 소비 수준 진단: 전체 평균({average_expense:,.0f}원)보다 약 {diff_avg:,.0f}원 많음")
    else:
        print(f"■ 소비 수준 진단: 전체 평균({average_expense:,.0f}원)보다 약 {abs(diff_avg):,.0f}원 절약 중")

    # 2. 가장 비중이 큰 변동비 분석
    print(f"■ 최대 변동 지출 항목: [{top_category}] (월 {top_amount:,.0f}원)")

    # 3. 목표 예산 대비 진단 및 맞춤형 절약 가이드
    budget_diff = predicted_expense - target_budget
    if budget_diff > 0:
        print(f"\n[경고] 목표 예산보다 약 {budget_diff:,.0f}원 초과할 것으로 예측됩니다!")
        print(f"▶ AI 절약 솔루션:")
        print(f"  1) 가장 지출이 큰 '{top_category}' 예산을 20% 줄이면 약 {top_amount * 0.2:,.0f}원을 아낄 수 있습니다.")
        if user_data["impulse_score"] >= 3:
            print(f"  2) 현재 충동구매 성향({user_data['impulse_score']}점)이 높습니다. 장바구니 24시간 보류 규칙을 적용해 보세요.")
    else:
        print(f"\n[양호] 목표 예산 내에서 약 {abs(budget_diff):,.0f}원의 여유 자금이 남을 예정입니다!")
    print("=" * 52)

if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
