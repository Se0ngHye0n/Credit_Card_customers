"""신용카드 고객 이탈 예측 프로젝트의 데이터 전처리 유틸리티 모듈.

모든 함수는 순수 함수(pure function)로 작성되어 입력으로 받은 DataFrame을
직접 수정하지 않고 새로운 객체를 반환한다. 이는 두 가지를 보장하기 위함이다.

1. Data Leakage 방지: train/test 분리(``split_data``)를 가장 먼저 수행하고,
   이후의 모든 전처리 단계(결측치 처리, 인코딩, 스케일링 등)는 train 데이터
   기준으로만 통계량을 계산하도록 설계할 수 있다. 이 모듈 자체는 train 통계량에
   의존하는 fit/transform 로직(평균 대체, 스케일링 등)을 포함하지 않으며, 그런
   로직은 03_feature_engineering.ipynb 등에서 train 데이터로만 학습(fit)한 뒤
   test 데이터에 적용(transform)하는 방식으로 별도 구현해야 한다.
2. 재사용성: 각 함수가 DataFrame(또는 Series)을 입력받아 DataFrame(또는 Series)을
   반환하므로, sklearn.preprocessing.FunctionTransformer로 감싸 Pipeline의
   구성 요소로 그대로 재사용할 수 있다.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------
# 프로젝트 공용 상수
# --------------------------------------------------------------------------
RAW_DATA_PATH = Path("data/raw/BankChurners.csv")
PROCESSED_DATA_DIR = Path("data/processed")

TARGET_COLUMN = "Attrition_Flag"
TARGET_MAPPING: Dict[str, int] = {
    "Existing Customer": 0,
    "Attrited Customer": 1,
}

# BankChurners 데이터셋에서 모델링에 사용하지 않는 컬럼.
# - CLIENTNUM: 고객 식별자로 예측에 무의미.
# - Naive_Bayes_Classifier_...: 데이터셋 배포자가 만든 예측 결과 컬럼으로,
#   실제 서비스 환경에서는 얻을 수 없는 정보이므로 사용 시 leakage가 된다.
COLUMNS_TO_DROP: List[str] = [
    "CLIENTNUM",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_"
    "Dependent_count_Education_Level_Months_Inactive_12_mon_1",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_"
    "Dependent_count_Education_Level_Months_Inactive_12_mon_2",
]


def load_data(filepath: Union[str, Path]) -> pd.DataFrame:
    """CSV 파일을 읽어 DataFrame으로 반환한다.

    Args:
        filepath: 읽어올 CSV 파일 경로.

    Returns:
        CSV 파일의 내용을 담은 DataFrame.

    Raises:
        FileNotFoundError: 지정한 경로에 파일이 존재하지 않을 경우.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {filepath}")
    return pd.read_csv(filepath)


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """컬럼별 결측치 개수를 계산한다.

    학습 목적이 아니라 진단(diagnostic) 목적의 함수이므로 DataFrame을
    변형하지 않고 결측치 개수만 반환한다.

    Args:
        df: 결측치를 확인할 DataFrame.

    Returns:
        인덱스는 컬럼명, 값은 결측치 개수인 Series. 결측치가 많은 순으로 정렬된다.
    """
    return df.isnull().sum().sort_values(ascending=False)


def check_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None) -> int:
    """중복된 행의 개수를 계산한다.

    Args:
        df: 중복 여부를 확인할 DataFrame.
        subset: 중복 판단 기준으로 사용할 컬럼 목록. None이면 모든 컬럼을 기준으로
            판단한다.

    Returns:
        중복된 행의 개수.
    """
    return int(df.duplicated(subset=subset).sum())


def drop_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """지정한 컬럼들을 제거한 새로운 DataFrame을 반환한다.

    Args:
        df: 원본 DataFrame.
        columns: 제거할 컬럼명 리스트.

    Returns:
        columns에 해당하는 컬럼이 제거된 새로운 DataFrame. 원본 df는 변경되지 않는다.
    """
    return df.drop(columns=columns, errors="ignore")


def encode_target(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    mapping: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """타겟 컬럼의 범주형 값을 정수로 인코딩한다.

    기본값으로 "Existing Customer" -> 0, "Attrited Customer" -> 1 매핑을 사용한다.
    타겟 컬럼은 클래스가 고정되어 있어 train 통계량에 의존하지 않으므로, 이 함수는
    train/test 어느 데이터에 적용해도 leakage를 일으키지 않는다.

    Args:
        df: 타겟 컬럼을 포함한 DataFrame.
        target_column: 인코딩할 타겟 컬럼명.
        mapping: 값 매핑 딕셔너리. None이면 모듈의 기본 TARGET_MAPPING을 사용한다.

    Returns:
        target_column이 정수로 인코딩된 새로운 DataFrame.

    Raises:
        KeyError: target_column이 df에 존재하지 않을 경우.
    """
    if target_column not in df.columns:
        raise KeyError(f"'{target_column}' 컬럼이 존재하지 않습니다.")

    mapping = mapping if mapping is not None else TARGET_MAPPING
    result = df.copy()
    result[target_column] = result[target_column].map(mapping)
    return result


def split_data(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    test_size: float = 0.2,
    random_state: int = 2542,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """DataFrame을 train/test로 분리한다.

    target_column을 기준으로 stratify를 적용하여 train/test의 클래스 비율을
    원본과 동일하게 유지한다. 이 함수는 전처리 파이프라인에서 가장 먼저
    호출되어야 하며, 이후의 모든 통계 기반 전처리는 반환된 train 데이터를
    기준으로만 수행해야 Data Leakage를 방지할 수 있다.

    Args:
        df: 분리할 전체 DataFrame.
        target_column: stratify 기준으로 사용할 타겟 컬럼명.
        test_size: 전체 데이터 중 test 데이터의 비율.
        random_state: 재현 가능한 분리를 위한 난수 시드.

    Returns:
        (train_df, test_df) 튜플.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_column],
    )
    return train_df, test_df


def separate_features_target(
    df: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> Tuple[pd.DataFrame, pd.Series]:
    """DataFrame을 특성(X)과 타겟(y)으로 분리한다.

    Args:
        df: 특성과 타겟을 모두 포함한 DataFrame.
        target_column: 타겟으로 분리할 컬럼명.

    Returns:
        (X, y) 튜플. X는 target_column을 제외한 DataFrame, y는 target_column의 Series.
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def save_processed_data(df: pd.DataFrame, filepath: Union[str, Path]) -> None:
    """전처리된 DataFrame을 CSV 파일로 저장한다.

    저장 경로의 상위 폴더가 존재하지 않으면 자동으로 생성한다.

    Args:
        df: 저장할 DataFrame.
        filepath: 저장할 CSV 파일 경로.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)


if __name__ == "__main__":
    # 1. 원본 데이터 로드
    raw_df = load_data(RAW_DATA_PATH)
    print(f"[1] 원본 데이터 크기: {raw_df.shape}")

    # 2. 데이터 품질 확인 (결측치 / 중복치)
    missing = check_missing_values(raw_df)
    n_duplicates = check_duplicates(raw_df)
    print(f"[2] 결측치가 있는 컬럼 수: {(missing > 0).sum()}")
    print(f"[2] 중복 행 개수: {n_duplicates}")

    # 3. 불필요한 컬럼 제거 (식별자, leakage 컬럼)
    df_dropped = drop_columns(raw_df, COLUMNS_TO_DROP)
    print(f"[3] 컬럼 제거 후 크기: {df_dropped.shape}")

    # 4. 타겟 인코딩 (클래스 고정값이므로 train/test 분리 전에 적용해도 안전)
    df_encoded = encode_target(df_dropped, target_column=TARGET_COLUMN)
    print(f"[4] 타겟 인코딩 분포:\n{df_encoded[TARGET_COLUMN].value_counts()}")

    # 5. train/test 분리 (stratify 적용) — 이후 단계는 train 기준으로만 수행
    train_df, test_df = split_data(
        df_encoded, target_column=TARGET_COLUMN, test_size=0.2, random_state=42
    )
    print(f"[5] train 크기: {train_df.shape}, test 크기: {test_df.shape}")

    # 6. 특성/타겟 분리
    X_train, y_train = separate_features_target(train_df, target_column=TARGET_COLUMN)
    X_test, y_test = separate_features_target(test_df, target_column=TARGET_COLUMN)
    print(f"[6] X_train: {X_train.shape}, X_test: {X_test.shape}")

    # 7. 전처리된 train/test 데이터 저장
    save_processed_data(train_df, PROCESSED_DATA_DIR / "train.csv")
    save_processed_data(test_df, PROCESSED_DATA_DIR / "test.csv")
    print(f"[7] 저장 완료: {PROCESSED_DATA_DIR}/train.csv, {PROCESSED_DATA_DIR}/test.csv")
