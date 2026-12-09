from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split

DEFAULT_DATA_PATH = Path("data/processed/us_accidents_fused_multimodal.csv")
TARGET_COL = "reported_duration_minutes"


def resolve_data_path(data_path: Path = DEFAULT_DATA_PATH) -> Path:
    """Resolve data path whether invoked from project root or src/."""
    if data_path.exists():
        return data_path
    project_root = Path(__file__).resolve().parent.parent
    candidate = project_root / data_path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Could not find '{data_path}' from '{Path.cwd()}' or '{project_root}'."
    )


def show_sample_predictions(
    data_path: Path = DEFAULT_DATA_PATH,
    n_samples: int = 3,
    random_state: int = 42,
    sample_seed: int = 99,
) -> None:
    resolved_path = resolve_data_path(data_path)
    print(
        f"Loading '{resolved_path.name}' and training CatBoost MultiQuantile model..."
    )

    df_fused = pd.read_csv(resolved_path)
    if TARGET_COL not in df_fused.columns:
        raise KeyError(f"Target column '{TARGET_COL}' not found in dataset.")

    df_fused = df_fused[df_fused[TARGET_COL] > 0].copy()
    if len(df_fused) < 10:
        raise ValueError("Not enough positive duration rows to train and sample.")

    y = df_fused[TARGET_COL]
    drop_cols = [col for col in [TARGET_COL, "ID"] if col in df_fused.columns]
    X_fused = df_fused.drop(columns=drop_cols).select_dtypes(include=[np.number])

    if X_fused.empty:
        raise ValueError("No numeric feature columns available after filtering.")

    X_train, X_test, y_train, y_test = train_test_split(
        X_fused, y, test_size=0.2, random_state=random_state
    )

    cat_quant = CatBoostRegressor(
        loss_function="MultiQuantile:alpha=0.1,0.5,0.9",
        iterations=300,
        learning_rate=0.08,
        depth=6,
        random_seed=random_state,
        verbose=0,
    )
    cat_quant.fit(X_train, y_train)

    actual_samples = min(n_samples, len(X_test))
    print(f"\n=== MODEL PREDICTIONS FOR {actual_samples} RANDOM CRASHES ===")

    sample_X = X_test.sample(n=actual_samples, random_state=sample_seed)
    sample_y = y_test.loc[sample_X.index]

    # Shape is (n_samples, 3) corresponding to alpha = 0.1, 0.5, 0.9
    predictions = np.asarray(cat_quant.predict(sample_X), dtype=float)
    predictions = np.maximum(0.0, predictions)
    # Enforce monotonic quantiles (q10 <= q50 <= q90) in case of noisy low-iteration splits
    predictions = np.sort(predictions, axis=1)

    for i in range(actual_samples):
        actual_time = float(sample_y.iloc[i])
        optimistic, expected, conservative = predictions[i]

        print(f"\nCrash #{i + 1}:")
        print(f"  -> ACTUAL Clearance Time:  {actual_time:.1f} minutes")
        print("  -> MODEL PREDICTION WINDOW:")
        print(f"       Optimistic (10%):   {optimistic:.1f} minutes")
        print(f"       Expected (50%):     {expected:.1f} minutes")
        print(f"       Conservative (90%): {conservative:.1f} minutes")


if __name__ == "__main__":
    show_sample_predictions()