from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

sys.path.insert(0, str(BACKEND_DIR))

from ml.model import GasPriceModel
from ml.feature_engineering import FeatureEngineer
from ml.baselines import BaselineFactory
from ml.markers import MarkerStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

EVAL_STEP = 5
MAX_HORIZON = 24
BUCKETS_PER_HOUR = 12


def safe_mean(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size > 0 else float("nan")


def safe_median(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size > 0 else float("nan")


def safe_r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    return float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan")


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]))) if mask.any() else float("nan")


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2))) if mask.any() else float("nan")


def median_ae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.median(np.abs(y_true[mask] - y_pred[mask]))) if mask.any() else float("nan")


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true != 0)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def smape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (denom > 1e-12)
    if not mask.any():
        return float("nan")
    return float(np.mean(2.0 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask]) * 100)


def skill_score(model_mae: float, naive_mae: float) -> float:
    if naive_mae > 0 and np.isfinite(naive_mae):
        return float(1 - model_mae / naive_mae)
    return float("nan")


def bias(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(y_pred[mask] - y_true[mask])) if mask.any() else float("nan")


def p90_ae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.quantile(np.abs(y_true[mask] - y_pred[mask]), 0.90)) if mask.any() else float("nan")


def interval_coverage(y_true, y_lower, y_upper) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_lower = np.asarray(y_lower, dtype=float)
    y_upper = np.asarray(y_upper, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_lower) & np.isfinite(y_upper)
    if not mask.any():
        return float("nan")
    return float(np.mean((y_true[mask] >= y_lower[mask]) & (y_true[mask] <= y_upper[mask])))


def topk_hit(pred_values, true_best_idx: int, k: int) -> int:
    pred_values = np.asarray(pred_values, dtype=float)
    return int(true_best_idx in np.argsort(pred_values)[:k])


def mean_rank_of_true_best(pred_values, true_best_idx: int) -> float:
    pred_values = np.asarray(pred_values, dtype=float)
    order = np.argsort(pred_values)
    rank = np.where(order == true_best_idx)[0]
    return float(rank[0] + 1) if len(rank) > 0 else float("nan")


def tolerant_hit(true_values: np.ndarray, chosen_idx: int, tol: float) -> int:
    true_values = np.asarray(true_values, dtype=float)
    if len(true_values) == 0 or not np.isfinite(true_values).all():
        return 0
    return int(true_values[chosen_idx] <= true_values.min() * (1.0 + tol))


def tolerant_topk_hit(pred_values: np.ndarray, true_values: np.ndarray, k: int, tol: float) -> int:
    pred_values = np.asarray(pred_values, dtype=float)
    true_values = np.asarray(true_values, dtype=float)
    if len(true_values) == 0 or not np.isfinite(true_values).all():
        return 0
    true_min = float(true_values.min())
    acceptable = set(np.where(true_values <= true_min * (1.0 + tol))[0])
    topk = set(np.argsort(pred_values)[:k])
    return int(len(acceptable & topk) > 0)


def compute_hour_tolerance(true_hour_matrix: np.ndarray, percentile: float = 50, rel_factor: float = 0.15) -> float:
    valid_rows = ~np.isnan(true_hour_matrix).any(axis=1)
    mat = true_hour_matrix[valid_rows]
    if len(mat) == 0:
        return 0.05
    spreads = mat.max(axis=1) - mat.min(axis=1)
    spread_value = float(np.percentile(spreads, percentile))
    min_value = float(np.median(mat.min(axis=1)))
    tol_gwei = spread_value * rel_factor
    tol_rel = tol_gwei / (min_value + 1e-9)
    return float(np.clip(tol_rel, 0.01, 0.30))


def compute_bucket_tolerance(true_bucket_tensor: np.ndarray, percentile: float = 50, rel_factor: float = 0.15) -> Tuple[float, float]:
    valid = ~np.isnan(true_bucket_tensor).any(axis=(1, 2))
    mat = true_bucket_tensor[valid]
    if len(mat) == 0:
        return 0.05, 0.05
    spreads = mat.max(axis=2) - mat.min(axis=2)
    spread_value = float(np.percentile(spreads, percentile))
    min_value = float(np.median(mat.min(axis=(1, 2))))
    tol_gwei = spread_value * rel_factor
    tol_rel = tol_gwei / (min_value + 1e-9)
    return float(tol_gwei), float(np.clip(tol_rel, 0.005, 0.20))


def build_true_hour_matrix(gas: np.ndarray, total: int, max_horizon: int = MAX_HORIZON) -> np.ndarray:
    out = np.full((total, max_horizon), np.nan, dtype=float)
    for i in range(total):
        row = []
        ok = True
        for h in range(1, max_horizon + 1):
            start = i + h * 60
            end = i + h * 60 + 60
            if end > total:
                ok = False
                break
            row.append(float(np.min(gas[start:end])))
        if ok:
            out[i, :] = row
    return out


def build_true_bucket_tensor(gas: np.ndarray, total: int, max_horizon: int = MAX_HORIZON) -> np.ndarray:
    out = np.full((total, max_horizon, BUCKETS_PER_HOUR), np.nan, dtype=float)
    for i in range(total):
        for h in range(1, max_horizon + 1):
            hour_start = i + h * 60
            if hour_start + 60 > total:
                break
            vals = []
            ok = True
            for b in range(BUCKETS_PER_HOUR):
                start = hour_start + b * 5
                end = hour_start + b * 5 + 5
                if end > total:
                    ok = False
                    break
                vals.append(float(np.min(gas[start:end])))
            if ok:
                out[i, h - 1, :] = vals
    return out


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "datetime" not in df.columns:
        if "timestamp" not in df.columns:
            raise ValueError("Нет колонок datetime или timestamp")
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
    else:
        df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    if "network" not in df.columns:
        df["network"] = "ethereum"
    if "utilization" not in df.columns:
        if "gas_used" not in df.columns or "gas_limit" not in df.columns:
            raise ValueError("Нет gas_used и gas_limit для расчёта utilization")
        df["utilization"] = df["gas_used"] / df["gas_limit"]
    if "gas_price_gwei" not in df.columns:
        if "base_fee_per_gas" not in df.columns:
            raise ValueError("Нет gas_price_gwei или base_fee_per_gas")
        df["gas_price_gwei"] = df["base_fee_per_gas"] / 1e9
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], unit="s")
        df["block_interval_sec"] = ts.diff().dt.total_seconds().fillna(12).clip(1, 120)
    df["gas_price_gwei"] = pd.to_numeric(df["gas_price_gwei"], errors="coerce")
    df["utilization"] = pd.to_numeric(df["utilization"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["datetime", "gas_price_gwei", "utilization"])
    return df.reset_index(drop=True)


def load_history() -> pd.DataFrame:
    hist_files = sorted(DATA_DIR.glob("ethereum_historical_*.csv"), reverse=True)
    if not hist_files:
        raise FileNotFoundError(f"Нет исторических данных в {DATA_DIR}")
    df = pd.read_csv(hist_files[0])
    print(f"Загружено {len(df)} строк из {hist_files[0].name}")
    df = prepare_dataframe(df)
    cutoff_date = df["datetime"].max() - pd.DateOffset(months=12)
    df = df[df["datetime"] >= cutoff_date].reset_index(drop=True)
    q_low = float(df["gas_price_gwei"].quantile(0.001))
    q_high = float(df["gas_price_gwei"].quantile(0.999))
    df["gas_price_gwei"] = df["gas_price_gwei"].clip(q_low, q_high)
    print(f"Диапазон дат: {df['datetime'].min()} — {df['datetime'].max()}")
    print(f"Диапазон цены газа: {df['gas_price_gwei'].min():.6f} — {df['gas_price_gwei'].max():.6f} gwei")
    return df


def load_markers() -> pd.DataFrame | None:
    markers_path = DATA_DIR / "external_markers.csv"
    if not markers_path.exists():
        print("Файл маркеров не найден, продолжаем без них.")
        return None
    return MarkerStore(markers_path).load()


def check_model_files() -> None:
    model_file = MODELS_DIR / "ethereum_model.joblib"
    if not model_file.exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {model_file}\n"
            f"Запустите: python scripts/initial_setup.py"
        )


def print_hour_regression_metrics(per_hour_rows: Dict[int, List[Dict[str, float]]]) -> None:
    print("\nПОЧАСОВЫЕ МЕТРИКИ РЕГРЕССИИ")
    print("-" * 128)
    print(
        f"{'h':>3} {'N':>6} {'MAE':>10} {'RMSE':>10} {'MedAE':>10} "
        f"{'MAPE%':>10} {'sMAPE%':>10} {'R2':>9} {'Bias':>10} {'P90AE':>10} "
        f"{'Cover':>8} {'Naive_MAE':>12} {'Skill':>10}"
    )
    print("-" * 128)

    agg = {k: [] for k in ["maes", "rmses", "medaes", "mapes", "smapes", "r2s", "biases", "p90s", "covers", "naives", "skills"]}

    for h in range(1, MAX_HORIZON + 1):
        rows = per_hour_rows.get(h, [])
        y_true = np.asarray([r["true"] for r in rows], dtype=float)
        y_pred = np.asarray([r["pred"] for r in rows], dtype=float)
        y_now = np.asarray([r["now"] for r in rows], dtype=float)
        y_low = np.asarray([r["lower"] for r in rows], dtype=float)
        y_up = np.asarray([r["upper"] for r in rows], dtype=float)

        h_mae = mae(y_true, y_pred)
        h_rmse = rmse(y_true, y_pred)
        h_medae = median_ae(y_true, y_pred)
        h_mape = mape(y_true, y_pred)
        h_smape = smape(y_true, y_pred)
        h_r2 = safe_r2(y_true, y_pred)
        h_bias = bias(y_true, y_pred)
        h_p90 = p90_ae(y_true, y_pred)
        h_cover = interval_coverage(y_true, y_low, y_up)
        h_naive = mae(y_true, y_now)
        h_skill = skill_score(h_mae, h_naive)

        for key, value in zip(agg.keys(), [h_mae, h_rmse, h_medae, h_mape, h_smape, h_r2, h_bias, h_p90, h_cover, h_naive, h_skill]):
            agg[key].append(value)

        print(
            f"{h:>3} {len(rows):>6} {h_mae:>10.4f} {h_rmse:>10.4f} "
            f"{h_medae:>10.4f} {h_mape:>10.2f} {h_smape:>10.2f} "
            f"{h_r2:>9.3f} {h_bias:>10.4f} {h_p90:>10.4f} "
            f"{h_cover:>8.3f} {h_naive:>12.4f} {h_skill:>10.3f}"
        )

    print("-" * 128)
    print(
        f"{'AVG':>3} {'':>6} "
        f"{safe_mean(agg['maes']):>10.4f} {safe_mean(agg['rmses']):>10.4f} "
        f"{safe_mean(agg['medaes']):>10.4f} {safe_mean(agg['mapes']):>10.2f} "
        f"{safe_mean(agg['smapes']):>10.2f} {safe_mean(agg['r2s']):>9.3f} "
        f"{safe_mean(agg['biases']):>10.4f} {safe_mean(agg['p90s']):>10.4f} "
        f"{safe_mean(agg['covers']):>8.3f} {safe_mean(agg['naives']):>12.4f} "
        f"{safe_mean(agg['skills']):>10.3f}"
    )


def main() -> None:
    print("=" * 88)
    print("FORWARD TEST")
    print("=" * 88)

    check_model_files()

    df = load_history()
    markers_df = load_markers()

    print("Загрузка модели...")
    model = GasPriceModel(model_kind="lightgbm", autoload=True)

    if "ethereum" not in model.hour_model:
        raise RuntimeError("Модель загружена, но hour_model['ethereum'] отсутствует.\nЗапустите: python scripts/initial_setup.py")

    if "ethereum" not in model.bucket_model:
        raise RuntimeError("Модель загружена, но bucket_model['ethereum'] отсутствует.\nЗапустите: python scripts/initial_setup.py")

    engineer = FeatureEngineer()

    print("Построение признаков...")
    minute_df = engineer.aggregate_to_minutes(df)
    minute_df = engineer.attach_external_markers(minute_df, markers_df)
    feat_df = engineer.create_features(minute_df)

    if feat_df.empty:
        raise ValueError("Пустой датафрейм признаков")

    gas = feat_df["gas_price_gwei"].values.astype(float)
    total = len(feat_df)
    print(f"Минутных строк: {total}")

    test_size = 48 * 60
    future_need = 24 * 60 + 60

    if total <= test_size + future_need + 100:
        raise ValueError(f"Недостаточно данных. Нужно > {test_size + future_need + 100}, есть {total}.")

    print("Вычисление эталонных значений...")
    true_hour_matrix = build_true_hour_matrix(gas, total, MAX_HORIZON)
    true_bucket_tensor = build_true_bucket_tensor(gas, total, MAX_HORIZON)

    hour_tol_rel = compute_hour_tolerance(true_hour_matrix)
    bucket_tol_gwei, bucket_tol_rel = compute_bucket_tolerance(true_bucket_tensor)

    print(f"Допуск (час):   {hour_tol_rel:.4f} ({hour_tol_rel * 100:.2f}%)")
    print(f"Допуск (бакет): {bucket_tol_gwei:.6f} gwei ({bucket_tol_rel * 100:.2f}%)")

    train_cut = total - test_size
    start_idx = train_cut
    end_idx = total - future_need
    eval_indices = list(range(start_idx, end_idx, EVAL_STEP))

    print(f"Точек оценки: {len(eval_indices)}")
    print(f"Диапазон дат: {feat_df.iloc[start_idx]['datetime']} -> {feat_df.iloc[end_idx - 1]['datetime']}")

    per_hour_rows: Dict[int, List[Dict[str, float]]] = {h: [] for h in range(1, MAX_HORIZON + 1)}
    n_samples = 0

    best_hour_hit = best_hour_top3 = best_hour_top5 = 0
    tol_hour_hit = tol_hour_top3 = 0
    hour_regret = []
    hour_regret_weighted = []
    hour_true_best_rank = []
    persistence_hour_regret = []
    eip_hour_regret = []
    selected_hour_abs_err = []

    chosen_hour_bucket_hit = chosen_hour_bucket_top3 = 0
    tol_bucket_hit = tol_bucket_top3 = 0
    bucket_regret_in_chosen_hour = []
    bucket_regret_weighted = []
    bucket_true_best_rank = []
    selected_bucket_abs_err = []

    global_pipeline_hit_strict = global_pipeline_hit_tolerant = 0
    global_pipeline_top3_strict = global_pipeline_top3_tolerant = 0
    global_regret = []

    print("Запуск форвард-теста...")

    for counter, i in enumerate(eval_indices, start=1):
        if counter % 25 == 0:
            print(f"  {counter}/{len(eval_indices)}...")

        context = feat_df.iloc[:i + 1]
        true_hours = true_hour_matrix[i]

        if np.isnan(true_hours).any():
            continue

        hour_pred = model.predict_hourly_minima("ethereum", context)
        pred_curve = hour_pred["curve"]

        pred_hour_vals = np.asarray([x["predicted_min_gwei"] for x in pred_curve], dtype=float)
        pred_hour_scores = np.asarray([x.get("decision_score", x["predicted_min_gwei"]) for x in pred_curve], dtype=float)
        pred_hour_lower = np.asarray([x.get("lower", x["predicted_min_gwei"]) for x in pred_curve], dtype=float)
        pred_hour_upper = np.asarray([x.get("upper", x["predicted_min_gwei"]) for x in pred_curve], dtype=float)

        if len(pred_hour_vals) != MAX_HORIZON:
            continue

        for h in range(1, MAX_HORIZON + 1):
            per_hour_rows[h].append({
                "true": float(true_hours[h - 1]),
                "pred": float(pred_hour_vals[h - 1]),
                "lower": float(pred_hour_lower[h - 1]),
                "upper": float(pred_hour_upper[h - 1]),
                "now": float(gas[i]),
            })

        pred_best_hour_idx = int(np.argmin(pred_hour_scores))
        true_best_hour_idx = int(np.argmin(true_hours))
        pred_best_hour = pred_best_hour_idx + 1

        best_hour_hit += int(pred_best_hour_idx == true_best_hour_idx)
        best_hour_top3 += topk_hit(pred_hour_scores, true_best_hour_idx, 3)
        best_hour_top5 += topk_hit(pred_hour_scores, true_best_hour_idx, 5)
        hour_true_best_rank.append(mean_rank_of_true_best(pred_hour_scores, true_best_hour_idx))
        tol_hour_hit += tolerant_hit(true_hours, pred_best_hour_idx, hour_tol_rel)
        tol_hour_top3 += tolerant_topk_hit(pred_hour_scores, true_hours, 3, hour_tol_rel)

        hour_reg = float(true_hours[pred_best_hour_idx] - true_hours[true_best_hour_idx])
        hour_regret.append(hour_reg)
        hour_regret_weighted.append(hour_reg / (true_hours[true_best_hour_idx] + 1e-9))
        selected_hour_abs_err.append(abs(pred_hour_vals[pred_best_hour_idx] - true_hours[pred_best_hour_idx]))

        gas_now = float(gas[i])
        util_now = float(feat_df.iloc[i]["utilization"])

        persistence = BaselineFactory.persistence_hourly_min(gas_now, list(range(1, MAX_HORIZON + 1)))
        eip = BaselineFactory.eip1559_hourly_min(gas_now, util_now, list(range(1, MAX_HORIZON + 1)))

        p_vals = np.asarray([persistence[h] for h in range(1, MAX_HORIZON + 1)], dtype=float)
        e_vals = np.asarray([eip[h] for h in range(1, MAX_HORIZON + 1)], dtype=float)

        persistence_hour_regret.append(float(true_hours[int(np.argmin(p_vals))] - true_hours[true_best_hour_idx]))
        eip_hour_regret.append(float(true_hours[int(np.argmin(e_vals))] - true_hours[true_best_hour_idx]))

        all_bucket_preds: Dict[int, np.ndarray] = {}
        all_bucket_scores: Dict[int, np.ndarray] = {}

        for h in range(1, MAX_HORIZON + 1):
            bpred = model.predict_buckets_for_hour("ethereum", context, h)
            vals = np.asarray([x["predicted_min_gwei"] for x in bpred["buckets"]], dtype=float)
            scores = np.asarray([x.get("decision_score", x["predicted_min_gwei"]) for x in bpred["buckets"]], dtype=float)
            if len(vals) != BUCKETS_PER_HOUR:
                break
            all_bucket_preds[h] = vals
            all_bucket_scores[h] = scores

        if len(all_bucket_preds) != MAX_HORIZON:
            continue

        true_buckets = true_bucket_tensor[i, pred_best_hour - 1, :]
        if np.isnan(true_buckets).any():
            continue

        pred_bucket_vals = all_bucket_preds[pred_best_hour]
        pred_bucket_scores = all_bucket_scores[pred_best_hour]

        pred_best_buck_idx = int(np.argmin(pred_bucket_scores))
        true_best_buck_idx = int(np.argmin(true_buckets))

        chosen_hour_bucket_hit += int(pred_best_buck_idx == true_best_buck_idx)
        chosen_hour_bucket_top3 += topk_hit(pred_bucket_scores, true_best_buck_idx, 3)
        bucket_true_best_rank.append(mean_rank_of_true_best(pred_bucket_scores, true_best_buck_idx))
        tol_bucket_hit += tolerant_hit(true_buckets, pred_best_buck_idx, bucket_tol_rel)
        tol_bucket_top3 += tolerant_topk_hit(pred_bucket_scores, true_buckets, 3, bucket_tol_rel)

        buck_reg = float(true_buckets[pred_best_buck_idx] - true_buckets[true_best_buck_idx])
        bucket_regret_in_chosen_hour.append(buck_reg)
        bucket_regret_weighted.append(buck_reg / (true_buckets[true_best_buck_idx] + 1e-9))
        selected_bucket_abs_err.append(abs(pred_bucket_vals[pred_best_buck_idx] - true_buckets[pred_best_buck_idx]))

        true_global = true_bucket_tensor[i].reshape(-1)
        if np.isnan(true_global).any():
            continue

        pred_global_idx = pred_best_hour_idx * BUCKETS_PER_HOUR + pred_best_buck_idx
        true_global_idx = int(np.argmin(true_global))
        pred_global = np.full_like(true_global, fill_value=np.inf, dtype=float)
        pred_global[pred_global_idx] = 0.0

        global_pipeline_hit_strict += int(pred_global_idx == true_global_idx)
        global_pipeline_top3_strict += topk_hit(pred_global, true_global_idx, 3)
        global_pipeline_hit_tolerant += tolerant_hit(true_global, pred_global_idx, bucket_tol_rel)
        global_pipeline_top3_tolerant += tolerant_topk_hit(pred_global, true_global, 3, bucket_tol_rel)
        global_regret.append(float(true_global[pred_global_idx] - true_global[true_global_idx]))

        n_samples += 1

    print_hour_regression_metrics(per_hour_rows)

    print("\nМЕТРИКИ ПРОДУКТА")
    print("=" * 88)
    print(f"Шаг оценки:                                {EVAL_STEP}")
    print(f"Допуск (час):                              {hour_tol_rel:.4f} ({hour_tol_rel * 100:.2f}%)")
    print(f"Допуск (бакет, gwei):                      {bucket_tol_gwei:.6f}")
    print(f"Допуск (бакет, отн.):                      {bucket_tol_rel:.4f} ({bucket_tol_rel * 100:.2f}%)")
    print(f"Валидных точек оценки:                     {n_samples}")

    if n_samples == 0:
        print("Нет валидных точек")
        return

    w = 50
    print("\nВЫБОР ЧАСА")
    print("-" * 88)
    print(f"{'Метрика':<{w}} {'Строгий':>10}  {'Допустимый':>10}")
    print("-" * 88)
    print(f"{'Точное попадание':<{w}} {best_hour_hit / n_samples:>10.3f}  {tol_hour_hit / n_samples:>10.3f}")
    print(f"{'Top-3':<{w}} {best_hour_top3 / n_samples:>10.3f}  {tol_hour_top3 / n_samples:>10.3f}")
    print(f"{'Top-5':<{w}} {best_hour_top5 / n_samples:>10.3f}  {'—':>10}")
    print(f"{'Средний ранг лучшего часа':<{w}} {safe_mean(hour_true_best_rank):>10.3f}  {'—':>10}")
    print(f"{'Средний regret (gwei)':<{w}} {safe_mean(hour_regret):>10.6f}  {'—':>10}")
    print(f"{'Средний regret (отн.)':<{w}} {safe_mean(hour_regret_weighted):>10.6f}  {'—':>10}")
    print(f"{'Абс. ошибка выбранного часа (gwei)':<{w}} {safe_mean(selected_hour_abs_err):>10.6f}  {'—':>10}")
    print(f"{'Regret persistence (gwei)':<{w}} {safe_mean(persistence_hour_regret):>10.6f}  {'—':>10}")
    print(f"{'Regret EIP baseline (gwei)':<{w}} {safe_mean(eip_hour_regret):>10.6f}  {'—':>10}")

    print("\nВЫБОР БАКЕТА (выбранный час)")
    print("-" * 88)
    print(f"{'Метрика':<{w}} {'Строгий':>10}  {'Допустимый':>10}")
    print("-" * 88)
    print(f"{'Точное попадание':<{w}} {chosen_hour_bucket_hit / n_samples:>10.3f}  {tol_bucket_hit / n_samples:>10.3f}")
    print(f"{'Top-3':<{w}} {chosen_hour_bucket_top3 / n_samples:>10.3f}  {tol_bucket_top3 / n_samples:>10.3f}")
    print(f"{'Средний ранг лучшего бакета':<{w}} {safe_mean(bucket_true_best_rank):>10.3f}  {'—':>10}")
    print(f"{'Средний regret (gwei)':<{w}} {safe_mean(bucket_regret_in_chosen_hour):>10.6f}  {'—':>10}")
    print(f"{'Средний regret (отн.)':<{w}} {safe_mean(bucket_regret_weighted):>10.6f}  {'—':>10}")
    print(f"{'Абс. ошибка выбранного бакета (gwei)':<{w}} {safe_mean(selected_bucket_abs_err):>10.6f}  {'—':>10}")

    print("\nГЛОБАЛЬНЫЙ ПАЙПЛАЙН (час + бакет)")
    print("-" * 88)
    print(f"{'Метрика':<{w}} {'Строгий':>10}  {'Допустимый':>10}")
    print("-" * 88)
    print(f"{'Точное попадание':<{w}} {global_pipeline_hit_strict / n_samples:>10.3f}  {global_pipeline_hit_tolerant / n_samples:>10.3f}")
    print(f"{'Top-3':<{w}} {global_pipeline_top3_strict / n_samples:>10.3f}  {global_pipeline_top3_tolerant / n_samples:>10.3f}")
    print(f"{'Средний global regret (gwei)':<{w}} {safe_mean(global_regret):>10.6f}  {'—':>10}")
    print("=" * 88)


if __name__ == "__main__":
    main()
    