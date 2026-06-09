from __future__ import annotations

import sys
from pathlib import Path
import logging

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

sys.path.insert(0, str(BACKEND_DIR))

from ml.model import GasPriceModel
from ml.markers import MarkerStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "datetime" not in df.columns:
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
    else:
        df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    if "network" not in df.columns:
        df["network"] = "ethereum"
    if "utilization" not in df.columns:
        df["utilization"] = df["gas_used"] / df["gas_limit"]
    if "gas_price_gwei" not in df.columns:
        df["gas_price_gwei"] = df["base_fee_per_gas"] / 1e9
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], unit="s")
        df["block_interval_sec"] = ts.diff().dt.total_seconds().fillna(12).clip(1, 120)
    df["gas_price_gwei"] = pd.to_numeric(df["gas_price_gwei"], errors="coerce")
    df["utilization"] = pd.to_numeric(df["utilization"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["datetime", "gas_price_gwei", "utilization"])
    df = df.drop_duplicates(subset=["datetime"], keep="last")
    return df.reset_index(drop=True)


def main() -> None:
    print("=" * 72)
    print("INITIAL SETUP")
    print("=" * 72)

    MODELS_DIR.mkdir(exist_ok=True)
    for old in MODELS_DIR.glob("*_model.joblib"):
        old.unlink()
    for old in MODELS_DIR.glob("*_model.meta.json"):
        old.unlink()
    print("Старые модели удалены.")

    hist_files = sorted(DATA_DIR.glob("ethereum_historical_*.csv"), reverse=True)
    if not hist_files:
        print(f"Нет исторических данных в {DATA_DIR}")
        return

    df = pd.read_csv(hist_files[0])
    print(f"Загружено {len(df)} строк из {hist_files[0].name}")

    df = prepare_dataframe(df)
    cutoff_date = df["datetime"].max() - pd.DateOffset(months=12)
    df = df[df["datetime"] >= cutoff_date].reset_index(drop=True)
    print(f"После обрезки до 12 месяцев: {len(df)} строк")

    q_low = float(df["gas_price_gwei"].quantile(0.001))
    q_high = float(df["gas_price_gwei"].quantile(0.999))
    df["gas_price_gwei"] = df["gas_price_gwei"].clip(q_low, q_high)
    print(f"Клиппинг: {q_low:.4f} - {q_high:.4f} gwei")

    markers_path = DATA_DIR / "external_markers.csv"
    markers_df = MarkerStore(markers_path).load() if markers_path.exists() else None

    model = GasPriceModel(model_kind="lightgbm", autoload=False)
    metrics = model.train_all_networks(df, markers_df=markers_df)

    print("\nРЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
    print("-" * 72)
    for network, res in metrics.items():
        s = res.get("summary", {})
        print(network.upper())
        print(f"  Архитектура:           {s.get('architecture')}")
        print(f"  Признаков (час):       {s.get('hour_features')}")
        print(f"  Признаков (бакет):     {s.get('bucket_features')}")

        hm = res.get("hour_metrics", {})
        if hm:
            skills = [hm[h].get("skill", float("nan")) for h in sorted(hm.keys())]
            maes = [hm[h].get("mae", float("nan")) for h in sorted(hm.keys())]
            print(f"  Средний skill (час):   {np.nanmean(skills):.3f}")
            print(f"  Средний MAE (час):     {np.nanmean(maes):.4f}")

        bm = res.get("bucket_metrics", {})
        if bm:
            all_skills = []
            for h, bs in bm.items():
                for b, st in bs.items():
                    all_skills.append(st.get("skill", float("nan")))
            print(f"  Средний skill (бакет): {np.nanmean(all_skills):.3f}")

    print("=" * 72)
    print("Готово")
    print("=" * 72)


if __name__ == "__main__":
    main()
    