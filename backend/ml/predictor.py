from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

from core.network_client import BlockchainClient
from ml.feature_engineering import FeatureEngineer
from ml.model import GasPriceModel
from ml.markers import MarkerStore


logger = logging.getLogger(__name__)
RECENT_BLOCKS = 7200


class GasPricePredictor:
    def __init__(
        self,
        client,
        model_kind: str = "lightgbm",
        markers_path: Optional[str] = None,
    ) -> None:
        self.model = GasPriceModel(model_kind=model_kind)
        self.engineer = FeatureEngineer()
        self.client = client
        self.markers_store = MarkerStore(markers_path) if markers_path else None
        self._ready = False

    def initialize(self) -> bool:
        self._ready = "ethereum" in self.model.hour_model
        if not self._ready:
            logger.warning("Предиктор не готов: модель для ethereum не загружена")
        return self._ready

    @property
    def ready(self) -> bool:
        return self._ready

    def _require_ready(self) -> None:
        if not self._ready:
            raise RuntimeError("Предиктор не инициализирован. Запустите initialize().")

    async def _fetch_features(self, network: str = "ethereum") -> pd.DataFrame:
        latest = await self.client.get_latest_block_number(network)
        blocks = await self.client.collect_block_range(network, latest, RECENT_BLOCKS)
        if not blocks:
            raise ValueError(f"Нет данных блоков для {network}")
        df = pd.DataFrame(blocks)
        df["network"] = network
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
        df["utilization"] = df["gas_used"] / df["gas_limit"]
        df["gas_price_gwei"] = df["base_fee_per_gas"] / 1e9
        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], unit="s")
            df["block_interval_sec"] = ts.diff().dt.total_seconds().fillna(12).clip(1, 120)
        markers = self.markers_store.load() if self.markers_store else None
        minute_df = self.engineer.aggregate_to_minutes(df)
        minute_df = self.engineer.attach_external_markers(minute_df, markers)
        return self.engineer.create_features(minute_df)

    async def predict_all(
        self,
        network: str = "ethereum",
        selected_hour: Optional[int] = None,
    ) -> Dict:
        self._require_ready()
        feat = await self._fetch_features(network)
        hourly = self.model.predict_hourly_minima(network, feat)
        hour_h = selected_hour if selected_hour is not None else hourly["best_hour"]
        buckets = self.model.predict_buckets_for_hour(network, feat, hour_h)
        return {
            "network": network,
            "hourly": hourly,
            "buckets": buckets,
            "recommendation": {
                "best_hour": hourly["best_hour"],
                "best_bucket": buckets["best_bucket"],
                "best_minute_start": (buckets["best_bucket"] - 1) * 5,
                "best_minute_end": buckets["best_bucket"] * 5,
                "expected_min_gwei": buckets["best_value"],
            },
            "timestamp": datetime.now().isoformat(),
        }
    