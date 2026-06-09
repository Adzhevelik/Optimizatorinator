import numpy as np
import pandas as pd
from typing import Dict, List


class BaselineFactory:
    @staticmethod
    def persistence_hourly_min(gas_now: float, horizons: List[int]) -> Dict[int, float]:
        gas_now = float(max(gas_now, 0.01))
        return {h: gas_now for h in horizons}

    @staticmethod
    def rolling_median_hourly_min(recent: pd.Series, horizons: List[int]) -> Dict[int, float]:
        if recent.empty:
            return {h: np.nan for h in horizons}
        med = float(recent.median())
        return {h: med for h in horizons}

    @staticmethod
    def eip1559_hourly_min(gas_now: float, util_now: float, horizons: List[int], blocks_per_hour: int = 60, decay: float = 0.995) -> Dict[int, float]:
        fee = float(max(gas_now, 0.01))
        util = float(np.clip(util_now, 0.0, 1.0))
        out = {}
        max_h = max(horizons) if horizons else 0
        path = []
        for _ in range(max_h * blocks_per_hour):
            util = util * decay + 0.5 * (1.0 - decay)
            fee = fee * (1.0 + 0.125 * (2.0 * util - 1.0))
            fee = max(fee, 0.01)
            path.append(fee)
        for h in horizons:
            s = (h - 1) * blocks_per_hour
            e = h * blocks_per_hour
            vals = path[s:e]
            out[h] = float(np.min(vals)) if vals else fee
        return out