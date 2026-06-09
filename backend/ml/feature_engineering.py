from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


class FeatureEngineer:

    def __init__(self, minute_freq: str = "1min") -> None:
        self.minute_freq = minute_freq

    def aggregate_to_minutes(self, data: pd.DataFrame) -> pd.DataFrame:
        df = data.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("datetime").set_index("datetime")

        agg = {
            "gas_price_gwei": ["mean", "last", "min", "max"],
            "utilization": ["mean", "last", "min", "max"],
        }

        optional_map = {
            "gas_used": "mean",
            "gas_limit": "mean",
            "base_fee_per_gas": "mean",
            "transaction_count": "sum",
            "number": "last",
            "median_tip_gwei": "mean",
            "mean_tip_gwei": "mean",
            "tip_p75_gwei": "mean",
            "tip_p25_gwei": "mean",
            "tip_tx_count": "sum",
            "type2_ratio": "mean",
            "block_interval_sec": "mean",
        }

        for c, fn in optional_map.items():
            if c in df.columns:
                agg[c] = fn

        out = df.resample(self.minute_freq).agg(agg)

        out.columns = [
            "_".join(c).rstrip("_") if isinstance(c, tuple) else c
            for c in out.columns
        ]

        rename = {
            "gas_price_gwei_mean": "gas_price_gwei",
            "gas_price_gwei_last": "gas_price_last",
            "gas_price_gwei_min": "gas_price_min",
            "gas_price_gwei_max": "gas_price_max",
            "utilization_mean": "utilization",
            "utilization_last": "utilization_last",
            "utilization_min": "utilization_min",
            "utilization_max": "utilization_max",
        }

        out = out.rename(columns=rename)
        out["is_missing_minute"] = out["gas_price_gwei"].isna().astype(int)

        price_cols = [
            c for c in [
                "gas_price_gwei",
                "gas_price_last",
                "gas_price_min",
                "gas_price_max",
                "base_fee_per_gas_mean",
            ]
            if c in out.columns
        ]

        for c in price_cols:
            out[c] = out[c].interpolate(method="time").ffill()
            first_valid = out[c].first_valid_index()
            if first_valid is not None and first_valid != out.index[0]:
                out.loc[:first_valid, c] = out.loc[:first_valid, c].bfill()

        util_cols = [
            c for c in [
                "utilization",
                "utilization_last",
                "utilization_min",
                "utilization_max",
                "gas_used_mean",
                "gas_limit_mean",
            ]
            if c in out.columns
        ]

        for c in util_cols:
            out[c] = out[c].interpolate(method="time").ffill()
            first_valid = out[c].first_valid_index()
            if first_valid is not None and first_valid != out.index[0]:
                out.loc[:first_valid, c] = out.loc[:first_valid, c].bfill()

        count_cols = [
            c for c in [
                "transaction_count_sum",
                "tip_tx_count_sum",
            ]
            if c in out.columns
        ]

        for c in count_cols:
            out[c] = out[c].fillna(0)

        out = out.ffill()
        out = out.fillna(0)
        out["network"] = data["network"].iloc[0] if "network" in data.columns else "ethereum"

        return out.reset_index()

    def attach_external_markers(self, minute_df, markers_df):
        if markers_df is None or markers_df.empty:
            return minute_df

        left = minute_df.sort_values("datetime").copy()
        right = markers_df.copy()
        right["datetime"] = pd.to_datetime(right["datetime"])
        right = right.sort_values("datetime")
        cols = [c for c in right.columns if c != "datetime"]

        return pd.merge_asof(
            left,
            right[["datetime"] + cols],
            on="datetime",
            direction="backward",
        )

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df.copy()

        out = df.copy()
        out["datetime"] = pd.to_datetime(out["datetime"])
        out = out.sort_values("datetime").reset_index(drop=True)

        if "number_last" in out.columns:
            block_num = out["number_last"].ffill().fillna(0)
        elif "number" in out.columns:
            block_num = out["number"].ffill().fillna(0)
        else:
            block_num = pd.Series(np.arange(len(out)), index=out.index)

        dt = out["datetime"]
        hour = dt.dt.hour
        minute = dt.dt.minute
        minute_of_day = hour * 60 + minute
        day_of_week = dt.dt.dayofweek

        base = pd.DataFrame({
            "gas_log": np.log1p(out["gas_price_gwei"]),
            "hour": hour,
            "minute": minute,
            "minute_of_day": minute_of_day,
            "day_of_week": day_of_week,
            "is_weekend": (day_of_week >= 5).astype(int),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * day_of_week / 7),
            "dow_cos": np.cos(2 * np.pi * day_of_week / 7),
            "minute_sin": np.sin(2 * np.pi * minute_of_day / 1440),
            "minute_cos": np.cos(2 * np.pi * minute_of_day / 1440),
            "is_us_peak": ((hour >= 14) & (hour <= 22)).astype(int),
            "is_asia_peak": ((hour >= 1) & (hour <= 9)).astype(int),
            "is_low_traffic": ((hour >= 2) & (hour <= 7)).astype(int),
            "is_hour_start": (minute <= 5).astype(int),
            "is_hour_end": (minute >= 55).astype(int),
            "is_day_start_utc": (hour == 0).astype(int),
            "is_day_end_utc": (hour == 23).astype(int),
            "is_monday": (day_of_week == 0).astype(int),
            "is_friday": (day_of_week == 4).astype(int),
            "is_month_start": (dt.dt.day <= 3).astype(int),
            "is_month_end": (dt.dt.day >= 28).astype(int),
            "block_num_sin_60": np.sin(2 * np.pi * (block_num % 60) / 60.0),
            "block_num_cos_60": np.cos(2 * np.pi * (block_num % 60) / 60.0),
        }, index=out.index)

        age_min = np.arange(len(out), dtype=float)

        hist = pd.DataFrame({
            "history_minutes": age_min,
            "history_hours": age_min / 60.0,
            "has_1h_history": (age_min >= 60).astype(int),
            "has_6h_history": (age_min >= 360).astype(int),
            "has_24h_history": (age_min >= 1440).astype(int),
        }, index=out.index)

        util = out["utilization"].clip(0, 1)

        eip = pd.DataFrame({
            "eip1559_delta": 0.125 * (2 * util - 1),
            "util_vs_target": util - 0.5,
        }, index=out.index)

        eip["eip1559_pressure"] = out["gas_price_gwei"] * eip["eip1559_delta"]

        delta_clip = eip["eip1559_delta"].clip(-0.125, 0.125)

        eip["eip1559_proj_1h_const_util"] = (
            out["gas_price_gwei"] * np.power(1 + delta_clip, 60)
        ).clip(0, 1e5)

        eip["eip1559_proj_3h_const_util"] = (
            out["gas_price_gwei"] * np.power(1 + delta_clip, 180)
        ).clip(0, 1e5)

        eip["eip1559_proj_6h_const_util"] = (
            out["gas_price_gwei"] * np.power(1 + delta_clip, 360)
        ).clip(0, 1e5)

        eip["eip1559_proj_ratio_1h"] = (
            eip["eip1559_proj_1h_const_util"] / (out["gas_price_gwei"] + 1e-9)
        ).clip(0, 100)

        eip["eip1559_proj_ratio_3h"] = (
            eip["eip1559_proj_3h_const_util"] / (out["gas_price_gwei"] + 1e-9)
        ).clip(0, 100)

        eip["eip1559_proj_ratio_6h"] = (
            eip["eip1559_proj_6h_const_util"] / (out["gas_price_gwei"] + 1e-9)
        ).clip(0, 100)

        lag_steps = {
            "1m": 1, "5m": 5, "15m": 15, "30m": 30,
            "1h": 60, "3h": 180, "6h": 360, "12h": 720, "24h": 1440,
        }

        lag_feats: Dict[str, pd.Series] = {}
        gas_log = base["gas_log"]

        for name, steps in lag_steps.items():
            lag_feats[f"gas_lag_{name}"] = out["gas_price_gwei"].shift(steps)
            lag_feats[f"util_lag_{name}"] = out["utilization"].shift(steps)
            lag_feats[f"log_return_{name}"] = gas_log - gas_log.shift(steps)

        win_steps = {
            "5m": 5, "15m": 15, "30m": 30,
            "1h": 60, "3h": 180, "6h": 360, "24h": 1440,
        }

        price_feats: Dict[str, pd.Series] = {}
        util_feats: Dict[str, pd.Series] = {}

        for name, steps in win_steps.items():
            roll = out["gas_price_gwei"].rolling(steps, min_periods=1)
            rmin = roll.min()
            rmax = roll.max()
            price_feats[f"mean_{name}"] = roll.mean()
            price_feats[f"std_{name}"] = roll.std().fillna(0)
            price_feats[f"min_{name}"] = rmin
            price_feats[f"max_{name}"] = rmax
            price_feats[f"percentile_{name}"] = (
                (out["gas_price_gwei"] - rmin) / (rmax - rmin + 1e-9)
            ).clip(0, 1)
            ur = out["utilization"].rolling(steps, min_periods=1)
            util_feats[f"util_mean_{name}"] = ur.mean()
            util_feats[f"util_std_{name}"] = ur.std().fillna(0)

        log_ret = gas_log.diff()
        sq_ret = log_ret.pow(2)
        vol_feats = {}

        for name, steps in {
            "5m": 5, "15m": 15, "1h": 60, "6h": 360, "24h": 1440,
        }.items():
            vol_feats[f"rv_{name}"] = sq_ret.rolling(
                steps, min_periods=max(2, steps // 12),
            ).sum()

        vol_df = pd.DataFrame(vol_feats, index=out.index)
        vol_df["rv_ratio_5m_1h"] = (vol_df["rv_5m"] / (vol_df["rv_1h"] + 1e-12)).clip(0, 100)
        vol_df["rv_ratio_1h_24h"] = (vol_df["rv_1h"] / (vol_df["rv_24h"] + 1e-12)).clip(0, 100)

        z_feats = {}
        for name, steps in {"1h": 60, "6h": 360, "24h": 1440}.items():
            mean_ = gas_log.rolling(steps, min_periods=5).mean()
            std_ = gas_log.rolling(steps, min_periods=5).std().replace(0, 1e-9)
            z_feats[f"zscore_{name}"] = ((gas_log - mean_) / std_).clip(-6, 6)

        tx = (
            out["transaction_count_sum"]
            if "transaction_count_sum" in out.columns
            else pd.Series(0.0, index=out.index)
        )

        tip_mean = (
            out["mean_tip_gwei_mean"]
            if "mean_tip_gwei_mean" in out.columns
            else pd.Series(0.0, index=out.index)
        )

        tip_p75 = (
            out["tip_p75_gwei_mean"]
            if "tip_p75_gwei_mean" in out.columns
            else tip_mean
        )

        type2 = (
            out["type2_ratio_mean"]
            if "type2_ratio_mean" in out.columns
            else pd.Series(0.0, index=out.index)
        )

        block_interval = (
            out["block_interval_sec_mean"]
            if "block_interval_sec_mean" in out.columns
            else pd.Series(12.0, index=out.index)
        )

        short_u = out["utilization"].rolling(5, min_periods=1).mean()
        med_u = out["utilization"].rolling(30, min_periods=1).mean()
        long_u = out["utilization"].rolling(60, min_periods=1).mean()
        tip_short = tip_mean.rolling(5, min_periods=1).mean()
        tip_med = tip_mean.rolling(30, min_periods=1).mean()
        tx_short = tx.rolling(5, min_periods=1).mean()
        tx_med = tx.rolling(30, min_periods=1).mean()

        micro = pd.DataFrame({
            "util_accel_5m_30m": short_u - med_u,
            "util_accel_30m_1h": med_u - long_u,
            "util_above_target": (out["utilization"] > 0.5).astype(int),
            "util_streak_15m": (
                (out["utilization"] > 0.5).astype(int).rolling(15, min_periods=1).mean()
            ),
            "util_streak_1h": (
                (out["utilization"] > 0.5).astype(int).rolling(60, min_periods=1).mean()
            ),
            "flow_imbalance_short": short_u - long_u,
            "flow_burst_tx": (tx_short / (tx_med + 1e-9)).clip(0, 20),
            "tip_pressure_short": tip_short - tip_med,
            "tip_pressure_ratio": (tip_short / (tip_med + 1e-9)).clip(0, 20),
            "tip_spread_proxy": (tip_p75 - tip_mean).clip(lower=0),
            "priority_fee_pressure": tip_mean * type2,
            "type2_flow_pressure": type2.rolling(15, min_periods=1).mean(),
            "block_interval_irregularity_15m": (
                block_interval.rolling(15, min_periods=3).std().fillna(0)
            ),
            "block_interval_irregularity_1h": (
                block_interval.rolling(60, min_periods=5).std().fillna(0)
            ),
            "block_speed_change": (
                block_interval.rolling(5, min_periods=1).mean()
                - block_interval.rolling(30, min_periods=1).mean()
            ),
            "liquidity_withdrawal": (
                out["utilization"].diff().clip(lower=0)
                * (tip_mean.diff().clip(lower=0).fillna(0) + 1)
            ).fillna(0),
            "tx_pressure_5m_1h": (
                tx.rolling(5, min_periods=1).mean()
                / (tx.rolling(60, min_periods=1).mean() + 1e-9)
            ).clip(0, 20),
        }, index=out.index)

        med24 = out["gas_price_gwei"].rolling(1440, min_periods=1).median()
        reg = pd.DataFrame(index=out.index)
        reg["reversion_signal"] = (
            gas_log - gas_log.rolling(1440, min_periods=1).median()
        )
        reg["is_spike"] = (out["gas_price_gwei"] > med24 * 2.0).astype(int)
        reg["spike_intensity"] = (out["gas_price_gwei"] / (med24 + 1e-9)).clip(0, 10)

        spike_mask = reg["is_spike"].astype(bool).values
        last_spike_idx = np.full(len(out), -1, dtype=int)
        last_seen = -1
        for i in range(len(out)):
            if spike_mask[i]:
                last_seen = i
            last_spike_idx[i] = last_seen

        minutes_since_spike = np.where(
            last_spike_idx >= 0,
            np.arange(len(out)) - last_spike_idx,
            10_000,
        )

        reg["minutes_since_spike"] = np.clip(minutes_since_spike, 0, 1440)
        reg["recent_spike_15m"] = (reg["minutes_since_spike"] <= 15).astype(int)
        reg["recent_spike_1h"] = (reg["minutes_since_spike"] <= 60).astype(int)
        reg["recent_spike_6h"] = (reg["minutes_since_spike"] <= 360).astype(int)

        elevated = (
            (out["utilization"] > 0.65) | (vol_df["rv_ratio_5m_1h"] > 1.2)
        ).astype(int)

        stress = (
            (reg["spike_intensity"] > 1.8) | (micro["tip_pressure_ratio"] > 1.8)
        ).astype(int)

        reg["regime_normal"] = ((elevated == 0) & (stress == 0)).astype(int)
        reg["regime_elevated"] = ((elevated > 0) & (stress == 0)).astype(int)
        reg["regime_stress"] = (stress > 0).astype(int)

        reg["regime_score_elevated"] = (
            0.5 * (out["utilization"] - 0.5).clip(0, 1)
            + 0.5 * (vol_df["rv_ratio_5m_1h"] / 3).clip(0, 1)
        ).clip(0, 1)

        reg["regime_score_stress"] = (
            0.5 * (reg["spike_intensity"] / 3).clip(0, 1)
            + 0.5 * (micro["tip_pressure_ratio"] / 3).clip(0, 1)
        ).clip(0, 1)

        inter = pd.DataFrame({
            "hour_sin_x_log": base["hour_sin"] * gas_log,
            "hour_cos_x_log": base["hour_cos"] * gas_log,
            "us_peak_x_log": base["is_us_peak"] * gas_log,
            "eip_delta_x_util": eip["eip1559_delta"] * out["utilization"],
            "spike_x_us_peak": reg["is_spike"] * base["is_us_peak"],
            "rv_1h_x_hour_sin": vol_df["rv_1h"] * base["hour_sin"],
            "reversion_x_hour_cos": reg["reversion_signal"] * base["hour_cos"],
            "stress_x_tip_pressure": reg["regime_stress"] * micro["tip_pressure_ratio"],
            "elevated_x_flow_imbalance": reg["regime_elevated"] * micro["flow_imbalance_short"],
        }, index=out.index)

        ext_names = {
            "eth_price_usd", "eth_return_5m", "eth_return_15m", "eth_return_1h",
            "eth_rv_5m", "eth_rv_15m", "eth_rv_1h",
            "perp_funding", "perp_basis_bps",
            "cex_volume_spike", "dex_swap_burst",
            "mempool_backlog", "exchange_activity",
        }

        ext = pd.DataFrame(index=out.index)

        for c in [c for c in out.columns if c in ext_names]:
            ext[c] = out[c]

        if "eth_price_usd" in ext.columns:
            ext["eth_price_z_1h"] = (
                (
                    ext["eth_price_usd"]
                    - ext["eth_price_usd"].rolling(60, min_periods=5).mean()
                )
                / ext["eth_price_usd"].rolling(60, min_periods=5).std().replace(0, 1e-9)
            ).clip(-6, 6)

        if "mempool_backlog" in ext.columns:
            ext["mempool_backlog_z"] = (
                (
                    ext["mempool_backlog"]
                    - ext["mempool_backlog"].rolling(60, min_periods=5).mean()
                )
                / ext["mempool_backlog"].rolling(60, min_periods=5).std().replace(0, 1e-9)
            ).clip(-6, 6)

        out = pd.concat([
            out, base, hist, eip,
            pd.DataFrame(lag_feats, index=out.index),
            pd.DataFrame(price_feats, index=out.index),
            pd.DataFrame(util_feats, index=out.index),
            vol_df,
            pd.DataFrame(z_feats, index=out.index),
            micro, reg, inter, ext,
        ], axis=1)

        return out.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    def _make_hour_targets_vectorized(self, gas: np.ndarray, horizon_h: int):
        n = len(gas)
        window_size = 60
        start = horizon_h * window_size
        full_mins = np.full(n, np.nan, dtype=np.float32)
        full_argmins = np.full(n, np.nan, dtype=np.float32)

        if start >= n:
            return full_mins, full_argmins

        windows = sliding_window_view(gas, window_size)
        valid_n = min(len(windows) - start, n)

        if valid_n > 0:
            relevant = windows[start:start + valid_n]
            full_mins[:valid_n] = relevant.min(axis=1)
            full_argmins[:valid_n] = relevant.argmin(axis=1).astype(np.float32)

        return full_mins, full_argmins

    def build_hour_targets_frame(self, feat_df: pd.DataFrame, max_horizon: int = 24) -> pd.DataFrame:
        df = feat_df.reset_index(drop=True)
        n = len(df)
        gas = df["gas_price_gwei"].values.astype(np.float32)
        datetimes = df["datetime"].values

        all_mins = np.empty((max_horizon, n), dtype=np.float32)
        all_argmins = np.empty((max_horizon, n), dtype=np.float32)

        for h in range(1, max_horizon + 1):
            all_mins[h - 1], all_argmins[h - 1] = self._make_hour_targets_vectorized(gas, h)

        tile_idx = np.tile(np.arange(n, dtype=np.int32), max_horizon)
        horizons = np.repeat(np.arange(1, max_horizon + 1, dtype=np.int8), n)
        flat_mins = all_mins.ravel()

        out = pd.DataFrame({
            "datetime": datetimes[tile_idx],
            "horizon_h": horizons,
            "target_hour_min_gwei": flat_mins.astype(np.float32),
            "target_hour_min_log": np.log1p(flat_mins).astype(np.float32),
            "target_hour_argmin_minute": all_argmins.ravel(),
        })

        return out[np.isfinite(out["target_hour_min_log"].values)].reset_index(drop=True)

    def build_bucket_targets_frame(self, feat_df: pd.DataFrame, horizon_h: int) -> pd.DataFrame:
        df = feat_df.reset_index(drop=True)
        n = len(df)
        gas = df["gas_price_gwei"].values.astype(np.float32)
        datetimes = df["datetime"].values
        records = []

        for bucket_id in range(1, 13):
            start = horizon_h * 60 + (bucket_id - 1) * 5
            window_size = 5
            vals = np.full(n, np.nan, dtype=np.float32)

            if start < n:
                windows = sliding_window_view(gas, window_size)
                valid_n = min(len(windows) - start, n)
                if valid_n > 0:
                    vals[:valid_n] = windows[start:start + valid_n].min(axis=1)

            mask = np.isfinite(vals)
            records.append(pd.DataFrame({
                "datetime": datetimes[mask],
                "horizon_h": np.int8(horizon_h),
                "bucket_id": np.int8(bucket_id),
                "bucket_start_min": np.int8((bucket_id - 1) * 5),
                "target_bucket_min_gwei": vals[mask].astype(np.float32),
                "target_bucket_min_log": np.log1p(vals[mask]).astype(np.float32),
            }))

        return pd.concat(records, ignore_index=True)

    @staticmethod
    def strict_cutoff_mask(datetimes, cutoff_dt, horizon_h, bucket_id=None):
        if bucket_id is None:
            end_offset = pd.to_timedelta(horizon_h * 60 + 59, unit="m")
        else:
            end_offset = pd.to_timedelta(
                horizon_h * 60 + (bucket_id - 1) * 5 + 4,
                unit="m",
            )
        return (pd.to_datetime(datetimes) + end_offset) <= cutoff_dt
    