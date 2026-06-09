from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)

from ml.baselines import BaselineFactory
from ml.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)

try:
    import lightgbm as lgb
except Exception:
    lgb = None


def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x / (temperature + 1e-12)
    x = x - x.max()
    e = np.exp(x)
    return e / (e.sum() + 1e-12)


class DecisionCombiner:

    def __init__(self) -> None:
        self.hour_reg_weight = 0.85
        self.hour_best_weight = 0.10
        self.hour_top3_weight = 0.05
        self.bucket_reg_weight = 0.45
        self.bucket_best_weight = 0.35
        self.bucket_top3_weight = 0.20

    @staticmethod
    def _z(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0:
            return arr
        std = float(np.std(arr))
        if std <= 1e-12:
            return np.zeros_like(arr)
        return (arr - float(np.mean(arr))) / std

    def combine_hours(self, reg_preds, p_best, p_top3):
        score = self.hour_reg_weight * self._z(reg_preds)
        if p_best is not None and self.hour_best_weight != 0:
            score -= self.hour_best_weight * self._z(p_best)
        if p_top3 is not None and self.hour_top3_weight != 0:
            score -= self.hour_top3_weight * self._z(p_top3)
        return score

    def combine_buckets(self, reg_preds, p_best, p_top3):
        score = self.bucket_reg_weight * self._z(reg_preds)
        if p_best is not None and self.bucket_best_weight != 0:
            score -= self.bucket_best_weight * self._z(p_best)
        if p_top3 is not None and self.bucket_top3_weight != 0:
            score -= self.bucket_top3_weight * self._z(p_top3)
        return score


class GasPriceModel:
    HOUR_HORIZONS = list(range(1, 25))
    BUCKET_IDS = list(range(1, 13))
    TEST_HOURS = 48
    TOP_FEATURES = 60
    TOP_BUCKET_FEAT = 40
    CORR_THRESHOLD = 0.94
    FEAT_SEL_VAL_RATIO = 0.15

    def __init__(self, model_kind: str = "lightgbm", autoload: bool = True) -> None:
        self.feature_engineer = FeatureEngineer()
        self.model_kind = model_kind

        self.hour_model: Dict[str, Any] = {}
        self.hour_best_model: Dict[str, Any] = {}
        self.hour_top3_model: Dict[str, Any] = {}
        self.hour_q10: Dict[str, Any] = {}
        self.hour_q90: Dict[str, Any] = {}

        self.bucket_model: Dict[str, Any] = {}
        self.bucket_best_model: Dict[str, Any] = {}
        self.bucket_top3_model: Dict[str, Any] = {}
        self.bucket_q10: Dict[str, Any] = {}
        self.bucket_q90: Dict[str, Any] = {}

        self.hour_bias: Dict[str, Dict[int, float]] = {}
        self.bucket_bias: Dict[str, Dict[Tuple[int, int], float]] = {}
        self.hour_features: Dict[str, List[str]] = {}
        self.bucket_features: Dict[str, List[str]] = {}
        self.combiners: Dict[str, DecisionCombiner] = {}

        self.model_path = Path(__file__).resolve().parent.parent.parent / "models"
        self.model_path.mkdir(exist_ok=True)

        if autoload:
            self._load_all()

    def _new_regressor(self) -> Any:
        if self.model_kind == "lightgbm" and lgb is not None:
            return lgb.LGBMRegressor(
                n_estimators=500, learning_rate=0.03, max_depth=6,
                num_leaves=63, min_child_samples=200,
                subsample=0.85, colsample_bytree=0.80,
                reg_alpha=0.1, reg_lambda=2.0,
                random_state=42, objective="mae", n_jobs=-1, verbosity=-1,
            )
        return HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=500, learning_rate=0.03,
            max_depth=6, min_samples_leaf=200, l2_regularization=2.0,
            max_leaf_nodes=63, max_bins=255, early_stopping=False, random_state=42,
        )

    def _new_classifier(self) -> Any:
        if self.model_kind == "lightgbm" and lgb is not None:
            return lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.04, max_depth=5,
                num_leaves=31, min_child_samples=200,
                subsample=0.85, colsample_bytree=0.80, reg_lambda=2.0,
                random_state=42, objective="binary", n_jobs=-1, verbosity=-1,
            )
        return HistGradientBoostingClassifier(
            loss="log_loss", max_iter=300, learning_rate=0.04, max_depth=5,
            min_samples_leaf=200, max_leaf_nodes=31, max_bins=255,
            early_stopping=False, random_state=42,
        )

    def _new_quantile_regressor(self, q: float) -> Any:
        if self.model_kind == "lightgbm" and lgb is not None:
            return lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.04, max_depth=6,
                num_leaves=63, min_child_samples=200,
                subsample=0.85, colsample_bytree=0.80, reg_lambda=2.0,
                random_state=42, objective="quantile", alpha=q,
                n_jobs=-1, verbosity=-1,
            )
        return HistGradientBoostingRegressor(
            loss="quantile", quantile=q,
            max_iter=300, learning_rate=0.04, max_depth=6,
            min_samples_leaf=200, l2_regularization=2.0,
            max_leaf_nodes=63, max_bins=255, early_stopping=False, random_state=42,
        )

    def _prepare_X_base(self, data: pd.DataFrame) -> pd.DataFrame:
        exclude = {
            "network", "datetime", "timestamp", "number", "number_last",
            "target_hour_min_gwei", "target_hour_min_log",
            "target_hour_argmin_minute",
            "target_bucket_min_gwei", "target_bucket_min_log",
            "is_best_hour", "is_top3_hour", "is_best_bucket", "is_top3_bucket",
            "rank_hour", "rank_bucket",
            "horizon_h", "bucket_id", "bucket_start_min",
            "horizon_log", "horizon_sin", "horizon_cos",
            "bucket_sin", "bucket_cos",
        }
        cols = [c for c in data.columns if c not in exclude]
        X = data[cols].select_dtypes(include=[np.number]).copy()
        return X.replace([np.inf, -np.inf], np.nan).fillna(0)

    def _add_horizon_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        h = df["horizon_h"].astype(float)
        df["horizon_log"] = np.log(h)
        df["horizon_sin"] = np.sin(2 * np.pi * h / 24.0)
        df["horizon_cos"] = np.cos(2 * np.pi * h / 24.0)
        return df

    def _add_bucket_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        h = df["horizon_h"].astype(float)
        b = df["bucket_id"].astype(float)
        df["horizon_log"] = np.log(h)
        df["horizon_sin"] = np.sin(2 * np.pi * h / 24.0)
        df["horizon_cos"] = np.cos(2 * np.pi * h / 24.0)
        df["bucket_sin"] = np.sin(2 * np.pi * b / 12.0)
        df["bucket_cos"] = np.cos(2 * np.pi * b / 12.0)
        return df

    def _remove_correlated(self, X: pd.DataFrame) -> List[str]:
        sample = X if len(X) <= 50000 else X.sample(50000, random_state=42)
        corr = sample.corr(numeric_only=True).abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop = [c for c in upper.columns if any(upper[c] > self.CORR_THRESHOLD)]
        kept = [c for c in X.columns if c not in drop]
        logger.info("Correlation filter: %d -> %d features", len(X.columns), len(kept))
        return kept

    def _select_top(self, X_tr, y_tr, X_val, y_val, top_n) -> List[str]:
        model = self._new_regressor()
        model.fit(X_tr, y_tr)
        try:
            pi = permutation_importance(
                model, X_val, y_val, n_repeats=3, random_state=42,
                scoring="neg_mean_absolute_error",
            )
            idx = np.argsort(pi.importances_mean)[::-1][:top_n]
            selected = [X_tr.columns[i] for i in idx]
        except Exception:
            try:
                imp = model.feature_importances_
                idx = np.argsort(imp)[::-1][:top_n]
                selected = [X_tr.columns[i] for i in idx]
            except Exception:
                selected = list(X_tr.columns)[:top_n]
        logger.info("Importance filter: -> %d features", len(selected))
        return selected

    def _train_val_split(self, df: pd.DataFrame, val_ratio: float = 0.10) -> Tuple[pd.DataFrame, pd.DataFrame]:
        n = len(df)
        n_val = max(1, int(n * val_ratio))
        return df.iloc[: n - n_val].copy(), df.iloc[n - n_val:].copy()

    @staticmethod
    def _safe_predict_proba(model, X) -> np.ndarray:
        if model is None:
            return np.full(len(X), np.nan, dtype=float)
        try:
            p = model.predict_proba(X)
            if p.ndim == 2 and p.shape[1] >= 2:
                return p[:, 1].astype(float)
            return np.asarray(p).reshape(-1).astype(float)
        except Exception:
            return np.asarray(model.predict(X)).reshape(-1).astype(float)

    def _add_hour_labels(self, hour_frame: pd.DataFrame) -> pd.DataFrame:
        df = hour_frame.copy()
        df["rank_hour"] = df.groupby("datetime")["target_hour_min_gwei"].rank(
            method="average", ascending=True,
        )
        df["is_best_hour"] = (df["rank_hour"] <= 1.5).astype(int)
        df["is_top3_hour"] = (df["rank_hour"] <= 3.5).astype(int)
        return df

    def _add_bucket_labels(self, bucket_frame: pd.DataFrame) -> pd.DataFrame:
        df = bucket_frame.copy()
        df["rank_bucket"] = df.groupby(["datetime", "horizon_h"])[
            "target_bucket_min_gwei"
        ].rank(method="average", ascending=True)
        df["is_best_bucket"] = (df["rank_bucket"] <= 1.5).astype(int)
        df["is_top3_bucket"] = (df["rank_bucket"] <= 3.5).astype(int)
        return df

    def train_all_networks(self, data, markers_df=None):
        nd = data[data["network"] == "ethereum"].copy() if "network" in data.columns else data.copy()
        if len(nd) < 1000:
            return {}
        return {"ethereum": self.train_network(nd, "ethereum", markers_df=markers_df)}

    def train_network(self, data, network, markers_df=None):
        logger.info("Обучение модели для %s", network)

        min_df = self.feature_engineer.aggregate_to_minutes(data)
        min_df = self.feature_engineer.attach_external_markers(min_df, markers_df)
        feat = self.feature_engineer.create_features(min_df)

        test_size = self.TEST_HOURS * 60
        train_cut = len(feat) - test_size
        if train_cut < 5000:
            raise ValueError("Недостаточно данных для обучения")

        cutoff_dt = feat.iloc[train_cut - 1]["datetime"]
        logger.info("[%s] minute rows=%d cutoff=%s", network, len(feat), cutoff_dt)

        targets_frame = self._add_hour_labels(
            self.feature_engineer.build_hour_targets_frame(feat)
        )

        feat_indexed = feat.set_index("datetime")

        hour_long = feat_indexed.join(
            targets_frame.set_index("datetime"), how="inner",
        ).reset_index()
        hour_long = self._add_horizon_features(hour_long)

        end_offsets = pd.to_timedelta(
            hour_long["horizon_h"].astype(int) * 60 + 59, unit="m",
        )
        train_mask = (pd.to_datetime(hour_long["datetime"]) + end_offsets) <= cutoff_dt
        test_mask = pd.to_datetime(hour_long["datetime"]) > cutoff_dt

        hour_train = hour_long[train_mask].copy()
        hour_test = hour_long[test_mask].copy()

        logger.info("[%s] hour train rows=%d test rows=%d", network, len(hour_train), len(hour_test))

        h1 = hour_train[hour_train["horizon_h"] == 1].copy()
        h1_fit, h1_val = self._train_val_split(h1, val_ratio=self.FEAT_SEL_VAL_RATIO)
        Xfit_base = self._prepare_X_base(h1_fit)
        yfit = h1_fit["target_hour_min_log"]
        Xval_base = self._prepare_X_base(h1_val).reindex(columns=Xfit_base.columns, fill_value=0)
        yval = h1_val["target_hour_min_log"]
        corr_cols = self._remove_correlated(Xfit_base)
        base_feats = self._select_top(
            Xfit_base[corr_cols], yfit, Xval_base[corr_cols], yval, self.TOP_FEATURES,
        )
        del h1, h1_fit, h1_val, Xfit_base, Xval_base

        hour_feats = base_feats + ["horizon_log", "horizon_sin", "horizon_cos"]
        self.hour_features[network] = hour_feats
        self.combiners[network] = DecisionCombiner()

        Xtr_base = self._prepare_X_base(hour_train)
        Xtr_base["horizon_log"] = hour_train["horizon_log"].values
        Xtr_base["horizon_sin"] = hour_train["horizon_sin"].values
        Xtr_base["horizon_cos"] = hour_train["horizon_cos"].values
        Xtr = Xtr_base.reindex(columns=hour_feats, fill_value=0)
        ytr = hour_train["target_hour_min_log"].values

        reg = self._new_regressor()
        reg.fit(Xtr, ytr)
        self.hour_model[network] = reg

        tr_fit, tr_val = self._train_val_split(hour_train, val_ratio=0.10)
        Xv_base = self._prepare_X_base(tr_val)
        Xv_base["horizon_log"] = tr_val["horizon_log"].values
        Xv_base["horizon_sin"] = tr_val["horizon_sin"].values
        Xv_base["horizon_cos"] = tr_val["horizon_cos"].values
        Xv = Xv_base.reindex(columns=hour_feats, fill_value=0)
        yv_pred = np.expm1(reg.predict(Xv))
        yv_true = tr_val["target_hour_min_gwei"].values
        tr_val = tr_val.assign(_pred=yv_pred, _true=yv_true)

        hour_bias = {}
        for h in self.HOUR_HORIZONS:
            mask = tr_val["horizon_h"] == h
            if mask.sum() == 0:
                hour_bias[h] = 0.0
                continue
            hour_bias[h] = float((tr_val.loc[mask, "_true"] - tr_val.loc[mask, "_pred"]).mean())
        self.hour_bias[network] = hour_bias

        if hour_train["is_best_hour"].nunique() > 1:
            best_clf = self._new_classifier()
            best_clf.fit(Xtr, hour_train["is_best_hour"].values)
            self.hour_best_model[network] = best_clf

        if hour_train["is_top3_hour"].nunique() > 1:
            top3_clf = self._new_classifier()
            top3_clf.fit(Xtr, hour_train["is_top3_hour"].values)
            self.hour_top3_model[network] = top3_clf

        try:
            q10 = self._new_quantile_regressor(0.1)
            q90 = self._new_quantile_regressor(0.9)
            q10.fit(Xtr, ytr)
            q90.fit(Xtr, ytr)
            self.hour_q10[network] = q10
            self.hour_q90[network] = q90
        except Exception as exc:
            logger.warning("Ошибка обучения квантильной модели: %s", exc)

        hour_metrics = {}
        if not hour_test.empty:
            Xte_base = self._prepare_X_base(hour_test)
            Xte_base["horizon_log"] = hour_test["horizon_log"].values
            Xte_base["horizon_sin"] = hour_test["horizon_sin"].values
            Xte_base["horizon_cos"] = hour_test["horizon_cos"].values
            Xte = Xte_base.reindex(columns=hour_feats, fill_value=0)
            preds_raw = np.expm1(reg.predict(Xte))

            for h in self.HOUR_HORIZONS:
                mask = (hour_test["horizon_h"] == h).values
                if mask.sum() == 0:
                    continue
                pred = np.clip(preds_raw[mask] + hour_bias[h], 0, None)
                true = hour_test.loc[mask, "target_hour_min_gwei"].values
                now = hour_test.loc[mask, "gas_price_gwei"].values
                mae_v = float(np.mean(np.abs(true - pred)))
                naive = float(np.mean(np.abs(true - now)))
                skill = float(1 - mae_v / naive) if naive > 0 else np.nan
                hour_metrics[h] = {
                    "mae": mae_v, "naive_mae": naive, "skill": skill,
                    "r2": float(r2_score(true, pred)) if len(true) > 1 else float("nan"),
                    "medae": float(np.median(np.abs(true - pred))),
                    "bias": float(np.mean(pred - true)),
                    "p90ae": float(np.quantile(np.abs(true - pred), 0.90)),
                    "bias_corr": hour_bias[h],
                }

        del hour_long, hour_train, Xtr, Xtr_base, tr_fit, tr_val
        if not hour_test.empty:
            del hour_test, Xte, Xte_base

        bucket_long_parts = []
        for h in self.HOUR_HORIZONS:
            bt = self.feature_engineer.build_bucket_targets_frame(feat, h)
            bt = self._add_bucket_labels(bt)
            bucket_long_parts.append(bt)
        bucket_targets_long = pd.concat(bucket_long_parts, ignore_index=True)
        del bucket_long_parts

        bucket_long = feat_indexed.join(
            bucket_targets_long.set_index("datetime"), how="inner",
        ).reset_index()
        bucket_long = self._add_bucket_features(bucket_long)

        end_offsets_b = pd.to_timedelta(
            bucket_long["horizon_h"].astype(int) * 60
            + (bucket_long["bucket_id"].astype(int) - 1) * 5 + 4,
            unit="m",
        )
        bt_train_mask = (pd.to_datetime(bucket_long["datetime"]) + end_offsets_b) <= cutoff_dt
        bt_test_mask = pd.to_datetime(bucket_long["datetime"]) > cutoff_dt

        bucket_train = bucket_long[bt_train_mask].copy()
        bucket_test = bucket_long[bt_test_mask].copy()
        del bucket_long

        b11 = bucket_train[
            (bucket_train["horizon_h"] == 1) & (bucket_train["bucket_id"] == 1)
        ].copy()
        b11_fit, b11_val = self._train_val_split(b11, val_ratio=self.FEAT_SEL_VAL_RATIO)
        Xb_fit = self._prepare_X_base(b11_fit)
        yb_fit = b11_fit["target_bucket_min_log"]
        Xb_val = self._prepare_X_base(b11_val).reindex(columns=Xb_fit.columns, fill_value=0)
        yb_val = b11_val["target_bucket_min_log"]
        corr_b = self._remove_correlated(Xb_fit)
        base_b_feats = self._select_top(
            Xb_fit[corr_b], yb_fit, Xb_val[corr_b], yb_val, self.TOP_BUCKET_FEAT,
        )
        del b11, b11_fit, b11_val, Xb_fit, Xb_val

        bucket_feats = base_b_feats + [
            "horizon_log", "horizon_sin", "horizon_cos",
            "bucket_sin", "bucket_cos",
        ]
        self.bucket_features[network] = bucket_feats

        Xbt_base = self._prepare_X_base(bucket_train)
        for c in ["horizon_log", "horizon_sin", "horizon_cos", "bucket_sin", "bucket_cos"]:
            Xbt_base[c] = bucket_train[c].values
        Xbt = Xbt_base.reindex(columns=bucket_feats, fill_value=0)
        ybt = bucket_train["target_bucket_min_log"].values

        breg = self._new_regressor()
        breg.fit(Xbt, ybt)
        self.bucket_model[network] = breg

        bt_fit, bt_val = self._train_val_split(bucket_train, val_ratio=0.10)
        Xbv_base = self._prepare_X_base(bt_val)
        for c in ["horizon_log", "horizon_sin", "horizon_cos", "bucket_sin", "bucket_cos"]:
            Xbv_base[c] = bt_val[c].values
        Xbv = Xbv_base.reindex(columns=bucket_feats, fill_value=0)
        yv_pred = np.expm1(breg.predict(Xbv))
        bt_val = bt_val.assign(_pred=yv_pred)

        bucket_bias = {}
        for h in self.HOUR_HORIZONS:
            for b in self.BUCKET_IDS:
                mask = (bt_val["horizon_h"] == h) & (bt_val["bucket_id"] == b)
                if mask.sum() == 0:
                    bucket_bias[(h, b)] = 0.0
                    continue
                bucket_bias[(h, b)] = float(
                    (bt_val.loc[mask, "target_bucket_min_gwei"]
                     - bt_val.loc[mask, "_pred"]).mean()
                )
        self.bucket_bias[network] = bucket_bias

        if bucket_train["is_best_bucket"].nunique() > 1:
            bbest = self._new_classifier()
            bbest.fit(Xbt, bucket_train["is_best_bucket"].values)
            self.bucket_best_model[network] = bbest

        if bucket_train["is_top3_bucket"].nunique() > 1:
            btop3 = self._new_classifier()
            btop3.fit(Xbt, bucket_train["is_top3_bucket"].values)
            self.bucket_top3_model[network] = btop3

        try:
            bq10 = self._new_quantile_regressor(0.1)
            bq90 = self._new_quantile_regressor(0.9)
            bq10.fit(Xbt, ybt)
            bq90.fit(Xbt, ybt)
            self.bucket_q10[network] = bq10
            self.bucket_q90[network] = bq90
        except Exception as exc:
            logger.warning("Ошибка обучения квантильной модели бакетов: %s", exc)

        bucket_metrics: Dict[int, Dict[int, Any]] = {}
        if not bucket_test.empty:
            Xbte_base = self._prepare_X_base(bucket_test)
            for c in ["horizon_log", "horizon_sin", "horizon_cos", "bucket_sin", "bucket_cos"]:
                Xbte_base[c] = bucket_test[c].values
            Xbte = Xbte_base.reindex(columns=bucket_feats, fill_value=0)
            preds_raw = np.expm1(breg.predict(Xbte))

            for h in self.HOUR_HORIZONS:
                bucket_metrics[h] = {}
                for b in self.BUCKET_IDS:
                    mask = ((bucket_test["horizon_h"] == h) &
                            (bucket_test["bucket_id"] == b)).values
                    if mask.sum() == 0:
                        continue
                    pred = np.clip(preds_raw[mask] + bucket_bias[(h, b)], 0, None)
                    true = bucket_test.loc[mask, "target_bucket_min_gwei"].values
                    now = bucket_test.loc[mask, "gas_price_gwei"].values
                    mae_v = float(np.mean(np.abs(true - pred)))
                    naive = float(np.mean(np.abs(true - now)))
                    skill = float(1 - mae_v / naive) if naive > 0 else np.nan
                    bucket_metrics[h][b] = {
                        "mae": mae_v, "naive_mae": naive, "skill": skill,
                        "r2": float(r2_score(true, pred)) if len(true) > 1 else float("nan"),
                        "medae": float(np.median(np.abs(true - pred))),
                        "bias": float(np.mean(pred - true)),
                        "p90ae": float(np.quantile(np.abs(true - pred), 0.90)),
                    }

        del bucket_train, Xbt, Xbt_base, bt_fit, bt_val
        if not bucket_test.empty:
            del bucket_test, Xbte, Xbte_base

        self._save(network)

        return {
            "summary": {
                "model_kind": self.model_kind,
                "architecture": "multi_horizon",
                "hour_features": len(self.hour_features[network]),
                "bucket_features": len(self.bucket_features[network]),
                "minute_rows": len(feat),
            },
            "hour_metrics": hour_metrics,
            "bucket_metrics": bucket_metrics,
        }

    def predict_hourly_minima(self, network: str, feature_df: pd.DataFrame) -> Dict[str, Any]:
        if network not in self.hour_model:
            raise ValueError(f"Модель для {network} не найдена")

        last = feature_df.iloc[[-1]].copy()
        gas_now = float(last["gas_price_gwei"].iloc[0])
        util_now = float(last["utilization"].iloc[0])

        eip = BaselineFactory.eip1559_hourly_min(gas_now, util_now, self.HOUR_HORIZONS)
        persist = BaselineFactory.persistence_hourly_min(gas_now, self.HOUR_HORIZONS)

        feats = self.hour_features[network]
        bias_map = self.hour_bias.get(network, {})

        n = len(self.HOUR_HORIZONS)
        last_repeated = pd.concat([last] * n, ignore_index=True)
        last_repeated["horizon_h"] = self.HOUR_HORIZONS
        last_repeated = self._add_horizon_features(last_repeated)

        X_base = self._prepare_X_base(last_repeated)
        X_base["horizon_log"] = last_repeated["horizon_log"].values
        X_base["horizon_sin"] = last_repeated["horizon_sin"].values
        X_base["horizon_cos"] = last_repeated["horizon_cos"].values
        X = X_base.reindex(columns=feats, fill_value=0)

        preds_raw = np.expm1(self.hour_model[network].predict(X))
        preds = np.array([
            max(0.0, preds_raw[i] + bias_map.get(self.HOUR_HORIZONS[i], 0.0))
            for i in range(n)
        ])

        if network in self.hour_q10 and network in self.hour_q90:
            lower = np.expm1(self.hour_q10[network].predict(X))
            upper = np.expm1(self.hour_q90[network].predict(X))
        else:
            lower = preds * 0.9
            upper = preds * 1.1

        p_best = (
            self._safe_predict_proba(self.hour_best_model.get(network), X)
            if network in self.hour_best_model else None
        )
        p_top3 = (
            self._safe_predict_proba(self.hour_top3_model.get(network), X)
            if network in self.hour_top3_model else None
        )

        decision_scores = self.combiners[network].combine_hours(preds, p_best, p_top3)
        best_idx = int(np.argmin(decision_scores))
        mass = _softmax(-decision_scores, temperature=0.3)

        curve = []
        for i, h in enumerate(self.HOUR_HORIZONS):
            curve.append({
                "hour": h,
                "predicted_min_gwei": round(float(preds[i]), 6),
                "lower": round(max(0.0, float(lower[i])), 6),
                "upper": round(max(float(lower[i]), float(upper[i])), 6),
                "baseline_eip": round(eip[h], 6),
                "baseline_persistence": round(persist[h], 6),
                "decision_score": round(float(decision_scores[i]), 6),
                "probability_cheapest_mass": round(float(mass[i]), 6),
                "prob_top3_candidate": round(float(min(1.0, 3 * mass[i])), 6),
                "prob_best_hour": round(float(0.0 if p_best is None else p_best[i]), 6),
                "prob_top3_hour": round(float(0.0 if p_top3 is None else p_top3[i]), 6),
                "prob_below_current": round(
                    float(1.0 if preds[i] < gas_now
                          else max(0.05, 1 - preds[i] / (gas_now + 1e-9))), 6),
                "is_recommended": int(i == best_idx),
            })

        return {
            "curve": curve,
            "best_hour": self.HOUR_HORIZONS[best_idx],
            "best_value": curve[best_idx]["predicted_min_gwei"],
        }

    def predict_buckets_for_hour(self, network, feature_df, hour_h) -> Dict[str, Any]:
        if network not in self.bucket_model:
            raise ValueError(f"Модель бакетов для {network} не найдена")

        last = feature_df.iloc[[-1]].copy()
        feats = self.bucket_features[network]
        bias_map = self.bucket_bias.get(network, {})

        n = len(self.BUCKET_IDS)
        last_repeated = pd.concat([last] * n, ignore_index=True)
        last_repeated["horizon_h"] = hour_h
        last_repeated["bucket_id"] = self.BUCKET_IDS
        last_repeated = self._add_bucket_features(last_repeated)

        X_base = self._prepare_X_base(last_repeated)
        for c in ["horizon_log", "horizon_sin", "horizon_cos", "bucket_sin", "bucket_cos"]:
            X_base[c] = last_repeated[c].values
        X = X_base.reindex(columns=feats, fill_value=0)

        preds_raw = np.expm1(self.bucket_model[network].predict(X))
        preds = np.array([
            max(0.0, preds_raw[i] + bias_map.get((hour_h, self.BUCKET_IDS[i]), 0.0))
            for i in range(n)
        ])

        if network in self.bucket_q10 and network in self.bucket_q90:
            lower = np.expm1(self.bucket_q10[network].predict(X))
            upper = np.expm1(self.bucket_q90[network].predict(X))
        else:
            lower = preds * 0.9
            upper = preds * 1.1

        p_best = (
            self._safe_predict_proba(self.bucket_best_model.get(network), X)
            if network in self.bucket_best_model else None
        )
        p_top3 = (
            self._safe_predict_proba(self.bucket_top3_model.get(network), X)
            if network in self.bucket_top3_model else None
        )

        decision_scores = self.combiners[network].combine_buckets(preds, p_best, p_top3)
        best_idx = int(np.argmin(decision_scores))
        mass = _softmax(-decision_scores, temperature=0.3)

        buckets = []
        for i, b in enumerate(self.BUCKET_IDS):
            buckets.append({
                "bucket_id": b,
                "minute_start": (b - 1) * 5,
                "minute_end": b * 5,
                "predicted_min_gwei": round(float(preds[i]), 6),
                "lower": round(max(0.0, float(lower[i])), 6),
                "upper": round(max(float(lower[i]), float(upper[i])), 6),
                "decision_score": round(float(decision_scores[i]), 6),
                "probability_cheapest_mass": round(float(mass[i]), 6),
                "prob_top3_candidate": round(float(min(1.0, 3 * mass[i])), 6),
                "prob_best_bucket": round(float(0.0 if p_best is None else p_best[i]), 6),
                "prob_top3_bucket": round(float(0.0 if p_top3 is None else p_top3[i]), 6),
                "is_recommended": int(i == best_idx),
            })

        return {
            "hour": hour_h,
            "buckets": buckets,
            "best_bucket": self.BUCKET_IDS[best_idx],
            "best_value": buckets[best_idx]["predicted_min_gwei"],
        }

    def _save(self, network: str) -> None:
        payload = {
            "model_kind": self.model_kind,
            "architecture": "multi_horizon",
            "hour_model": self.hour_model.get(network),
            "hour_best_model": self.hour_best_model.get(network),
            "hour_top3_model": self.hour_top3_model.get(network),
            "hour_q10": self.hour_q10.get(network),
            "hour_q90": self.hour_q90.get(network),
            "bucket_model": self.bucket_model.get(network),
            "bucket_best_model": self.bucket_best_model.get(network),
            "bucket_top3_model": self.bucket_top3_model.get(network),
            "bucket_q10": self.bucket_q10.get(network),
            "bucket_q90": self.bucket_q90.get(network),
            "hour_features": self.hour_features.get(network, []),
            "bucket_features": self.bucket_features.get(network, []),
            "hour_bias": self.hour_bias.get(network, {}),
            "bucket_bias": self.bucket_bias.get(network, {}),
        }
        joblib.dump(payload, self.model_path / f"{network}_model.joblib")

        meta = {
            "network": network,
            "architecture": "multi_horizon",
            "hour_horizons": self.HOUR_HORIZONS,
            "bucket_ids": self.BUCKET_IDS,
            "model_kind": self.model_kind,
        }
        (self.model_path / f"{network}_model.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
        )

    def _load_all(self) -> None:
        self._load("ethereum")

    def _load(self, network: str) -> None:
        path = self.model_path / f"{network}_model.joblib"
        if not path.exists():
            return
        try:
            payload = joblib.load(path)
            self.model_kind = payload.get("model_kind", self.model_kind)
            if payload.get("hour_model") is not None:
                self.hour_model[network] = payload["hour_model"]
            if payload.get("hour_best_model") is not None:
                self.hour_best_model[network] = payload["hour_best_model"]
            if payload.get("hour_top3_model") is not None:
                self.hour_top3_model[network] = payload["hour_top3_model"]
            if payload.get("hour_q10") is not None:
                self.hour_q10[network] = payload["hour_q10"]
            if payload.get("hour_q90") is not None:
                self.hour_q90[network] = payload["hour_q90"]
            if payload.get("bucket_model") is not None:
                self.bucket_model[network] = payload["bucket_model"]
            if payload.get("bucket_best_model") is not None:
                self.bucket_best_model[network] = payload["bucket_best_model"]
            if payload.get("bucket_top3_model") is not None:
                self.bucket_top3_model[network] = payload["bucket_top3_model"]
            if payload.get("bucket_q10") is not None:
                self.bucket_q10[network] = payload["bucket_q10"]
            if payload.get("bucket_q90") is not None:
                self.bucket_q90[network] = payload["bucket_q90"]
            self.hour_features[network] = payload.get("hour_features", [])
            self.bucket_features[network] = payload.get("bucket_features", [])
            self.hour_bias[network] = payload.get("hour_bias", {})
            self.bucket_bias[network] = payload.get("bucket_bias", {})
            self.combiners[network] = DecisionCombiner()
            logger.info("Модель загружена для %s", network)
        except Exception as exc:
            logger.warning("Ошибка загрузки модели для %s: %s", network, exc)
            