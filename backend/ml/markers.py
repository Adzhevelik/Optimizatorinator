from pathlib import Path
from typing import Optional
import logging
import pandas as pd

logger = logging.getLogger(__name__)


class MarkerStore:
    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path) if path else None

    def load(self) -> pd.DataFrame:
        if self.path is None or not self.path.exists():
            return pd.DataFrame()
        if self.path.suffix.lower() == ".csv":
            df = pd.read_csv(self.path)
        elif self.path.suffix.lower() in {".parquet", ".pq"}:
            df = pd.read_parquet(self.path)
        else:
            raise ValueError(f"Неподдерживаемый формат файла: {self.path}")
        if "datetime" not in df.columns:
            raise ValueError("Файл маркеров должен содержать колонку datetime")
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("datetime").reset_index(drop=True)
        logger.info("Загружено маркеров: %d из %s", len(df), self.path)
        return df