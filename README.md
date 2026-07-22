# Optimizatorinator

A web service for Ethereum gas price forecasting and optimal transaction timing recommendation.

Developed as part of the graduation qualifying thesis "Performance and Functionality Analysis of EVM-Compatible Blockchains," ITMO University, 2026.

**Live demo:** https://optimizatorinator.dzhevelik.com

![Input](docs/screenshot_input.png)
![24-hour forecast](docs/screenshot_forecast.png)
![Heatmap](docs/screenshot_heatmap.png)

---

## Purpose

The system collects Ethereum block data through RPC endpoints, builds a feature representation from minute-level time series, and produces a forecast of the minimum gas price over a 24-hour horizon with five-minute granularity. Based on this forecast, the system recommends the optimal time window for submitting a transaction.

Practical application: deferred smart contract deployment and other scenarios where execution cost takes priority over minimal latency.

## Forward-Testing Results

Evaluation was conducted on a 15-day holdout period of Ethereum data:

| Metric | Optimizatorinator | Baseline (persistence strategy) |
|---|---|---|
| Hourly selection error | **0.041 gwei** | 0.272 gwei |

Superiority ratio relative to the baseline: **×6.6**. Skill score: **0.671**.

Temporal stability analysis found no systematic degradation of the model over a 14-day horizon after the training cutoff date. The system was additionally verified in the Sepolia testnet through actual smart contract deployment, with execution parameters extracted from the resulting transactions.

## Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, LightGBM |
| Data | CSV, pandas |
| Models | joblib (not included in the repository) |
| Deployment | VPS, nginx, uvicorn |

## Project Structure

```
├── backend/
│   ├── api/              # FastAPI endpoints
│   ├── core/             # RPC client
│   └── ml/               # Feature engineering, model, predictor, baselines, markers
├── scripts/
│   ├── collect_blocks_multichain.py  # Data collection
│   ├── initial_setup.py              # Model training
│   └── forward_test.py               # Forward-testing
├── pyrightconfig.json
├── .env.example
├── requirements.txt
└── README.md
```

## Setup and Usage

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in ETHERSCAN_API_KEY and ALCHEMY_API_KEY

# collect data
python scripts/collect_blocks_multichain.py --chain ethereum --days-back 365

# train the model
python scripts/initial_setup.py

# run the API
cd backend && uvicorn api.main:app --reload
```

API documentation is available at `http://localhost:8000/docs`.

## Model Weights

`*.joblib` files are not included in the repository. After data collection and running `initial_setup.py`, they are generated automatically in the `models/` directory.

## License

Academic research use only.

---

# Optimizatorinator (Русский)

Веб-сервис прогнозирования цены газа в сети Ethereum и выбора оптимального
момента отправки транзакции.

Разработан в рамках выпускной квалификационной работы «Анализ производительности
и функционала EVM-совместимых блокчейнов», ИТМО, 2026.

**Демонстрационная версия:** https://optimizatorinator.dzhevelik.com

![Ввод](docs/screenshot_input.png)
![Прогноз на 24 часа](docs/screenshot_forecast.png)
![Тепловая карта](docs/screenshot_heatmap.png)

---

## Назначение

Система собирает данные блоков Ethereum через RPC-эндпоинты, формирует
признаковое описание по минутному ряду и строит прогноз минимальной цены
газа на горизонте до 24 часов с детализацией до пятиминутного интервала.
На основе прогноза формируется рекомендация оптимального момента отправки
транзакции.

Практическое применение — отложенное развертывание смарт-контрактов и
иные сценарии, где стоимость исполнения транзакции имеет приоритет над
минимальной задержкой.

## Результаты форвард-тестирования

Оценка проведена на 15-дневной отложенной выборке Ethereum:

| Метрика | Optimizatorinator | Базовая стратегия (текущая цена) |
|---|---|---|
| Ошибка выбора момента (час) | **0,041 gwei** | 0,272 gwei |

Превосходство относительно базовой стратегии: **×6,6**. Skill score: **0,671**.

Анализ временной устойчивости не выявил систематической деградации модели
на горизонте 14 дней после даты отсечки обучения. Дополнительно проведена
верификация в тестовой сети Sepolia с развертыванием смарт-контрактов и
извлечением параметров исполнения из полученных транзакций.

## Стек

| Уровень | Технология |
|---|---|
| Backend | Python 3.11, FastAPI, LightGBM |
| Данные | CSV, pandas |
| Модели | joblib (не включены в репозиторий) |
| Деплой | VPS, nginx, uvicorn |

## Структура проекта

```
├── backend/
│   ├── api/              # FastAPI-эндпоинты
│   ├── core/             # RPC-клиент
│   └── ml/               # Признаки, модель, предиктор, бейзлайны, маркеры
├── scripts/
│   ├── collect_blocks_multichain.py  # Сбор данных
│   ├── initial_setup.py              # Обучение модели
│   └── forward_test.py               # Форвард-тестирование
├── pyrightconfig.json
├── .env.example
├── requirements.txt
└── README.md
```

## Установка и запуск

```bash
pip install -r requirements.txt
cp .env.example .env   # вписать ETHERSCAN_API_KEY и ALCHEMY_API_KEY

# сбор данных
python scripts/collect_blocks_multichain.py --chain ethereum --days-back 365

# обучение модели
python scripts/initial_setup.py

# запуск API
cd backend && uvicorn api.main:app --reload
```

Документация API доступна по адресу `http://localhost:8000/docs`.

## Веса модели

Файлы `*.joblib` не включены в репозиторий. После сбора данных и запуска
`initial_setup.py` они формируются автоматически в папке `models/`.

## Лицензия

Только для академического использования.
<img width="1086" height="732" alt="screenshot_forecast" src="https://github.com/user-attachments/assets/f3cd8b2a-dc7c-40d1-ab6e-5974ba2fb3cc" />
<img width="987" height="629" alt="screenshot_input" src="https://github.com/user-attachments/assets/797f8cc8-d7ec-459c-a8fd-1a2761b23d20" />
