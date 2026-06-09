# Optimizatorinator

Веб-сервис прогнозирования цены газа в сети Ethereum и выбора оптимального
момента отправки транзакции.

Разработан в рамках выпускной квалификационной работы «Анализ производительности
и функционала EVM-совместимых блокчейнов», ИТМО, 2026.

Развернутый прототип: https://optimizatorinator.dzhevelik.com

---

## Что делает

Собирает данные блоков Ethereum через RPC, строит признаки по минутному ряду
и прогнозирует минимальную цену газа на горизонте до 24 часов с детализацией
до 5-минутного окна. Рекомендует оптимальный час и интервал отправки транзакции.

На форвард-тесте (15-дневная отложенная выборка) ошибка выбора момента —
**0,041 gwei** против **0,272 gwei** у базовой стратегии (×6,6), skill score **0,671**.

---

## Стек

| Уровень  | Технология                         |
|----------|------------------------------------|
| Backend  | Python 3.11, FastAPI, LightGBM     |
| Данные   | CSV, pandas                        |
| Модели   | joblib (не включены в репозиторий) |
| Деплой   | VPS, nginx, uvicorn                |

---

## Структура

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

## Быстрый старт

```bash
pip install -r requirements.txt
cp .env.example .env   # вписать ETHERSCAN_API_KEY и ALCHEMY_API_KEY

# собрать данные
python scripts/collect_blocks_multichain.py --chain ethereum --days-back 365

# обучить модель
python scripts/initial_setup.py

# запустить API
cd backend && uvicorn api.main:app --reload
```

---

## Веса модели

Файлы `*.joblib` в репозиторий не включены. После сбора данных и запуска
`initial_setup.py` они сохранятся в папку `models/` автоматически.

---

## Лицензия

Только для академического использования.