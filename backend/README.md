# MyFonts Backend

FastAPI-сервис для определения шрифтов по изображениям с использованием CNN (EfficientNet-B0).

## Запуск

```bash
cd E:\MyFonts\MyFonts\backend
.venv\Scripts\python.exe run.py
```

Сервер: http://localhost:8000
Документация: http://localhost:8000/docs

## Структура

```
backend/
├── app/
│   ├── main.py                              FastAPI endpoints
│   ├── services/
│   │   ├── font_analyzer.py                 Оркестратор анализа
│   │   ├── font_identifier_service.py       Обёртка над CNN
│   │   └── font_identifier/                 CNN-модуль
│   │       ├── inference.py                 Загрузка модели, предсказание
│   │       ├── train.py                     Обучение
│   │       ├── generate_dataset.py          Генерация синтетического датасета
│   │       ├── dataset.py                   Dataset class
│   │       ├── test_generalization.py       Тест обобщения
│   │       ├── test_real.py                 Тест на реальных картинках
│   │       ├── test_synthetic.py            Тест на синтетических
│   │       ├── weights/                     Веса для продакшена
│   │       │   └── best_model.pth
│   │       └── run_*.bat                    Батники для обучения/генерации
│   └── models/
│       └── font_models.py                   Pydantic модели
├── .venv/                                   Python 3.11 + torch + torchvision
├── assets/fonts/                            5957 TTF/OTF шрифтов
├── requirements.txt
└── run.py                                   Запуск сервера
```

## API

| Endpoint | Method | Описание |
|---|---|---|
| `/api/health` | GET | Статус сервера и модели |
| `/api/analyze-font` | POST | Определение шрифта (multipart/form-data, поле `file`) |

## Зависимости

- FastAPI + Uvicorn
- PyTorch 2.5.1+cu121 (CUDA)
- torchvision 0.20.1+cu121
- Pillow, NumPy

## Обучение

```bash
# Генерация датасета
.venv\Scripts\python.exe -m app.services.font_identifier.generate_dataset --num-families 100 --samples-per-family 20000 --fresh

# Обучение
.venv\Scripts\python.exe -m app.services.font_identifier.train --resume --epochs 50 --target-acc 95.0 --batch-size 32 --num-workers 2
```

Чекпоинты сохраняются в `D:\MyFonts_checkpoints\`.
Веса для продакшена: `font_identifier/weights/best_model.pth` (копировать вручную).
