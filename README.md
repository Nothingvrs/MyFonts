> Проект в портфолио: [Роман Верещагин — сайт-резюме](https://nothingvrs.github.io/resume-site/)

# MyFonts — определение кириллических шрифтов по изображению

Веб-сервис: пользователь загружает скриншот с текстом — модель возвращает топ-5 шрифтовых семейств с оценкой уверенности.

Специализация — **кириллица**. Обычный OCR с русскими шрифтами справляется плохо, поэтому вместо распознавания текста здесь **CNN-классификация** (EfficientNet-B0) с multi-scale patch extraction и weighted voting.

## Результаты

| Метрика | Значение |
|---|---|
| Модель | EfficientNet-B0 (ImageNet pretrained) |
| Классы | 20 шрифтовых семейств |
| Val accuracy | **94%** |
| Новые фразы (generalization) | **93.4%** top-1 / **98.4%** top-3 |

Обученные семейства: Roboto, Exo2, PFEncoreSansPro, LytigaPro, MazzardM, Montserrat, NoahHead, Noah, Piazzolla, AlumniSans, FiraSans, Bitter, Qanelas, NoahGrotesque, Gilroy, MazzardH, NoahText, DINPro, MazzardL и др.

## Как запустить

Нужны: Node 20+, Python 3.11+, GPU (CUDA) для инференса/обучения.

```bash
cd MyFonts
npm install

# backend: Python 3.11 + torch/torchvision (см. backend/requirements.txt)
cd backend
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# из корня — backend + frontend
npm start
```

- Фронтенд: http://localhost:5173
- API: http://localhost:8000 (docs: `/docs`)

Веса модели: `backend/app/services/font_identifier/weights/best_model.pth`.

## Архитектура

```
MyFonts/
├── src/                          React 19 + TypeScript + Vite + Tailwind
│   ├── components/               ImageUploader, FontAnalyzer, ResultsDisplay, LottieScanner
│   └── services/apiClient.ts
└── backend/                      FastAPI + PyTorch
    ├── app/
    │   ├── main.py               API endpoints
    │   ├── services/
    │   │   ├── font_analyzer.py              оркестратор
    │   │   ├── font_identifier_service.py    обёртка над CNN
    │   │   └── font_identifier/              ML-модуль
    │   │       ├── inference.py              загрузка весов, предсказание
    │   │       ├── train.py                  обучение
    │   │       ├── generate_dataset.py       синтетический датасет
    │   │       └── weights/best_model.pth    прод-веса
    │   └── models/font_models.py
    ├── assets/fonts/             TTF/OTF коллекция (1.6 ГБ, не в git)
    ├── requirements.txt
    └── run.py
```

### Пайплайн определения

1. Фронт отправляет изображение на `POST /api/analyze-font`
2. `FontIdentifierService` грузит EfficientNet-B0 из `weights/best_model.pth`
3. `inference.py` режет картинку на multi-scale patches (0.5×–1.5× от 224)
4. Softmax по батчу патчей → weighted average (крупные сcales весомее)
5. Топ-5 семейств с confidence (0–1) → UI с прогресс-барами

## API

| Endpoint | Method | Описание |
|---|---|---|
| `/api/health` | GET | статус сервера и модели |
| `/api/analyze-font` | POST | multipart `file` → топ-5 шрифтов |

```json
{
  "success": true,
  "message": "Found 5 font matches",
  "matches": [
    {
      "font_info": { "name": "Roboto", "category": "sans-serif", "cyrillic_support": true },
      "confidence": 0.95,
      "match_details": { "method": "cnn_classifier" }
    }
  ],
  "processing_time": 0.45
}
```

## Обучение

Датасет генерируется синтетически из TTF/OTF (`backend/assets/fonts/`).

```bash
# генерация (20 семейств × 10K картинок)
backend/app/services/font_identifier/run_generate.bat

# обучение EfficientNet-B0
backend/app/services/font_identifier/run_train.bat

# масштабирование: EfficientNet-B2, 500 семейств
backend/app/services/font_identifier/run_train_b2_500.bat
```

Датасет и чекпоинты обучения живут вне репозитория (`D:\MyFonts_dataset`, `D:\MyFonts_checkpoints`).

## Технологии

**Frontend:** React 19, TypeScript, TailwindCSS 4, Vite, react-dropzone, lottie-web

**Backend:** FastAPI, PyTorch (EfficientNet-B0/B2), Pillow, NumPy

**ML:** синтетический датасет → EfficientNet (ImageNet) → multi-scale patch inference + weighted voting
