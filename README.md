# Data Assistant

AI-чат на FastAPI + Jinja2 + HTMX, который использует OpenAI API для ответов по данным и анализу изображений. Ассистент настроен как **финансовый аналитик данных** с акцентом на выручку, расходы, прибыль и динамику показателей.

## Что умеет

- принимать обычные текстовые сообщения;
- загружать CSV, Excel, JSON и изображения;
- использовать OpenAI для анализа контекста, данных и изображений;
- строить `line`, `bar`, `histogram` и **`pie`** графики в PNG;
- собирать DOCX-отчёты;
- сохранять markdown-summary;
- показывать и скачивать артефакты прямо из чата;
- работать через HTTP-прокси для доступа к OpenAI API.

## Настройка OpenAI

Создайте файл `.env` в корне проекта:

```env
APP_NAME=DataAssistant
APP_HOST=0.0.0.0
APP_PORT=8000
MAX_FILE_SIZE=10MB
UPLOAD_DIR=storage/uploads
OUTPUT_DIR=storage/outputs
LOG_LEVEL=INFO

OPENAI_API_KEY=your_api_key
OPENAI_PROXY=http://login:password@ip:port
OPENAI_MODEL=gpt-4o-mini
OPENAI_MAX_HISTORY_MESSAGES=8
```

**Примечание**: `OPENAI_PROXY` опционален. Используйте его, если требуется доступ к OpenAI через HTTP-прокси.

## Локальный запуск

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Откройте `http://localhost:8000`.

## Docker

```bash
docker compose up --build -d
```

## Пример данных

Используйте файл `examples/sample_sales.csv`.
