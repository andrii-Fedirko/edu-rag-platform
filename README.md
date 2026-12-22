# Adaptive Education RAG

МVP адаптивної освітньої платформи: завантаження конспектів, пошук релевантних фрагментів у ChromaDB, генерація квізу та оцінювання відповіді з цитатами. API побудовано на FastAPI, SQLAlchemy зберігає документи/чанки/квізи/спроби, а Pydantic v2 перевіряє структуровані відповіді. LLM-провайдери перемикаються через `.env`: `mock`, `ollama` або `openai`.

## Локальний запуск

Потрібен Python 3.11+.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload
```

Для локального безпечного запуску лишіть `LLM_PROVIDER=mock`. Щоб використовувати Ollama, встановіть Ollama, завантажте `qwen3:4b-instruct` та `embeddinggemma:latest`, а в `.env` задайте `LLM_PROVIDER=ollama`. Таймаут HTTP-запитів налаштовується через `OLLAMA_TIMEOUT_SEC` (типово 120 секунд). Для OpenAI вкажіть `LLM_PROVIDER=openai` та `OPENAI_API_KEY`. PostgreSQL підтримується через `DATABASE_URL`, наприклад `postgresql://user:password@localhost:5432/learning`.

API-документація доступна на `http://localhost:8000/docs`. Приклад завантаження документа:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/ingest -ContentType 'application/json' -Body '{"title":"Python","filename":"python_basics.md"}'
```

Також `/ingest` приймає `title` і `content`. Конспекти-файли обмежені `.txt`/`.md` у `data/sample_docs/`. Запустіть перевірки командою `pytest -q`, а оцінювання golden прикладів — `python -m app.evals`.

## Docker Compose

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Сервіс API публікується на `http://localhost:8000`; томи зберігають дані у `data/` і `chroma_db/`. Стандартний профіль використовує mock-провайдера і не потребує ключів чи GPU.

Для Ollama, запущеної на хості, задайте `LLM_PROVIDER=ollama` у `.env`. Compose передає API URL `http://host.docker.internal:11434`; окрема ChromaDB-колекція створюється для кожної embedding-моделі, щоб не змішувати вектори різної розмірності.

## Архітектура

- `app/main.py`: HTTP API, JSON-логування, валідація та збереження спроб.
- `app/rag.py`: чанкінг з розміром 600 символів і перекриттям 100, embeddings і top-K пошук у локальному ChromaDB.
- `app/agent.py`, `app/llm.py`: формування та перевірка структурованого результату, адаптери Ollama/OpenAI/mock.
- `app/db.py`: SQLAlchemy-моделі Document, Chunk, Quiz і Attempt.
- `app/guardrails.py`: обмеження вводу та блокування типових prompt-injection фраз.

## Team Charter

**Ролі (заповнює команда):**

| Роль | Відповідальний | Зона відповідальності |
|---|---|---|
| Product Owner | Ім'я | Пріоритети та критерії приймання |
| Tech Lead | Ім'я | Архітектура та рев'ю |
| Backend / AI Engineer | Ім'я | API, RAG та інтеграція LLM |
| QA Engineer | Ім'я | Тести, golden-набір та регресія |

**Правила Git Flow:** `main` містить стабільний стан; нові зміни ведуться у короткоживучих `feature/<назва>` або `fix/<назва>` гілках. Зміни потрапляють у `main` через Pull Request з описом, тестами та щонайменше одним рев'ю. Коміти мають бути невеликими й описовими; секрети, `.env`, бази та локальні індекси не комітяться.
