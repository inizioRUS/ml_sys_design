# ДЗ №3 — минимальные standalone-скрипты

Папка для запуска экспериментов без backend, FastAPI, LangGraph, Telegram, Asana, HTTP-загрузки статей, Redis, PostgreSQL, Langfuse и внешних tools. Основное приложение не изменяется. Сохранены принципы исходных модулей: Qdrant с dense/sparse-векторами, OpenRouter, planner/retrieval/verifier/writer. Это упрощённые самостоятельные реализации, а не импорт старых модулей.

## Установка

Распаковать содержимое архива в корень репозитория (появится `code/hw3/`). Все команды ниже запускать из корня проекта в Windows CMD, в активированном Python 3.11 окружении. Для CUDA сначала установить подходящую сборку PyTorch, если требуется; иначе E5 будет работать на CPU.

```cmd
python -m pip install -r code/hw3/requirements.txt
```

Нужен работающий Qdrant по `http://localhost:6333` (совместимый с Query API и RRF, например 1.15). Если он уже запущен, второй экземпляр не нужен. При другом адресе: `set QDRANT_URL=http://localhost:6333` (заменить на фактический адрес).

Данные должны находиться здесь (или передать пути через `--help`):

```text
habr_rag_output/articles/110....md
habr_rag_output/articles_meta.jsonl
code/gen_evals_dataset/rag_eval_dataset_v2.json
code/gen_evals_dataset/rag_eval_dataset_v2.manifest.json
```

## 1. Подготовка корпуса

```cmd
python code/hw3/prepare.py --dry-run
python code/hw3/prepare.py
```

Первый запуск сверяет полный хеш корпуса со старым генератором, не скачивает модель и не выполняет запросы к LLM. Ожидается 432 статьи; 60 исключённых при генерации QA остаются в поисковом корпусе. Второй строит чанки по реальным токенам E5 (по умолчанию 480 + overlap 64, префикс и специальные токены укладываются в 512). Чанки сохраняют оригинальный текст, ID и смещения. Результат: `habr_rag_output/hw3/chunks.jsonl` и `chunks.manifest.json`. Не добавлять большие файлы в Git. Это новый вариант fixed-480, а не точное воспроизведение прежнего EDA fixed-512.

## 2. Загрузка в Qdrant

```cmd
python code/hw3/ingest.py
```

На CPU можно уменьшить batch: `--device cpu --batch-size 8`; при наличии корректно установленного CUDA PyTorch: `--device cuda --batch-size 16`. E5 и BM25 считаются локально. При первом запуске нужны интернет и место на диске для скачивания весов/ресурсов. Создаётся новая коллекция `hw3_<хеш чанков>` с именованными векторами dense/BM25; старая коллекция не удаляется. После успешной загрузки сохраняется `habr_rag_output/hw3/index.json`. При повторном запуске существующую коллекцию использовать через этот index.json, а не повторно считать векторы. Если загрузка оборвалась, можно запустить с новым `--collection hw3_retry` (старую коллекцию скрипт не трогает). Полный хеш корпуса + хеш чанков + конфигурация записываются в манифест.

## 3. Бесплатная оценка поиска

```cmd
python code/hw3/evaluate.py --retrieval-only --mode bm25 --output habr_rag_output/hw3/bm25
python code/hw3/evaluate.py --retrieval-only --mode dense --output habr_rag_output/hw3/dense
python code/hw3/evaluate.py --retrieval-only --mode hybrid --output habr_rag_output/hw3/hybrid
```

В каждом каталоге `results.jsonl`, `summary.json`, `report.md`, `run_config.json`. Сравнить Recall@10 и MRR@10, выбрать один метод для обеих архитектур. BM25 использует русскую языковую настройку FastEmbed, IDF в Qdrant и стандартные остальные параметры FastEmbed. Hybrid — RRF (в исходном архиве был DBSF). Reranker отключён. По умолчанию 60 кандидатов, 10 уникальных документов, максимум 20 чанков и 24 000 символов сериализованного контекста. Поиск без LLM бесплатен по OpenRouter.

## 4. Два самостоятельных pipeline

```cmd
set OPENROUTER_API_KEY=YOUR_KEY
set OPENROUTER_MODEL=openai/gpt-4.1-mini
set JUDGE_MODEL=deepseek/deepseek-v3.2
python code/hw3/baseline.py --mode hybrid --question "Чем Circuit Breaker отличается от Retry?"
python code/hw3/agentic.py --mode hybrid --question "Чем Circuit Breaker отличается от Retry?"
```

Ключ не хранить в Git. Модели — настраиваемые, по умолчанию generator совпадает с backend из архива, judge совпадает с моделью генератора QA (возможное смещение судьи нужно указать; для независимого test выбрать/калибровать судью отдельно). Оба pipeline используют один Search и один промпт финального ответа. Baseline: один поиск и один LLM-вызов. Agentic: план первого запроса, поиск, проверка достаточности и формирование следующего запроса при необходимости, максимум три поиска, максимум четыре LLM-вызова (план + до двух проверок + финальная генерация). После третьего поиска — финальный ответ с инструкцией сообщить о нехватке данных. Никаких внешних tools, загрузки Habr или изменений в сторонних системах. Вывод — JSON с ответом, цитируемыми URL, контекстом, временем, токенами и стоимостью при наличии usage. TTFT не измеряется (не streaming).

## 5. Оценивание обоих pipeline

Сначала 12 вопросов (4 на тип, seed 42), затем — весь dev. Подставить выбранный на этапе 3 метод вместо hybrid в обеих командах.

```cmd
python code/hw3/evaluate.py --mode hybrid --limit 12 --output habr_rag_output/hw3/pilot
python code/hw3/evaluate.py --mode hybrid --output habr_rag_output/hw3/full
```

Пилот — максимум 84 LLM-вызова без повторов; полный dev — максимум 840, включая судью (одна оценка из трёх критериев за вызов на каждый ответ). Проверить реальный расход после пилота, не запускать полный без достаточного бюджета. Лимит бюджета в долларах не реализован; можно ограничить кредит ключа на стороне OpenRouter. При ошибке выполнение останавливается и записывает уже полученные результаты. Повторить с той же командой и `--resume`, чтобы продолжить с необработанных записей; уже записанные ошибки тоже считаются выполненными и не оплачиваются повторно. Для нового чистого прогона указать другой --output. Не менять коллекцию во время эксперимента. Стоимость из usage может отсутствовать; тогда отчёт показывает пропуск, а не $0. Системные и judge-расходы разделены.

`report.md`: Recall@5/10, Hit@10, MRR@10, All-sources Hit@10 на multi_document, Correctness/Completeness/Groundedness, Answer Quality, p50/p95 задержки, цена, шаги, ошибки и разрез по типам. Оценки ответов усредняются по успешно оценённым, количество таких ответов указано. Результаты всех 120 dev-вопросов остаются предварительными; смысловой аудит, ручной test, калибровка судьи, TTFT и bootstrap не реализованы в минимальном варианте. Фактических результатов до запуска нет.

Для проверки нескольких схем чанкинга: повторить `prepare.py --chunk-size 256 --overlap 32 --output habr_rag_output/hw3/chunks256.jsonl`, затем `ingest.py --chunks habr_rag_output/hw3/chunks256.jsonl --output habr_rag_output/hw3/index256.json`, затем retrieval-only с `--index habr_rag_output/hw3/index256.json` и отдельным `--output`. Не использовать чанк 1024 напрямую в E5. Выбранная схема и retrieval фиксируются перед сравнением архитектур.

## Проверки

```cmd
cd code/hw3
python -m unittest -v test_minimal
```

Девять локальных тестов с заглушками Search/LLM и токенизатора. Для полного интеграционного теста необходимы исходный corpus, Qdrant и модели. Установленные версии основных пакетов фиксируются в `run_config.json`, но строгого lock-файла и pin ревизий моделей нет; для повторяемости окружения после установки можно сохранить `python -m pip freeze`. Внешние LLM могут возвращать разные ответы даже при temperature=0.
