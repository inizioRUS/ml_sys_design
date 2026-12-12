# Evaluation dataset — генератор с диапазонами строк

Замените `main.py`, `prompt.py` и `test_generator.py` в `code/gen_evals_dataset/`. Старые JSON-файлы не удаляйте. Генератор читает полные Markdown-статьи из `habr_rag_output/articles/` и автоматически подключает соседний `articles_meta.jsonl`.

## Что изменилось

- LLM получает полные статьи с локальными номерами строк и метками S1/S2. Она возвращает диапазоны строк вместо копирования цитат и числовых ID статей.
- Python извлекает оригинальные цитаты и символьные позиции из неизменённого текста, проверяет существование диапазонов, непересечение, число источников и тип вопроса.
- Формат итогового JSON, версия корпуса, правила исключения блогов и стратегия выбора кандидатов не изменились. Нумерация не используется для retrieval или чанкинга.
- Manifest дополнительно содержит `api_calls`, `rejection_reasons` и `evidence_selection`.
- `--max-api-calls` ограничивает число попыток обращения к API на весь запуск. Это не денежный лимит. При остановке уже принятые вопросы остаются в `.partial.json`; автоматическое возобновление пока не реализовано.

## Проверка без API

Из корня проекта:

```cmd
python code/gen_evals_dataset/main.py --corpus habr_rag_output/articles --dry-run
python -m unittest discover -s code/gen_evals_dataset -p test_generator.py -v
```

Зависимость генератора: `requests`. Тесты используют имитацию API и не расходуют кредиты.

## Новый пилот (Windows CMD)

```cmd
set OPENROUTER_API_KEY=ВАШ_КЛЮЧ
python code/gen_evals_dataset/main.py --corpus habr_rag_output/articles --per-type 2 --max-api-calls 12 --output code/gen_evals_dataset/rag_eval_dataset_pilot_v2.json
```

Сравните число попыток, причины отказов и смысловое качество с первым пилотом (6 успешных из 18 попыток). Фактические расходы проверяйте в OpenRouter Activity.

## Полный синтетический dev-набор (после проверки пилота)

```cmd
python code/gen_evals_dataset/main.py --corpus habr_rag_output/articles --per-type 40 --max-api-calls 180 --output code/gen_evals_dataset/rag_eval_dataset_v2.json
```

Если лимит исчерпан, не удаляйте частичный результат. Новый запуск не подхватывает его автоматически. Не используйте `--overwrite`, если хотите сохранить результаты. Синтетическая разметка требует ручной проверки корректности ответа, достаточности доказательств, незаменимости всех источников для multi_document и отсутствия альтернативных релевантных документов. Это dev-набор, не независимый финальный тест.
