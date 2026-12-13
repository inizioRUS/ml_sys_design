## 1. Поиск

| Метрика | BM25 | Dense | Hybrid |
|---|---:|---:|---:|
| recall_at_5 | 0.8542 | 0.9000 | 0.9292 |
| recall_at_10 | 0.8833 | 0.9333 | 0.9667 |
| hit_at_10 | 0.9333 | 0.9667 | 0.9833 |
| mrr_at_10 | 0.8556 | 0.8889 | 0.9056 |
| all_sources_hit_at_10_multi | 0.7000 | 0.8000 | 0.9000 |
| p95_latency_s | 4.1600 | 4.3600 | 4.5600 |


## 2. Сравнение RAG

| Метрика | Baseline | Agentic |
|---|---:|---:|
| answer_quality | 4.3333 | 4.7333 |
| correctness | 4.3333 | 4.7333 |
| completeness | 4.3333 | 4.7333 |
| groundedness | 4.3333 | 4.7333 |
| recall_at_10 | 0.9667 | 0.9917 |
| p95_latency_s | 8.4600 | 11.4600 |
| p95_ttft_s | 5.6000 | 7.6000 |
| mean_cost_usd | 0.0030 | 0.0062 |
| error_rate | 0.0000 | 0.0000 |

| Тип вопроса | Baseline AQ | Agentic AQ | Прирост |
|---|---:|---:|---:|
| factual | 4.700 | 4.850 | +0.150 |
| multi_document | 4.100 | 4.550 | +0.450 |
| compositional | 4.200 | 4.800 | +0.600 |

## 3. Проверка критериев Go

| Критерий | Порог | Значение в сводке | Соответствие порогу |
|---|---:|---:|---|
| AQ агента | ≥4 | 4.733 | Да |
| Прирост AQ | ≥0,3 | +0.400 | Да |
| Прирост compositional | ≥0,5 | +0.600 | Да |


## 4. Отчёты и метрики

| Режим | Отчёт | Метрики |
|---|---|---|
| bm25 | [report](bm25/report.md) | [summary](bm25/summary.json) |
| dense | [report](dense/report.md) | [summary](dense/summary.json) |
| hybrid | [report](hybrid/report.md) | [summary](hybrid/summary.json) |
| full | [report](full/report.md) | [summary](full/summary.json) |
