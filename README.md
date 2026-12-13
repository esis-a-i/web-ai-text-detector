# Детектор сгенерированных веб-текстов

Бинарный классификатор русских и английских веб-страниц на базе 5-fold ансамбля `VoightKampffLabs/voi-slop-detect-4B` (`Qwen/Qwen3.5-4B`) с PEFT LoRA-адаптерами (ранг 8 в верхних 16 блоках). На вход подается только текст без метаданных; на выход выдаются числовой скор (средний z-стандартизованный логит по пяти фолдам) и бинарное решение `pred` по порогу `0.721715`.

- [Отчет в PDF](REPORT.pdf), [исходник отчета](REPORT.md) и [метрики всех методов](results/metrics.csv)
- [Карточка корпуса](DATA_CARD.md), [корпус пар](data/pairs.parquet) и [выровненные пары](data/matched.parquet)
- [Доли LLM-текста в Common Crawl](cc_share.csv) и [оценки по темам](results/cc_topics.csv)
- [Конфигурация инференса](weights/config.json) и [PEFT-адаптеры](weights/)

## 1. Установка и разметка закрытой выборки

Проверено на Linux x86-64 (Python 3.12 и чистый Python 3.13 venv, CUDA 12.8/13.2, NVIDIA RTX 3090 24 GiB). Инференс `predict.py` автономен и не требует `catboost`, `scikit-learn` или `pandas`: достаточно пакетов из `requirements.txt` (`torch`, `transformers>=5.6.2`, `peft`, `safetensors`, `numpy`, `huggingface-hub`, `flash-linear-attention`, `einops`) и одной CUDA GPU с BF16 (пик 20.8 GiB VRAM при `batch_size=32`; на A100/H100 80 GB работает с большим запасом, при необходимости можно передать `--batch-size 16`).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py
python predict.py --input input.jsonl --output predictions.csv
```

Пять обученных PEFT-адаптеров лежат в репозитории (`weights/fold0..4/adapter_model.safetensors`, по `15.27 MB`, суммарно `76.4 MB`). Команда `python fetch.py` заранее скачивает закрепленную ревизию `VoightKampffLabs/voi-slop-detect-4B` (`2d90d6364b6ea8686479ce8e3bb6237fec064c7d`, лицензия Apache-2.0) в локальный кэш Hugging Face. Во время разметки `predict.py` принудительно выставляет `HF_HUB_OFFLINE=1` и `TRANSFORMERS_OFFLINE=1` и отключает сетевую загрузку ядер (`use_kernels=False`), поэтому сетевых запросов при инференсе нет. В изолированной офлайн-среде достаточно перенести кэш базовой модели в `HF_HOME`.

Формат входа: UTF-8 JSONL (`{"id": "...", "text": "..."}`), также поддерживается `.parquet` для локальной проверки. Выход: CSV с заголовком `id,score,pred`, без `NaN`/`inf`, ровно по одной строке на каждый входной `id`. Повторный запуск на одном и том же файле дает идентичные решения (`decisions_changed = 0`, `score_max_delta = 0.0`).

## 2. Самопроверка

```bash
python predict.py --input sample_input.jsonl --output sample_predictions.csv
python predict.py --input data/public.parquet --output predictions.csv
python evaluate.py --labels data/public.parquet --predictions predictions.csv
```

Проверка таблиц, формул `cc_share.csv` и контрольных сумм на CPU (нужен `pip install -r requirements-research.txt`):

```bash
sha256sum --check SHA256SUMS
python verify.py --cpu
```

Полная проверка скорости, граничных входов (пустые строки, эмодзи, 650 000 символов, ведущие нули и запятые в `id`) и повторного детерминизма на 3 000 документах:

```bash
python verify.py --gpu --public data/public.parquet
```

- Скорость на NVIDIA RTX 3090 (3 000 документов, два независимых запуска): `1020.6 с` и `1022.2 с` (~17 мин при лимите 30 мин; на A100/H100 80 GB ~6-7 мин), пик `20.8 GiB VRAM`, `decisions_changed = 0`, `score_max_delta = 0.0`.
- Проверка в чистом venv с нуля по `requirements.txt` на `sample_input.jsonl`: 0 расхождений в `pred`.
- Независимые 5-fold OOF-метрики на 4 113 документах ([public_oof.csv](results/public_oof.csv)): `PR-AUC = 0.9855`, `ROC-AUC = 0.9930`, `TPR@1% = 0.9285` (`EN 0.948`, `RU 0.809`, `other 0.846`), `F1 = 0.9459` (строгий CV-порог; `0.9481` при фиксированном медианном пороге `0.721715`).

## 3. Структура проекта

Код сведен к 6 коротким модулям (~500 строк) и официальному `evaluate.py` на стандартных библиотеках (`transformers`, `peft`, `datasets`, `semhash`, `scikit-learn`, `lightgbm`, `catboost`, `textstat`, `sentence-transformers`, `scipy.stats`, `matplotlib`, `openai`):

| Файл | Назначение |
| --- | --- |
| `predict.py` | Автономный офлайн-инференс 5-fold `voi-slop-detect-4B` + `peft.PeftModel` (JSONL -> CSV) |
| `fetch.py` | Скачивание закрепленных ревизий моделей с Hugging Face |
| `data.py` | Семантическая дедупликация (`semhash`), групповые фолды, стриминг FineWeb (`datasets`), генерация пар и аудит конфаундеров |
| `train.py` | Обучение всех семейств: TF-IDF / `VotingClassifier`, `textstat` + CatBoost, `SentenceTransformer`, `transformers.Trainer` + `peft.LoraConfig`, zero-shot LLM-судья |
| `eval_cc.py` | Расчет OOF-метрик через `evaluate.py`, долей Common Crawl (`cc_share.csv`), интервалов (`scipy.stats.binomtest`) и графика `results/cc_share.svg` |
| `verify.py` | Проверка всех таблиц и `cc_share.csv` на CPU (`--cpu`) и прогон скорости/детерминизма/граничных входов на GPU (`--gpu`) |
| `evaluate.py` | Официальный скрипт подсчета метрик курса |
