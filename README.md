# Детектор сгенерированных веб-текстов

Классификатор для русских и английских веб-страниц на базе 5-fold ансамбля `Qwen/Qwen3-0.6B-Base + LoRA`. На вход подается только текст без метаданных; на выход выдаются числовой скор (средний логит по 5 фолдам) и бинарное решение `pred` по порогу `0.08691406`.

- [Отчет в PDF](REPORT.pdf), [исходник отчета](REPORT.md) и [метрики всех методов](results/metrics.csv)
- [Карточка корпуса](DATA_CARD.md), [корпус пар](data/pairs.parquet) и [выровненные пары](data/matched.parquet)
- [Доли LLM-текста в Common Crawl](cc_share.csv) и [оценки по темам](results/cc_topics.csv)
- [Конфигурация инференса](weights/config.json) и [адаптеры весов](weights/)

## 1. Установка и разметка закрытой выборки

Проверено на Linux x86-64 (Python 3.12, PyTorch 2.8, CUDA 12.8, NVIDIA RTX 3090 24 GiB). Инференс `predict.py` полностью автономен и не зависит от `catboost`, `scikit-learn` или `pandas`: нужны только 5 пакетов из `requirements.txt` (`torch`, `transformers`, `safetensors`, `numpy`, `huggingface-hub`) и одна CUDA GPU с BF16 (пик ~13.7 GiB VRAM на 3 000 текстах; работает и на CPU).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py
python predict.py --input input.jsonl --output predictions.csv
```

Обученные LoRA-адаптеры лежат прямо в репозитории (`weights/decoder_fold0..4.safetensors`, `5 x 4.53 MiB = 22.7 MiB`). Команда `python fetch.py` заранее скачивает закрепленную ревизию `Qwen/Qwen3-0.6B-Base` (`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`) в локальный кэш Hugging Face. При запуске `predict.py` принудительно выставляет `HF_HUB_OFFLINE=1` и `TRANSFORMERS_OFFLINE=1`, поэтому во время разметки сетевых обращений нет (в офлайн-среде достаточно перенести кэш модели `Qwen/Qwen3-0.6B-Base` в `HF_HOME`).

Формат входа: UTF-8 JSONL (`{"id": "...", "text": "..."}`), также поддерживается `.parquet` для локальной проверки. Выход: CSV с заголовком `id,score,pred`, без `NaN`/`inf`, с сохранением всех входных `id`. Повторный запуск на одном и том же файле дает идентичные `pred` и `score_max_delta = 0.0` (в BF16 порядок группировки длин зависит от состава входного файла, поэтому при сравнении подвыборки с полным файлом возможен небольшой сдвиг логитов без изменения решений).

## 2. Самопроверка

```bash
python predict.py --input sample_input.jsonl --output sample_predictions.csv
python predict.py --input data/public.parquet --output predictions.csv
python evaluate.py --labels data/public.parquet --predictions predictions.csv
```

Для полной проверки таблиц, формул `cc_share.csv` и воспроизводимости на CPU (нужен `pip install -r requirements-research.txt`):

```bash
sha256sum --check SHA256SUMS
python verify.py --cpu
```

Полный прогон скорости, граничных входов (пустые строки, эмодзи, 650k символов, ведущие нули и запятые в `id`) и повторного детерминизма на 3 000 документах:

```bash
python verify.py --gpu --public data/public.parquet
```

- Скорость на RTX 3090 (3 000 документов, два независимых запуска): **~191.5 с** (~3.2 мин при лимите 30 мин), пик **13.7 GiB VRAM**, `decisions_changed = 0`, `score_max_delta = 0.0`.
- Независимые OOF-метрики на 4 113 документах ([public_oof.csv](results/public_oof.csv)): `PR-AUC = 0.9658`, `ROC-AUC = 0.9855`, `F1 = 0.9143` (порог `0.0869`), на скрытых генераторах (LOGO) `TPR@1% = 0.8480`.

## 3. Структура проекта

Весь код сведен к 7 коротким модулям на стандартных библиотеках (`transformers.Trainer`, `peft`, `sentence-transformers`, `scikit-learn`, `lightgbm`, `catboost`, `datasets`, `datasketch`, `textstat`, `scipy.stats`, `matplotlib`):

| Файл | Назначение |
| --- | --- |
| `predict.py` | Автономный инференс 5-fold `Qwen3-0.6B-Base + LoRA` (JSONL -> CSV) |
| `fetch.py` | Скачивание закрепленных ревизий открытых моделей с Hugging Face |
| `data.py` | Дедупликация (`datasketch.MinHashLSH`), групповые фолды, стриминг FineWeb (`datasets`), генерация пар и аудит конфаундеров |
| `train.py` | Обучение всех семейств: TF-IDF/Kaggle `VotingClassifier`, `textstat` + CatBoost, `SentenceTransformer`, `transformers.Trainer` + `peft`, zero-shot LLM-судья и сборка `weights/config.json` (`freeze`) |
| `eval_cc.py` | Расчет метрик через `evaluate.py`, долей Common Crawl (`cc_share.csv`), доверительных интервалов (`scipy.stats.binomtest`) и графика `results/cc_share.svg` |
| `verify.py` | Проверка всех таблиц и `cc_share.csv` на CPU (`--cpu`) и тест скорости/детерминизма/граничных входов на GPU (`--gpu`) |
| `evaluate.py` | Официальный скрипт подсчета метрик курса |
