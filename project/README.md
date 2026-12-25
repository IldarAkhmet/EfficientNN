# Data Efficiency: ModernBERT на 10% SST-2

**Финальный проект по Efficient Deep Learning / Data Efficiency.** Репозиторий содержит исходный код экспериментов, зафиксированные результаты, индексы выборок, журналы и презентацию для защиты.

## Исследовательский вопрос

Может ли осмысленный отбор 10% обучающих примеров обеспечить преимущество перед случайной стратифицированной выборкой? Сравниваем качество, разнообразие и информативность примеров; проверяем составные стратегии. Исходная обзорная статья: Qin et al., *Unleashing the Power of Data Tsunami* (https://arxiv.org/abs/2408.02085). Это обзор **instruction tuning**, а текущая работа — **адаптация критериев отбора к supervised sentiment classification**, не прямое воспроизведение экспериментов статьи. Архитектура: ModernBERT-base (https://arxiv.org/abs/2412.13663).

## Данные и честное сравнение

- GLUE/SST-2, train **67 349**, validation **872**; публичный test не содержит доступных меток.
- Все подмножества = **6 735** уникальных примеров из train; сохраняется баланс классов **2 978 / 3 757**. Full baseline использует 67 349.
- Единый validation и независимая инициализация из `answerdotai/ModernBERT-base` для каждого запуска. **Никакой отбор по validation**.
- Batch size 32, LR 2e-5, max length 128, **10 эпох**, AdamW, seed **42**; лучшие метрики по validation, в CSV дополнительно final metrics. Проверяйте `config.json` каждого метода.
- Accuracy и бинарный F1, количество токенов, время обучения, learning curves. Метрика **best validation accuracy** смещена оптимистично из-за выбора лучшей эпохи по тому же validation; отдельного независимого test в архиве нет.

## Методы отбора

| Семейство | Реализации |
|---|---|
| База | `full_100`, `random` |
| Эвристики | `shortest`, `longest` (ModernBERT tokenizer) |
| Качество/сложность | `easy_loss`, `hard_loss`, `medium_difficulty` (40–60 перцентили loss внутри классов) |
| Неопределённость/важность | `uncertainty_entropy`, `uncertainty_margin`, `el2n` |
| Семантическое разнообразие | `diversity_kmeans`, `diversity_kcenter` |
| Комбинации | `hybrid`, `random90_hard10`, `random75_hard25`, `random50_hard50` |

Proxy: `distilbert/distilbert-base-uncased-finetuned-sst-2-english`; embeddings: `sentence-transformers/all-MiniLM-L6-v2`. Кэшируем scores/embeddings. **Важное ограничение:** proxy уже был обучен на SST-2, поэтому его оценки по train могут быть смещены; это не независимая out-of-fold оценка сложности. Два ряда методик приводят к идентичным индексам на бинарной задаче: `el2n` ≡ `hard_loss`, `uncertainty_margin` ≡ `uncertainty_entropy`; повторных обучений для них нет. `diversity_kmeans` реализован через 256 MiniBatchKMeans-кластеров на класс и циклический выбор представителей, а не через 6735 кластеров. `diversity_kcenter` — **приближённый** K-center: случайный пул кандидатов и батчи по 32 (не точный последовательный greedy). Методы в статье шире этого проекта; gradient matching, GraNd и forgetting events **не реализованы**.

## Основной результат

| Метод | Best accuracy, % | Best F1, % |
|---|---:|---:|
| Full 100% | 95.18 | 95.30 |
| Random 10% | 93.12 | 93.23 |
| Longest | 93.00 | 93.14 |
| Hybrid | 92.32 | 92.55 |
| K-center | 92.32 | 92.41 |
| Medium | 91.74 | 91.69 |
| KMeans | 90.14 | 90.38 |
| Easy Loss | 88.65 | 88.53 |
| Shortest | 79.82 | 76.60 |
| Hard Loss | 72.36 | 74.11 |
| Entropy | 67.43 | 72.10 |

**Ключевые наблюдения:** Random 10% = **93.12%** vs Full 100% = **95.18%** (−2.06 п.п. при в 10 раз меньшем наборе). Longest 93.00% очень близок к Random, но суммарно обрабатывает ~2.5× больше токенов (данные в CSV). Hard 72.36% и Entropy 67.43% провалились относительно Random; K-center 92.32% и Hybrid 92.32% близки к Random, но не лучше. При увеличении доли Hard в смеси с Random качество падало. Это **наблюдения для одного seed**, не доказательство универсального превосходства Random.

![Сравнение accuracy](results/figures/accuracy_comparison.png)

## Структура репозитория

- `prepare_data.py`: автоматическая загрузка датасета из Hugging Face и сохранение в `cache/sst2`.
- `train.py`: единая реализация обучения/валидации ModernBERT, сохранение метрик, индексов, конфигураций и графиков.
- `selection.py`: proxy-scoring, генерация embeddings, KMeans/K-center, ранжирование.
- `run_experiments.py`: ранние эксперименты по длине (оставлен оригинальный скрипт).
- `run_remaining.py`: оценка proxy, embedding и основные методы отбора.
- `run_additional.py`: Medium Difficulty и смеси Random/Hard.
- `data_report.py`: длины/распределения/примеры для подмножеств.
- `run_pipeline.py`: последовательная точка входа для базовых, остальных и дополнительных методов.
- `analyze_results.py`: восстановление единого `comparison.csv` из сохранённых `summary.json`.
- `results/epochs_10/`: реальные артефакты каждого эксперимента (seed 42), `comparison.csv`, `additional_comparison.csv`, `method_status.csv`.
- `results/figures/`: рисунки для отчёта, `presentation/Data_Efficiency_ModernBERT.pptx`: слайды.

**В архиве отсутствуют** сами скачанные SST-2, cached embeddings, proxy predictions и веса обученных моделей; они генерируются повторным запуском, требуют интернет и CUDA. Старые training logs присутствуют не у каждой эквивалентной стратегии (её обучение переиспользовано).

## Установка и воспроизведение (CUDA)

Рекомендовано: Linux, Python **3.11**, NVIDIA GPU, совместимые CUDA/driver; используйте venv/conda. Реальные эксперименты были записаны с GPU **NVIDIA GeForce RTX 5060 Ti** (см. `config.json`). Файл `requirements.txt` — **восстановленные рекомендуемые версии**, поскольку `pip freeze` оригинального окружения не сохранился; байт-в-байт воспроизводимость не гарантируется.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py
# Проверка одного независимого запуска (написать в results/epochs_10/random/42):
python train.py --method random --epochs 10 --seed 123
```

**Важно:** `train.py` сохраняет результат в `results/epochs_<N>/<method>/<seed>` и не перезаписывает существующий `summary.json`. В архиве уже есть seed 42. Для точного повтора исходного seed 42 используйте **чистую копию репозитория без старой директории этого запуска** или сначала перенесите её в backup. Пример с seed 123 выше нужен для проверки без потери исходных файлов.

```bash
# Запускает недостающие методы; требует GPU, интернет для моделей, несколько часов:
python run_pipeline.py --phase all

# Или последовательно вручную:
python prepare_data.py
python train.py --method full_100 --epochs 10
python train.py --method random --epochs 10
python train.py --method shortest --epochs 10
python train.py --method longest --epochs 10
python run_remaining.py
python run_additional.py
python analyze_results.py
```

`run_remaining.py` ожидает `longest/42/summary.json`; он также использует `cache/train_token_lengths.npy` для отчёта, поэтому **перед первичным запуском** нужно создать его через `python data_report.py` после базовых экспериментов. `run_pipeline.py` выполняет это автоматически, если этап basic уже завершён.

Docker:
```bash
docker build -t sst2-efficiency .
docker run --gpus all -v "$PWD/cache:/workspace/cache" -v "$PWD/results:/workspace/results" sst2-efficiency
```
Docker при старте лишь готовит SST-2; обучение запускается отдельной командой, например `docker run --gpus all ... sst2-efficiency python run_pipeline.py --phase all`. `--gpus all` требует NVIDIA Container Toolkit.

## Результаты, ограничения и выводы

- `results/epochs_10/comparison.csv` — **16 строк**, но только **14 независимых обучений**: два метода эквивалентны. 100%-baseline — отдельное обучение.
- В каждой папке `<method>/42/`: `summary.json`, `metrics.csv`, `indices.json`, `config.json`, а также `train.log`, `curves.png`, `data_report.json` там, где они формировались.
- `best_epoch` часто 1–5 из 10: признаки переобучения; ранняя остановка может уменьшить бюджет.
- Сравнение без 3+ независимых seed и без закрытого теста: малые различия (например 93.12% vs 93.00%) **не статистически надёжны**.
- Затраты proxy и embeddings — общие однократные расходы, не суммировать их по каждой стратегии.
- Следующие шаги: повтор 3 seed для лидеров, out-of-fold proxy, оценка стоимости отбора + обучения, стратегии смешивания с diversity и более строгий независимый test split.

## Источники

1. Qin et al., **Unleashing the Power of Data Tsunami: A Comprehensive Survey on Data Assessment and Selection for Instruction Tuning of Language Models**, 2024. https://arxiv.org/abs/2408.02085
2. Warner et al., **Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference**, 2024. https://arxiv.org/abs/2412.13663
3. Wang et al., **GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding**, 2018. https://arxiv.org/abs/1804.07461
4. [Hugging Face ModernBERT model](https://huggingface.co/answerdotai/ModernBERT-base), [SST-2 dataset](https://huggingface.co/datasets/nyu-mll/glue).
