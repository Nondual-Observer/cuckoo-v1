# Cuckoo v1 (Qwen/Qwen3.5-9B · Единый релиз Wave 1 и архив v1.0)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nondual-Observer/cuckoo-v1/blob/main/notebooks/Cuckoo_v1_Colab_T4.ipynb) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24706353.svg)](https://doi.org/10.5281/zenodo.24706353) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья 1 (RU)](article/ARTICLE_RU.md)** · **[Paper 1 (EN)](article/ARTICLE_EN.md)** · **[Запуск в Colab T4](notebooks/Cuckoo_v1_Colab_T4.ipynb)** · **[Спецификация формата](docs/SPH_V3_READER_SPEC.md)** · **[Датасеты и лицензии](DATASETS_AND_LICENSES.md)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0)  
> **DOI Статьи 1 (Zenodo):** [10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353) (v1.0: [10.5281/zenodo.24706354](https://doi.org/10.5281/zenodo.24706354))  
> **Веса:** [Hugging Face](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) · **Теория (ТНР):** [Hexagon Том I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Том II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOTheory](https://github.com/Nondual-Observer/DOTheory) ([DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
> **Предыдущие релизы:** SGNE-CC v1 + v2 ([Hexagon: 2611.00955v1](https://hexagonmath.org/2611.00955v1) · [v1 DOI: 10.5281/zenodo.24235218](https://doi.org/10.5281/zenodo.24235218) · [v2 DOI: 10.5281/zenodo.24398165](https://doi.org/10.5281/zenodo.24398165))  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007, № 2026138397.

Стандартное 4-битное сжатие нарушает закрытие рассуждений в моделях вроде Qwen3.5-9B: шум округления запускает длинные самопроверки, а 16-битный оригинал вынуждает переключать два несовместимых режима для кода и математики. Cuckoo v1 сжимает Qwen3.5-9B (8,95 млрд параметров, контекст до 262K) до 4,45 ГБ (27% от 16-битной модели) без калибровочных текстов и чинит закрытие рассуждений прямо в весах через 114 точных поворотов без изменения длин строк в верхних четырёх слоях (28 – 31); первые 28 слоёв не тронуты. Однопоточная скорость на Apple M1 Max достигает 41 ток/с и поднимается до 61 ток/с с отдельным 123-мегабайтным модулем ускорения MTP (в 3,8 раза быстрее 16-bit; до 570 ток/с при батче 6) в одном общем режиме (температура 0,6, штраф за повторы 0,75) на коде, математике, науке, инструкциях и контексте до 260K.

Полный разбор бенчмарков, графики, анализ петель и ограничения вынесены в **[Статью 1](article/ARTICLE_RU.md)**.

> **Единый релиз Wave 1 (21.12.2026):**
> - **Новый однофайловый контейнер (`qwen35-9b-cuckoo-v4-sgne-s4.sph`, 6,97 ГБ):** объединяет все 442 тензора в один файл `SPH4F64` v4 со встроенным 15-тензорным модулем MTP, встроенным паспортом генерации с безлимитным окном штрафа, защитой точности Pure-BF16 Stage-3D + QK-CS и совпадением Top-1 98,35% относительно BF16.
> - **Готовые бинарные пакеты Варианта Б (`cuckoo_llm` + `libsph_shared` + `include/sph/*.h` + `python/cuckoo_engine.py`):** нативные движки прямого запуска без распаковки весов для macOS Apple Silicon (Metal и NEON), Linux x86_64 CUDA и Linux x86_64 CPU с замороженными заголовками C11 ABI и обёрткой Python без внешних библиотек.
> - **Архивные веса v1.0 сохранены на Hugging Face:** оба исходных `.sph`-файла (4,45 ГБ + 123 МБ) оставлены побитово без изменений для полной воспроизводимости Статьи 1 (Zenodo DOI 10.5281/zenodo.24706353).

![Спецификации моделей Cuckoo v1 (RU)](cards/card_cuckoo_v1_01_specs_3way_ru.png)

## Сводка бенчмарков

Эталонные 16-битная и 4-битная версии проверялись в официальных профилях Qwen3.5-9B (нулевой штраф за повторы для кода; жёсткий штраф 1,5 для математики, науки и инструкций) без внешних инструментов. Cuckoo v1 везде работает в одном режиме. Точные неокруглённые значения Статьи 1 хранятся в [self_reported_metrics.json](benchmarks/self_reported_metrics.json).

### Точность

| Бенчмарк | 16-bit (17 ГБ) | 4-bit | **Cuckoo v1 (4,45 ГБ)** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code, 8K | 77% | 60% | **79%** |
| GSM8K-200, 32K | 92,5% | **97,0%** | **97,0%** |
| ARC-Challenge-200, 32K | **98,0%** | 96,5% | 96,5% |
| AIME 2026, 32K | 66,0% | 63,3% | **66,7%** |
| AllenAI IFBench, 32K | 64,0% | 65,0% | **67,0%** |
| Все задачи 32K вместе | 87,7% | 88,9% | **89,4%** |
| AIME 2026, 80K | **88,3%** | 70,0% | 86,7% |

*Объём выборок: MultiPL-E Code 48 задач при потолке 8K; GSM8K-200 200 задач, ARC-Challenge-200 200 задач, AIME 2026 30 задач, AllenAI IFBench 100 парных промптов (всего 530 при потолке 32K); AIME 2026 30 задач при потолке 80K (эталон 16-bit по 480 прогонам).*

На полном наборе AllenAI IFBench из 300 задач Cuckoo v1 набирает 63% по строгому критерию и 65% по мягкому (против 65% в карточке 16-битной модели). На полном наборе LongBench v2 (100 реальных документов от 24K до 194K, потолок 32K) Cuckoo v1 набирает **65,0% (65/100)** (против 55% в карточке 16-битной модели) при 3,0% обрывов (1% петли, 2% лимит контекста).

### Обрывы (3 типа)

Незакрытые `<think>` оцениваются строго в 0 (засчитывается только итоговый ответ после `</think>`). Каждый обрыв разделён на три взаимоисключающих типа: **Здоровый обрыв** (честные выкладки до лимита без сбоя), **Поломка без ответа** (петля или срыв генерации до нахождения решения) и **Поломка с ответом** (верный ответ или проходящий код уже получен внутри `<think>`, но модель не закрыла `</think>`). Формат ниже: Всего (Здоровый / Поломка без отв. / Поломка с отв.).

| Бенчмарк | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code, 8K | 6,3% (0% / 2,1% / 4,2%) | 29% (12,5% / 6,2% / 10,4%) | **0% (0% / 0% / 0%)** |
| GSM8K-200, 32K | 1,0% (0,5% / 0% / 0,5%) | **0% (0% / 0% / 0%)** | **0% (0% / 0% / 0%)** |
| ARC-Challenge-200, 32K | **0% (0% / 0% / 0%)** | 0,5% (0,5% / 0% / 0%) | **0% (0% / 0% / 0%)** |
| AIME 2026, 32K | 32,9% (31,9% / 0% / 1,0%) | 36,7% (30,0% / 6,7% / 0%) | **33,3% (30,0% / 0% / 3,3%)** |
| AllenAI IFBench, 32K | 15,0% (5,0% / 10,0% / 0%) | 22,0% (2,0% / 20,0% / 0%) | **12,0% (1,0% / 11,0% / 0%)** |
| Все задачи 32K вместе | 5,1% (2,9% / 1,9% / 0,2%) | 6,4% (2,3% / 4,2% / 0%) | **4,2% (1,9% / 2,1% / 0,2%)** |
| AIME 2026, 80K | **3,5% (3,5% / 0% / 0%)** | 16,7% (3,3% / 10,0% / 3,3%) | 6,7% (0% / 6,7% / 0%) |

*Объём выборок совпадает с таблицей точности выше (48 на 8K; 530 суммарно на 32K; 30 на 80K).*

### Средняя длина завершённого ответа (токены)

Чистая средняя длина только по завершённым ответам (без примеси токенов, сгоревших на обрывах; общие средние с учётом обрывов сохранены в [self_reported_metrics.json](benchmarks/self_reported_metrics.json)):

| Бенчмарк | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code, 8K | 1,1k | 2,5k | **0,7k** |
| GSM8K-200, 32K | 3,1k | 3,6k | **2,2k** |
| ARC-Challenge-200, 32K | 1,3k | 2,0k | **0,9k** |
| AIME 2026, 32K | 22k | 23k | **22k** |
| AllenAI IFBench, 32K | 7,1k | 7,0k | **5,4k** |
| AIME 2026, 80K | 29,7k | 29,4k | **27,8k** |

*Объём выборок совпадает с таблицей точности выше.*

- **Паспортный олимпиадный потолок 80K (AIME 2026):** при снятии потолка 32K до нативного лимита Qwen3.5-9B (80K) здоровые обрывы исчезают (0%), а точность Cuckoo v1 вырастает до **86,7% (26/30)**, что на **16,7 п.п. выше** стандартной 4-bit (70,0%, 21/30) и вплотную к 16-bit (88,3% на 480 прогонах) при обрывах 6,7% против 16,7% у 4-bit.
- **Длинный контекст и кэш до 260K:** все 6 проверок на 32K, 131K и 260K пройдены на одной 16-гигабайтной NVIDIA Tesla T4. Несжатый KV-кэш FP16 занимает 1 ГБ на 32K, 4 ГБ на 131K и 8 ГБ на 260K (плюс постоянные 50 МБ рекуррентной памяти), удерживая общий пик видеопамяти в 13 ГБ (против ~25 ГБ ОЗУ у 16-битной модели). Архивные замеры v1.1 на NVIDIA L4 с жёстким лимитом до 5,4 ГБ видеопамяти сохранены в [BENCH_CUDA_V2_6GB_VRAM_L4.json](specs/BENCH_CUDA_V2_6GB_VRAM_L4.json).
- **Графики:** [Code 8K](cards/card_cuckoo_v1_b01_code48_8k_ru.png) · [GSM8K 32K](cards/card_cuckoo_v1_b01_gsm8k200_32k_ru.png) · [ARC 32K](cards/card_cuckoo_v1_b02_arc200_32k_ru.png) · [AIME 2026 32K](cards/card_cuckoo_v1_b03_aime2026_32k_ru.png) · [IFBench 32K](cards/card_cuckoo_v1_b04_ifbench_32k_ru.png) · [AIME 2026 80K](cards/card_cuckoo_v1_b05_aime2026_80k_ru.png)

## Контейнеры весов и готовый бинарный пакет

| Файл | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-9b-cuckoo-v4-sgne-s4.sph` | Единый контейнер Wave 1 v4 + встроенный 15-тензорный MTP + паспорт D-15 (Top-1 98,35% к BF16) | 6,97 ГБ (6 967 843 200 байт) | `fd62fdb9a56fe12f920bc87ef3383c351bc4ac29c385710ff52e9db3460691f6` |
| `tokenizer.json` | Стандартный BPE-словарь Qwen3.5-9B | 12,81 МБ (12 807 982 байт) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| `qwen35-9b-generation_config.json` | Эталонный конфиг генерации Qwen3.5-9B | 1,27 КБ (1 268 байт) | `59520e5bf692aa09ccb33aef2991c88f966b9ced27aaebe897f528ca2a72ef29` |
| `Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph` | Архивные основные 4-битные веса v1.0 (Zenodo DOI 10.5281/zenodo.24706353) | 4,45 ГБ (4 782 276 416 байт) | `52d1e1597599012f7d651bb82e49bd09baa6224faaf70f850a564725da4eefba` |
| `Qwen35_9B_v31_MTP_S63_FP16.sph` | Архивный опциональный ускоритель MTP v1.0 (1,49x, accept 91,5%) | 123 МБ (129 324 416 байт) | `3c60a7961eb134feee1cb7b7d46a1f5c2053653135ca3be1c2ca25916a6d6994` |
| cuckoo-engine-bin-macos-arm64-metal.tar.gz | Готовый бинарный пакет macOS Apple Silicon (Metal + NEON) | 1,22 МБ (1 218 144 байт) | `176a3002e3e075f685266c7f9b559d5900d337b3df22b239378ef6cb25021fcb` |
| cuckoo-engine-bin-linux-x86_64-cuda.tar.gz | Готовый бинарный пакет Linux x86_64 (NVIDIA CUDA + AVX2) | 8,35 МБ (8 352 848 байт) | `b34fdcbc53b25b6acc68acb7db515315c5f1f805ca9a46f73bb2d6982b62d486` |
| cuckoo-engine-bin-linux-x86_64-cpu.tar.gz | Готовый бинарный пакет Linux x86_64 (чистый CPU AVX2) | 1,17 МБ (1 171 423 байт) | `aee308041b9266fab2791509e2771a25002aa7713bdfe4b12f62111c831c6127` |

## Быстрый старт

### Готовый единый бинарный пакет (Apple Metal, NVIDIA CUDA, CPU и Python)

```bash
# 1. Офлайн-проверка целостности репозитория и замороженного C11 ABI
python3 -O verification/verify_repo_integrity.py
python3 -O python/cuckoo_engine.py --verify-abi-headers include/sph/sph_format.h

# 2. Загрузка однофайлового контейнера Wave 1 и словаря с Hugging Face
huggingface-cli download Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo \
  qwen35-9b-cuckoo-v4-sgne-s4.sph tokenizer.json --local-dir ./weights

# 3. Распаковка готового бинарного пакета под вашу платформу:
#    macOS Apple Silicon:  cuckoo-engine-bin-macos-arm64-metal.tar.gz
#    Linux x86_64 CUDA:    cuckoo-engine-bin-linux-x86_64-cuda.tar.gz
#    Linux x86_64 CPU:     cuckoo-engine-bin-linux-x86_64-cpu.tar.gz
tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz

# 4. Запуск генерации через cuckoo_llm (паспорт, безлимитное окно штрафа и MTP читаются автоматически)
./cuckoo-engine-bin-macos-arm64-metal/bin/cuckoo_llm \
  --model ./weights/qwen35-9b-cuckoo-v4-sgne-s4.sph \
  --tokenizer ./weights/tokenizer.json \
  --backend auto --mtp auto \
  --prompt "Напиши потокобезопасный LRU-кэш на Rust с O(1) get и put."

# 5. Интерактивный чат ChatML или запуск на NVIDIA CUDA
./cuckoo-engine-bin-linux-x86_64-cuda/bin/cuckoo_llm \
  --model ./weights/qwen35-9b-cuckoo-v4-sgne-s4.sph \
  --tokenizer ./weights/tokenizer.json \
  --backend cuda --mtp auto --chat

# 6. Вызов из Python без внешних библиотек (python/cuckoo_engine.py)
python3 -c '
import sys; sys.path.insert(0, "python")
from cuckoo_engine import CuckooModel
with CuckooModel(
    "./weights/qwen35-9b-cuckoo-v4-sgne-s4.sph",
    lib_path="./cuckoo-engine-bin-macos-arm64-metal/lib/libsph_shared.dylib",
    tokenizer_path="./weights/tokenizer.json",
) as m:
    print("Архитектура:", m.arch_id, "| Потолок паспорта:", m.passport.max_new_tokens)
'
```

## Содержимое репозитория

- `article/`: Статья 1 ([на русском](article/ARTICLE_RU.md) и [на английском](article/ARTICLE_EN.md)) с графиками, разбором тестов и ограничениями. Статьи 2 и 3 (математика сжатия и анализ весов) выйдут отдельно.
- `benchmarks/`: сводка собственных замеров Статьи 1 и счётчики трасс ([self_reported_metrics.json](benchmarks/self_reported_metrics.json)).
- `bf16_patch/`: автономный патчер 16-битной BF16-модели и контрольный тест со случайными нейронами ([README.md](bf16_patch/README.md)).
- `cards/`: 14 графиков бенчмарков и спецификаций (RU и EN).
- `datasets/`: входные выборки и лицензии ([DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md)).
- `docs/`: техническая спецификация чтения бинарного файла ([SPH_V3_READER_SPEC.md](docs/SPH_V3_READER_SPEC.md)).
- `include/` и `python/`: замороженные заголовки C11 ABI (`include/sph/*.h`) и обёртка Python без внешних библиотек (`python/cuckoo_engine.py`).
- `notebooks/`: ноутбук для запуска и проверки в 1 клик на бесплатной Google Colab T4 ([Cuckoo_v1_Colab_T4.ipynb](notebooks/Cuckoo_v1_Colab_T4.ipynb)).
- `specs/`: протоколы замеров скорости на Apple M1 Max и архивный протокол замеров на NVIDIA L4 ([BENCH_CUDA_V2_6GB_VRAM_L4.json](specs/BENCH_CUDA_V2_6GB_VRAM_L4.json)).
- `traces/`: полные сырые трассы ответов Cuckoo v1 и локальных эталонов.
- `verification/` и `SHA256SUMS.txt`: скрипт офлайн-проверки целостности (`verify_repo_integrity.py`) и полный реестр контрольных сумм SHA-256.

## Поддержка исследования

Проект развивается как независимое открытое исследование. Поддержка идёт на вычислительные ресурсы и дальнейшие работы по исследованию языковых моделей, сферическому сжатию, редактированию весов и открытым проверкам на длинном контексте.

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Код движка, формат `.sph` и сжатые веса распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) исключительно для некоммерческих исследований и личной оценки. **Никакая патентная лицензия для коммерческого использования не предоставляется (`No patent license is granted for commercial use.`).** Решения защищены патентными заявками РФ № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007 и № 2026138397 (ФИПС). Базовая модель Qwen/Qwen3.5-9B (Copyright Alibaba Cloud) указана согласно разделу 4 лицензии Apache License 2.0.
