# Cuckoo v1 (Qwen/Qwen3.5-9B)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nondual-Observer/cuckoo-v1/blob/main/notebooks/Cuckoo_v1_Colab_T4.ipynb) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24706353.svg)](https://doi.org/10.5281/zenodo.24706353) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья 1 (RU)](article/ARTICLE_RU.md)** · **[Paper 1 (EN)](article/ARTICLE_EN.md)** · **[Запуск в Colab T4](notebooks/Cuckoo_v1_Colab_T4.ipynb)** · **[Спецификация формата](docs/SPH_V3_READER_SPEC.md)** · **[Датасеты и лицензии](DATASETS_AND_LICENSES.md)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0)  
> **DOI Статьи 1 (Zenodo):** [10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353) (v1.0: [10.5281/zenodo.24706354](https://doi.org/10.5281/zenodo.24706354))  
> **Веса:** [Hugging Face](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) · **Теория (ТНР):** [Hexagon Том I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) ([PDF](https://hexagonmath.org/pdf/2612.00140v1)) · [Том II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) ([PDF](https://hexagonmath.org/pdf/2612.00141v1)) · [DOTheory](https://github.com/Nondual-Observer/DOTheory) ([DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
> **Предыдущие релизы:** SGNE-CC v1 + v2 ([Hexagon: 2611.00955v1](https://hexagonmath.org/abs/2611.00955v1) · [v1 DOI: 10.5281/zenodo.24235218](https://doi.org/10.5281/zenodo.24235218) · [v2 DOI: 10.5281/zenodo.24398165](https://doi.org/10.5281/zenodo.24398165))

Стандартное 4-битное сжатие нарушает закрытие рассуждений в моделях вроде Qwen3.5-9B: шум округления запускает длинные самопроверки, а 16-битный оригинал вынуждает переключать два несовместимых режима для кода и математики. Cuckoo v1 сжимает Qwen3.5-9B (8,95 млрд параметров, контекст до 262K) до 4,45 ГБ (27% от 16-битной модели) без калибровочных текстов и чинит закрытие рассуждений прямо в весах через 114 точных поворотов без изменения длин строк в верхних четырёх слоях (28..31); первые 28 слоёв не тронуты. Отдельный 123-мегабайтный модуль ускорения MTP поднимает однопоточную скорость на Apple M1 Max с 46 до 59 токенов в секунду (в 3,6 раза быстрее 16-bit) в одном общем режиме (температура 0,6, штраф за повторы 0,75) на коде, математике, науке, инструкциях и контексте до 260K.

Полный разбор бенчмарков, графики, анализ петель и ограничения вынесены в **[Статью 1](article/ARTICLE_RU.md)**.

![Спецификации моделей Cuckoo v1 (RU)](cards/card_cuckoo_v1_01_specs_3way_ru.png)

## Сводка бенчмарков

Эталонные 16-битная и 4-битная версии проверялись в официальных профилях Qwen3.5-9B (нулевой штраф за повторы для кода; жёсткий штраф 1,5 для математики, науки и инструкций) без внешних инструментов. Cuckoo v1 везде работает в одном режиме. Точные неокруглённые значения хранятся в [сертификате метрик](verification/METRICS_CERTIFICATE.json).

### Точность

| Бенчмарк | 16-bit (17 ГБ) | 4-bit | **Cuckoo v1 (4,45 ГБ)** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code (48 задач, 8K) | 77% | 60% | **79%** |
| GSM8K-200 (8K) | 89% | 89% | **94%** |
| ARC-Challenge-200 (8K) | 98% | 94% | **97%** |
| Все задачи 8K вместе (448) | 92% | 88% | **93%** |
| AIME 2026 (30 задач, 32K) | 66% | нет | **67%** |
| AllenAI IFBench (100 парных, 32K) | 64% | нет | **67%** |

На полном наборе AllenAI IFBench из 300 задач Cuckoo v1 набирает 63% по строгому критерию и 65% по мягкому (против 65% в карточке 16-битной модели).

### Обрывы (3 типа)

Незакрытые `<think>` оцениваются строго в 0 (засчитывается только итоговый ответ после `</think>`). Каждый обрыв разделён на три взаимоисключающих типа: **Здоровый обрыв** (честные выкладки до лимита без сбоя), **Поломка без ответа** (петля или срыв генерации до нахождения решения) и **Поломка с ответом** (верный ответ или проходящий код уже получен внутри `<think>`, но модель не закрыла `</think>`). Формат ниже: `Всего (Здоровый / Поломка без отв. / Поломка с отв.)`.

| Бенчмарк | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code (8K) | 6,3% (0% / 2,1% / 4,2%) | 29% (12,5% / 6,2% / 10,4%) | **0% (0% / 0% / 0%)** |
| GSM8K-200 (8K) | 7,5% (1,5% / 0% / 6,0%) | 9,5% (4,5% / 0% / 5,0%) | **5,0% (2,0% / 0% / 3,0%)** |
| ARC-Challenge-200 (8K) | 0,5% (0,5% / 0% / 0%) | 4,5% (3,5% / 0% / 1,0%) | **0,5% (0% / 0% / 0,5%)** |
| Все задачи 8K вместе (448) | 4,2% (0,9% / 0,2% / 3,1%) | 9,4% (4,9% / 0,7% / 3,8%) | **2,5% (0,9% / 0% / 1,6%)** |
| AIME 2026 (32K) | 33% (29,0% / 0% / 4,0%) | нет | **33% (30,0% / 0% / 3,3%)** |
| AllenAI IFBench (100 парных, 32K) | 15% (4,0% / 10,0% / 1,0%) | нет | **12% (1,0% / 11,0% / 0%)** |

### Средняя длина завершённого ответа (токены)

Чистая средняя длина только по завершённым ответам (без примеси токенов, сгоревших на обрывах; общие средние с учётом обрывов сохранены в [сертификате метрик](verification/METRICS_CERTIFICATE.json)):

| Бенчмарк | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code (8K) | 1,1k | 2,5k | **0,7k** |
| GSM8K-200 (8K) | 2,4k | 2,9k | **1,9k** |
| ARC-Challenge-200 (8K) | 1,3k | 1,8k | **0,9k** |
| AIME 2026 (32K) | 22k | нет | **22k** |
| AllenAI IFBench (100 парных, 32K) | 7,1k | нет | **5,4k** |

- **Длинный контекст и кэш до 260K:** все 6 проверок на 32K, 131K и 260K пройдены на одной 16-гигабайтной NVIDIA Tesla T4. Несжатый KV-кэш FP16 занимает 1 ГБ на 32K, 4 ГБ на 131K и 8 ГБ на 260K (плюс постоянные 50 МБ рекуррентной памяти), удерживая общий пик видеопамяти в 13 ГБ (против ~25 ГБ ОЗУ у 16-битной модели). Проверка на длинных документах LongBench v2 (100 документов, от 24K до 194K) завершается на A100 (69 из 100 проверено: 64%, 0 петель, 0 обрывов) и войдёт в обновление v1.1.
- **Графики:** [Code 8K](cards/card_cuckoo_v1_b01_code48_8k_ru.png) · [GSM8K 8K](cards/card_cuckoo_v1_b02_gsm8k200_8k_ru.png) · [ARC 8K](cards/card_cuckoo_v1_b03_arc200_8k_ru.png) · [AIME 2026 32K](cards/card_cuckoo_v1_b04_aime2026_32k_ru.png) · [IFBench 32K](cards/card_cuckoo_v1_b05_ifbench_32k_ru.png)

## Файлы весов

| Файл | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph` | Основные 4-битные веса | 4,45 ГБ (4 782 276 416 Б) | `52d1e1597599012f7d651bb82e49bd09baa6224faaf70f850a564725da4eefba` |
| `Qwen35_9B_v31_MTP_S63_FP16.sph` | Опциональный ускоритель MTP (1,28x) | 123 МБ (129 324 416 Б) | `3c60a7961eb134feee1cb7b7d46a1f5c2053653135ca3be1c2ca25916a6d6994` |

## Быстрый старт

```bash
# 1. Проверка целостности репозитория (контрольные суммы, трассы, ссылки, код)
python3 verification/verify_repo_integrity.py

# 2. Самотест декодера и чтение заголовка весов
python3 engine/sph3_codec_runtime.py --self-test
python3 engine/sph3_codec_runtime.py --inspect /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph

# 3. Генерация ответа (единый режим: температура 0,6, штраф за повторы 0,75)
python3 engine/cuckoo_engine.py \
  --sph /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
  --tokenizer /path/to/tokenizer.json \
  --temp 0.6 --presence-penalty 0.75 --top-p 0.95 --top-k 20 --max-tokens 8192 \
  --prompt "Напиши потокобезопасный LRU-кэш на Rust с O(1) get и put."

# 4. Опционально: Apple Silicon с 123 МБ модулем MTP (59 ток/с на M1 Max)
python3 engine/cuckoo_mtp_speculative.py \
  --sph /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
  --mtp-sph /path/to/Qwen35_9B_v31_MTP_S63_FP16.sph \
  --tokenizer /path/to/tokenizer.json \
  --prompt "Докажи шаг за шагом, что простых чисел бесконечно много."

# 5. Локальный OpenAI-совместимый API-сервер (Open WebUI, Continue)
python3 engine/cuckoo_server.py \
  --sph /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
  --tokenizer /path/to/tokenizer.json \
  --port 11434
```

## Содержимое репозитория

- **article/**: Статья 1 ([на русском](article/ARTICLE_RU.md) и [на английском](article/ARTICLE_EN.md)) с графиками, разбором тестов и ограничениями. Статьи 2 и 3 (математика сжатия и анализ весов) выйдут отдельно.
- **cards/**: 12 графиков бенчмарков и спецификаций (RU и EN).
- **docs/**: техническая спецификация чтения бинарного файла ([SPH_V3_READER_SPEC.md](docs/SPH_V3_READER_SPEC.md)).
- **engine/**: автономный движок запуска на Apple Metal и NVIDIA CUDA, модуль MTP и локальный OpenAI-совместимый API-сервер.
- **notebooks/**: ноутбук для запуска и проверки в 1 клик на бесплатной Google Colab T4 ([Cuckoo_v1_Colab_T4.ipynb](notebooks/Cuckoo_v1_Colab_T4.ipynb)).
- **datasets/**: входные выборки и лицензии ([DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md)).
- **traces/**: полные сырые трассы ответов Cuckoo v1 и локальных эталонов.
- **specs/**: протоколы замеров скорости и MTP на Apple M1 Max.
- **verification/**: реестр SHA-256, сертификат метрик и скрипт автономной проверки.

## Поддержка исследования

Проект развивается как независимое открытое исследование. Поддержка идёт на вычислительные ресурсы и дальнейшие работы по исследованию языковых моделей, сферическому сжатию, редактированию весов и открытым проверкам на длинном контексте.

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Код движка, формат `.sph` и сжатые веса распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([`LICENSE`](LICENSE)) исключительно для некоммерческих исследований и личной оценки. **No patent license is granted for commercial use.** Уведомление об исходной базовой модели `Qwen/Qwen3.5-9B` (Alibaba Cloud, Apache-2.0) сохранено согласно разделу 4.
