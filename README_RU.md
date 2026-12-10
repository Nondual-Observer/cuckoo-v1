# Cuckoo v1 (Qwen/Qwen3.5-9B · Релиз v1.1.0)

[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-2ea44f?logo=github)](https://github.com/Nondual-Observer/cuckoo-v1/releases/tag/v1.1.0) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nondual-Observer/cuckoo-v1/blob/main/notebooks/Cuckoo_v1_Colab_T4.ipynb) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24706353.svg)](https://doi.org/10.5281/zenodo.24706353) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья 1 (RU)](article/ARTICLE_RU.md)** · **[Paper 1 (EN)](article/ARTICLE_EN.md)** · **[Запуск в Colab T4](notebooks/Cuckoo_v1_Colab_T4.ipynb)** · **[Спецификация формата](docs/SPH_V3_READER_SPEC.md)** · **[Датасеты и лицензии](DATASETS_AND_LICENSES.md)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0)  
> **DOI Статьи 1 (Zenodo):** [10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353) (v1.0: [10.5281/zenodo.24706354](https://doi.org/10.5281/zenodo.24706354))  
> **Веса:** [Hugging Face](https://huggingface.co/Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo) · **Теория (ТНР):** [Hexagon Том I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) ([PDF](https://hexagonmath.org/pdf/2612.00140v1)) · [Том II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) ([PDF](https://hexagonmath.org/pdf/2612.00141v1)) · [DOTheory](https://github.com/Nondual-Observer/DOTheory) ([DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
> **Предыдущие релизы:** SGNE-CC v1 + v2 ([Hexagon: 2611.00955v1](https://hexagonmath.org/abs/2611.00955v1) · [v1 DOI: 10.5281/zenodo.24235218](https://doi.org/10.5281/zenodo.24235218) · [v2 DOI: 10.5281/zenodo.24398165](https://doi.org/10.5281/zenodo.24398165))

Стандартное 4-битное сжатие нарушает закрытие рассуждений в моделях вроде Qwen3.5-9B: шум округления запускает длинные самопроверки, а 16-битный оригинал вынуждает переключать два несовместимых режима для кода и математики. Cuckoo v1 сжимает Qwen3.5-9B (8,95 млрд параметров, контекст до 262K) до 4,45 ГБ (27% от 16-битной модели) без калибровочных текстов и чинит закрытие рассуждений прямо в весах через 114 точных поворотов без изменения длин строк в верхних четырёх слоях (28..31); первые 28 слоёв не тронуты. Однопоточная скорость на Apple M1 Max достигает 41 ток/с и поднимается до 61 ток/с с отдельным 123-мегабайтным модулем ускорения MTP (в 3,8 раза быстрее 16-bit; до 570 ток/с при батче 6) в одном общем режиме (температура 0,6, штраф за повторы 0,75) на коде, математике, науке, инструкциях и контексте до 260K.

Полный разбор бенчмарков, графики, анализ петель и ограничения вынесены в **[Статью 1](article/ARTICLE_RU.md)**.

> **Что нового в релизе v1.1.0 (11.12.2026):**
> - **Веса (`v1`, 5 дек) без изменений:** оба `.sph`-файла (`4,45 ГБ` + `123 МБ` MTP, SHA-256 `52d1e159...`) остались побитово теми же - **перекачивать веса тем, кто уже скачал, не нужно**.
> - **Обновление кода (`git pull`):** добавлен движок `engine/cuda_v2/` (`<= 5,0 ГБ` VRAM до `64K` за счёт 4-битного Spherical TieredKV и Triton W4A16), ядра Apple Metal `QUAD_SWZ8` + однографовый MTP `61 ток/с`, а в API-сервер добавлены OpenAI `tools`, SSE-стриминг и `response_format` (`json_object` / `json_schema`).
> - **Расширенные бенчмарки:** единый потолок `32K` на 530 задачах (`89,4%`), полный `LongBench v2` (`65,0%` на 100 документах) и олимпиадный лимит `AIME 2026 @ 80K` (`86,7%` против `70,0%` у обычной 4-bit).

![Спецификации моделей Cuckoo v1 (RU)](cards/card_cuckoo_v1_01_specs_3way_ru.png)

## Сводка бенчмарков

Эталонные 16-битная и 4-битная версии проверялись в официальных профилях Qwen3.5-9B (нулевой штраф за повторы для кода; жёсткий штраф 1,5 для математики, науки и инструкций) без внешних инструментов. Cuckoo v1 везде работает в одном режиме. Точные неокруглённые значения хранятся в [сертификате метрик](verification/METRICS_CERTIFICATE.json).

### Точность

| Бенчмарк | 16-bit (17 ГБ) | 4-bit | **Cuckoo v1 (4,45 ГБ)** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code (48 задач, 8K) | 77% | 60% | **79%** |
| GSM8K-200 (32K) | 92,5% | **97,0%** | **97,0%** |
| ARC-Challenge-200 (32K) | **98,0%** | 96,5% | 96,5% |
| AIME 2026 (30 задач, 32K) | 66,0% | 63,3% | **66,7%** |
| AllenAI IFBench (100 парных, 32K) | 64,0% | 65,0% | **67,0%** |
| Все задачи 32K вместе (530) | 87,7% | 88,9% | **89,4%** |
| AIME 2026 (30 задач, 80K) | **88,3%** | 70,0% | 86,7% |

На полном наборе AllenAI IFBench из 300 задач Cuckoo v1 набирает 63% по строгому критерию и 65% по мягкому (против 65% в карточке 16-битной модели). На полном наборе LongBench v2 (100 реальных документов от 24K до 194K, потолок 32K) Cuckoo v1 набирает **65,0% (65/100)** (против 55% в карточке 16-битной модели) при 3,0% обрывов (1% петли, 2% лимит контекста).

### Обрывы (3 типа)

Незакрытые `<think>` оцениваются строго в 0 (засчитывается только итоговый ответ после `</think>`). Каждый обрыв разделён на три взаимоисключающих типа: **Здоровый обрыв** (честные выкладки до лимита без сбоя), **Поломка без ответа** (петля или срыв генерации до нахождения решения) и **Поломка с ответом** (верный ответ или проходящий код уже получен внутри `<think>`, но модель не закрыла `</think>`). Формат ниже: `Всего (Здоровый / Поломка без отв. / Поломка с отв.)`.

| Бенчмарк | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code (8K) | 6,3% (0% / 2,1% / 4,2%) | 29% (12,5% / 6,2% / 10,4%) | **0% (0% / 0% / 0%)** |
| GSM8K-200 (32K) | 1,0% (0,5% / 0% / 0,5%) | **0% (0% / 0% / 0%)** | **0% (0% / 0% / 0%)** |
| ARC-Challenge-200 (32K) | **0% (0% / 0% / 0%)** | 0,5% (0,5% / 0% / 0%) | **0% (0% / 0% / 0%)** |
| AIME 2026 (32K) | 32,9% (31,9% / 0% / 1,0%) | 36,7% (30,0% / 6,7% / 0%) | **33,3% (30,0% / 0% / 3,3%)** |
| AllenAI IFBench (100 парных, 32K) | 15,0% (5,0% / 10,0% / 0%) | 22,0% (2,0% / 20,0% / 0%) | **12,0% (1,0% / 11,0% / 0%)** |
| Все задачи 32K вместе (530) | 5,1% (2,9% / 1,9% / 0,2%) | 6,4% (2,3% / 4,2% / 0%) | **4,2% (1,9% / 2,1% / 0,2%)** |
| AIME 2026 (30 задач, 80K) | **3,5% (3,5% / 0% / 0%)** | 16,7% (3,3% / 10,0% / 3,3%) | 6,7% (0% / 6,7% / 0%) |

### Средняя длина завершённого ответа (токены)

Чистая средняя длина только по завершённым ответам (без примеси токенов, сгоревших на обрывах; общие средние с учётом обрывов сохранены в [сертификате метрик](verification/METRICS_CERTIFICATE.json)):

| Бенчмарк | 16-bit | 4-bit | **Cuckoo v1** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code (8K) | 1,1k | 2,5k | **0,7k** |
| GSM8K-200 (32K) | 3,1k | 3,6k | **2,2k** |
| ARC-Challenge-200 (32K) | 1,3k | 2,0k | **0,9k** |
| AIME 2026 (32K) | 22k | 23k | **22k** |
| AllenAI IFBench (100 парных, 32K) | 7,1k | 7,0k | **5,4k** |
| AIME 2026 (30 задач, 80K) | 29,7k | 29,4k | **27,8k** |

- **Паспортный олимпиадный потолок 80K (AIME 2026):** при снятии потолка 32K до нативного лимита Qwen3.5-9B (80K) здоровые обрывы исчезают (0%), а точность Cuckoo v1 вырастает до **86,7% (26/30)** - на **16,7 п.п. выше** стандартной 4-bit (70,0%, 21/30) и вплотную к 16-bit (88,3% на 480 прогонах) при обрывах 6,7% против 16,7% у 4-bit.

- **Длинный контекст и кэш до 260K:** все 6 проверок на 32K, 131K и 260K пройдены на одной 16-гигабайтной NVIDIA Tesla T4. Несжатый KV-кэш FP16 занимает 1 ГБ на 32K, 4 ГБ на 131K и 8 ГБ на 260K (плюс постоянные 50 МБ рекуррентной памяти), удерживая общий пик видеопамяти в 13 ГБ (против ~25 ГБ ОЗУ у 16-битной модели). На полном наборе LongBench v2 (100 реальных документов, от 24K до 194K токенов) пройдены все 100 документов со средней точностью **65,0%**, 3,0% обрывов (1 петля и 2 здоровых лимита) и средней длиной завершённого ответа 4,3k токенов.
- **Графики:** [Code 8K](cards/card_cuckoo_v1_b01_code48_8k_ru.png) · [GSM8K 32K](cards/card_cuckoo_v1_b01_gsm8k200_32k_ru.png) · [ARC 32K](cards/card_cuckoo_v1_b02_arc200_32k_ru.png) · [AIME 2026 32K](cards/card_cuckoo_v1_b03_aime2026_32k_ru.png) · [IFBench 32K](cards/card_cuckoo_v1_b04_ifbench_32k_ru.png) · [AIME 2026 80K](cards/card_cuckoo_v1_b05_aime2026_80k_ru.png)

## Файлы весов

| Файл | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph` | Основные 4-битные веса | 4,45 ГБ (4 782 276 416 Б) | `52d1e1597599012f7d651bb82e49bd09baa6224faaf70f850a564725da4eefba` |
| `Qwen35_9B_v31_MTP_S63_FP16.sph` | Опциональный ускоритель MTP (1,49x, accept 91,5%) | 123 МБ (129 324 416 Б) | `3c60a7961eb134feee1cb7b7d46a1f5c2053653135ca3be1c2ca25916a6d6994` |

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

# 4. Опционально: Apple Silicon с 123 МБ модулем MTP (61 ток/с на M1 Max)
python3 engine/cuckoo_mtp_speculative.py \
  --sph /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
  --mtp-sph /path/to/Qwen35_9B_v31_MTP_S63_FP16.sph \
  --tokenizer /path/to/tokenizer.json \
  --prompt "Докажи шаг за шагом, что простых чисел бесконечно много."

# 5. Локальный OpenAI-совместимый API-сервер (Bionic, Open WebUI, Continue, клиенты LM Studio)
#    Поддерживает режим `--low-vram-6gb` (4-битный Spherical TieredKV + Triton W4A16 + опциональный MTP)
python3 engine/cuckoo_server.py \
  --sph /path/to/Qwen35_9B_v32_S63_FP16_SGNE_S4_BIVECTOR_PUBLIC.sph \
  --mtp-sph /path/to/Qwen35_9B_v31_MTP_S63_FP16.sph \
  --tokenizer /path/to/tokenizer.json \
  --low-vram-6gb --max-context 32768 --port 8000
```

### Видеокарты с 6 ГБ / 8 ГБ VRAM и агентские фреймворки (Bionic / OpenAI API)

Движок `engine/cuda_v2/` работает напрямую с существующими `.sph` файлами на Hugging Face (без перепаковки весов) и укладывается в жёсткий потолок `<= 5.0 GiB` видеопамяти благодаря 4-битному Spherical TieredKV (`k4v4_s63`), хранению таблицы эмбеддингов в ОЗУ, сегментированному префиллу (`chunk=256`), слитым Tensor-Core Triton-ядрам (`SM >= 80`) и опциональному 123 МБ модулю MTP. Все значения ниже аппаратно подтверждены на `NVIDIA L4 (sm_89)` с жёстким лимитом `torch.cuda.set_per_process_memory_fraction = 5.00 GiB` ([сертификат](specs/BENCH_CUDA_V2_6GB_VRAM_L4.json)):

| Профиль (`--low-vram-6gb`, `k4v4_s63`) | `lm_head` | Промпт / Контекст | Пик VRAM (`alloc / reserved`) | Скорость L4 (`tok/s`) | Игла / Закрытие |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4K` без MTP | GPU | `37 / 4K` | `4.11 / 4.22 GiB` | `18.3 tok/s` | `</think>` закрыт |
| `4K` + MTP (`K=1`, accept 88.9%) | GPU | `37 / 4K` | `4.23 / 4.34 GiB` | **`30.8 tok/s`** | `</think>` закрыт |
| `32K` + MTP (`K=1`, accept 83.4%) | GPU | `26 929 / 32K` | **`4.71 / 4.80 GiB`** | **`25.6 tok/s`** | **PASS** (`32K` игла) |
| `4K` + MTP (`K=3`, ультра-безопасный WDDM) | pinned CPU | `37 / 4K` | **`3.76 / 3.80 GiB`** | `19.4 tok/s` | `</think>` закрыт |
| `64K` + MTP (`K=1`, accept 85.7%) | pinned CPU | `57 978 / 64K` | **`4.52 / 4.64 GiB`** | `14.2 tok/s` | **PASS** (`64K` игла) |

- **Подключение Bionic, Open WebUI, Continue или любого OpenAI-клиента:** укажите Base URL `http://127.0.0.1:8000/v1`, модель `cuckoo-v1`, API key `local` (любая непустая строка). Проверены `/v1/models` и `/v1/chat/completions` (`stream=false` и живой потоковый SSE `stream=true` с разделением `reasoning_content`, поддержкой `stream_options.include_usage` и полным OpenAI `tools` / `tool_calls` / `tool_choice` по официальному XML-шаблону Qwen3.5 с типизацией аргументов по JSON Schema).
- **Linux / WSL2 против чистого Windows:** слитые Triton-ядра (`04b/04c/04d/04e`) нативно работают под Linux и **Windows WSL2 (Ubuntu)**. На чистом Windows без Triton `cuckoo_server.py` автоматически выводит подсказку и безопасно работает в PyTorch fallback-режиме (`--lm-head-cpu auto` выносит `lm_head` в pinned RAM, оставляя запас под Windows WDDM). Для максимальной скорости на 6 ГБ картах под Windows (например, RTX 3050 6 GB Low Profile) рекомендуем запускать в WSL2 с Triton (`--draft-steps 1` при `lm_head` на GPU или `--lm-head-cpu on --draft-steps 3` для ультра-низкого расхода `3.8-4.6 GiB` VRAM).

## Содержимое репозитория

- **article/**: Статья 1 ([на русском](article/ARTICLE_RU.md) и [на английском](article/ARTICLE_EN.md)) с графиками, разбором тестов и ограничениями. Статьи 2 и 3 (математика сжатия и анализ весов) выйдут отдельно.
- **cards/**: 14 графиков бенчмарков и спецификаций (RU и EN).
- **docs/**: техническая спецификация чтения бинарного файла ([SPH_V3_READER_SPEC.md](docs/SPH_V3_READER_SPEC.md)).
- **engine/**: автономный движок для Apple Metal (`cuckoo_engine.py`, `cuckoo_mtp_speculative.py`), 6 ГБ+ движок NVIDIA CUDA/Triton с 4-битным Spherical TieredKV (`engine/cuda_v2/`) и локальный OpenAI/Ollama-совместимый API-сервер с живым SSE-стримингом (`cuckoo_server.py`).
- **notebooks/**: ноутбук для запуска и проверки в 1 клик на бесплатной Google Colab T4 ([Cuckoo_v1_Colab_T4.ipynb](notebooks/Cuckoo_v1_Colab_T4.ipynb)).
- **datasets/**: входные выборки и лицензии ([DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md)).
- **traces/**: полные сырые трассы ответов Cuckoo v1 и локальных эталонов.
- **specs/**: протоколы замеров скорости/MTP на Apple M1 Max и аппаратно-лимитированный (`5.0 GiB`) сертификат проверки на NVIDIA L4 ([BENCH_CUDA_V2_6GB_VRAM_L4.json](specs/BENCH_CUDA_V2_6GB_VRAM_L4.json)).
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
