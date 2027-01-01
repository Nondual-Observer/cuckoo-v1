> **Единый движок:** **[Cuckoo Engine v3.0.0 (libsph)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** запускает все ранее выпущенные контейнеры `.sph` (LLM и ASR поколений v1/v2/v3/v4) без переконвертации на Linux CUDA 12.4, macOS Apple Metal, Linux CPU и Windows x64. Подробнее в [инструкции по переходу](https://github.com/Nondual-Observer/cuckoo-runtime/blob/main/docs/MIGRATION_V1_V2_TO_V3.md).

# Cuckoo 4-8-6 (4.9 bpw) на базе Qwen3.5-9B (5,61 ГБ для CUDA, Metal и CPU)

[![Релиз](https://img.shields.io/badge/Model-v2.1.0-brightgreen.svg)](https://github.com/Nondual-Observer/cuckoo-v1) [![Cuckoo Runtime](https://img.shields.io/badge/Runtime-v3.0.0-blue.svg)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Релизная статья (RU)](article/ARTICLE_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Движок Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0)  
> **Рантайм (CUDA, Metal, CPU):** [Nondual-Observer/cuckoo-runtime](https://github.com/Nondual-Observer/cuckoo-runtime) · **Веса:** `qwen35-9b-cuckoo-v2_1-sgne-s4.sph` + `tokenizer.json`  
> **Теория (ТНР / DOT):** [Часть I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Часть II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007, № 2026138397.

Единый сферический контейнер `qwen35-9b-cuckoo-v2_1-sgne-s4.sph` объёмом 5,61 ГБ по схеме Cuckoo 4-8-6 с честной битностью 4,88 bpw собран для гибридной рассуждающей модели Qwen3.5-9B без внешних калибровочных корпусов и без дообучения. Файл включает 4-битные сферические базовые веса, 8-битные критические проекции, 6-битные эмбеддинги и голову, рекуррентные вентили FP32, 114 точных нормосохраняющих поворотов в верхних слоях, встроенный 15-тензорный модуль чернового предсказания (MTP) и поддержку 4-битного сферического KV-кэша до 262 144 токенов под управлением [Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) (срез `6ccfdc6`) с интерфейсом C11 ABI v1.7 на 213 символов. Подробный разбор архитектуры, протоколы проверок и ограничения вынесены в [релизную статью](article/ARTICLE_RU.md).

![Спецификации модели Qwen3.5-9B Cuckoo](cards/01_specs_ru.png)

*Размер весов сокращён до одного файла 5,61 ГБ (29% от полного 16-битного дистрибутива) со встроенным модулем MTP, защитой закрытия рассуждений и сжатым кэшем длинного контекста.*

## Главные результаты

### Распределение логитов, память 262K и скорость

На контрольном наборе из 56 разноязычных текстов (15 815 токенов) расхождение с 16-bit BF16 по дивергенции Кульбака-Лейблера (KLD) составляет 0,0166 при 96,6% совпадения первого токена и отношении перплексии 1,010 (`benchmarks/c4_beacon56_9b_v2_1_verified.json`). В Cuckoo Runtime v0.2.3 на Tesla T4 режим M=1 B1 (29,91 ток/с) совпадает 128/128 со строгим FP32, режимы MTP от K=1 до K=3 совпадают 128/128 с M=1 auto1sl, а длинный префилл 4 195 токенов DeltaNet WY turbo совпадает 128/128 с WY FP32; режим M=1 auto1sl расходится со строгим FP32 на 32-м токене из-за порядка сложения FP16 (`benchmarks/t4_v023_roofline_report.json`).

![Память на контексте 262K](cards/02_memory_262k_ru.png)

На Apple M1 Max при полном контексте 262 144 токенов 4-битный сферический KV-кэш сжимает буфер с 8,59 до 3,09 ГБ (в 2,78 раза, экономия 5,50 ГБ), снижая минимальный порог памяти с 26,5 ГБ у 16-bit и 14,2 ГБ у обычного 4-bit (с FP16 KV) до 8,51 ГБ при прохождении 12 из 12 агентных сценариев Pi (`benchmarks/live_9b_metal_pi12_report.json`).

![Скорость декода на Tesla T4 и Apple M1 Max](cards/03_speed_gpu_ru.png)

В Cuckoo Runtime v0.2.3 на NVIDIA Tesla T4 (CUDA 13.0, без cuBLAS на горячем пути, 0 Б спиллов) базовый шаг генерации достигает 33,31 ток/с (эффективная пропускная способность 186,9 ГБ/с), опережая `llama.cpp Q4_K_M` (28,62 ток/с, 5,67 ГБ) на +16,4% без спекуляции; встроенный MTP ускоряет декод до 52,09 ток/с при K=1 (292,2 ГБ/с) и 53,38 ток/с при K=2 (299,5 ГБ/с), чтение 475 токенов достигает 699,9 ток/с, а префилл 4 195 токенов WY идёт на скорости 717,2 ток/с. На Apple M1 Max Metal генерация достигает 38,8 ток/с в базовом шаге и 41,1 ток/с с MTP K=1 на прозе, 46,7 ток/с в режиме рассуждений и 47,6 ток/с на коде (267,0 ГБ/с), а префилл 16K ускоряется в 3,01 раза над строгим FP32 до 143,5 ток/с (`benchmarks/t4_v023_roofline_report.json`, `benchmarks/mac_v023_metal_cpu_report.json`).

### Публичные бенчмарки и длинный контекст

В отличие от 16-bit BF16, которому официальная карточка задаёт два конфликтующих режима (нулевой штраф на коде против 1,5 при температуре 1 на рассуждениях), сборка Cuckoo проходит все домены в одном профиле с температурой 0,6 и штрафом 0,75. На всех 530 объединённых задачах на окне 32K точность Cuckoo составляет 88,9% (471 из 530) при обрывах всего 2,6% (0,8% здоровых обрывов и 1,9% поломок без ответа) против 5,1% у 16-bit и 6,4% у стандартного 4-bit.

![MultiPL-E Code 8K](cards/04_b01_code48_ru.png)

На 48 задачах программирования MultiPL-E (окно 8K) Cuckoo закрывает 100% программ с нулём обрывов и набирает 83,3% (40/48), опережая 16-bit (77,1%) на +6,2 п.п. и стандартный 4-bit (60,4% при 29,2% обрывов) на +22,9 п.п., тратя в среднем 861 токен на ответ.

![GSM8K-200 32K](cards/04_b02_gsm8k200_ru.png)

На выборке GSM8K-200 (окно 32K) Cuckoo закрывает все 200 задач без обрывов и получает 96,5% (193/200) против 92,5% у 16-bit и 97,0% у 4-bit при ответе короче на 32% (2,45k против 3,63k токенов).

![ARC-Challenge-200 32K](cards/04_b03_arc200_ru.png)

На научных вопросах ARC-Challenge-200 (окно 32K) Cuckoo закрывает 100% ответов с нулём петель и точностью 97,0% (194/200) против 98,0% у 16-bit и 96,5% у 4-bit при вдвое более коротких рассуждениях (0,90k против 1,95k токенов).

![AIME 2026 32K](cards/04_b04_aime2026_32k_ru.png)

На олимпиаде AIME 2026 при потолке 32K точность Cuckoo составляет 70,0% (21/30) при 30,0% обрывов (13,3% здоровых, 16,7% поломок без ответа) против 66,0% у 16-bit (по 480 прогонам) и 63,3% у 4-bit.

![AllenAI IFBench 32K](cards/04_b05_ifbench_ru.png)

На парной сотне строгих инструкций AllenAI IFBench (32K) Cuckoo получает 63,0% по строгому критерию (64,0% по мягкому) против 64,0% у 16-bit и 65,0% у 4-bit, снижая долю обрывов с 15,0% и 22,0% до 5,0%. На полном наборе из 300 задач строгая оценка равна 60,0% (мягкая 63,0%) при 2,3% обрывов.

![AIME 2026 80K](cards/04_b06_aime2026_80k_ru.png)

На паспортном олимпиадном потолке 80K здоровые обрывы у Cuckoo исчезают (0%; всего 1 поломка, 3,3%), а точность на AIME 2026 вырастает с 70,0% до 83,3% (25/30), опережая стандартный 4-bit (70,0%) на +13,3 п.п. при 88,3% у 16-bit (по 480 прогонам).

| Бенчмарк | 16-bit | 4-bit | **Cuckoo** |
| :--- | :---: | :---: | :---: |
| MultiPL-E Code, 8K | 77,1 | 60,4 | **83,3** |
| GSM8K, 32K | 92,5 | **97,0** | 96,5 |
| ARC-Challenge, 32K | **98,0** | 96,5 | 97,0 |
| AIME 2026, 32K | 66,0 | 63,3 | **70,0** |
| AllenAI IFBench, 32K | 64,0 | **65,0** | 63,0 |
| Все задачи 32K вместе | 87,7 | 88,9 | **88,9** |
| AIME 2026, 80K | **88,3** | 70,0 | 83,3 |
| LongBench v2, 32K | 55,0 | н/д | **67,1** |

*Значения приведены в процентах (незакрытые рассуждения оцениваются строго в 0). Выборки: MultiPL-E Code 48 задач; GSM8K 200 задач; ARC-Challenge 200 задач; AIME 2026 30 задач (16-bit по 480 прогонам); AllenAI IFBench 100 парных промптов (суммарно 530 на 32K); LongBench v2 85 из 100 уникальных документов (16-bit по полному набору). На LongBench v2 полностью закрыты бакеты до 64K (80,6%, 25/31) и от 64K до 128K (51,3%, 20/39) и половина бакета от 128K до 194K (80,0%, 12/15). На 6 проверках NIAH на Tesla T4 пройдено 5 из 6 тестов (все 3 в жадном режиме на 32K, 131K и 260K и тесты 32K и 131K в паспортном режиме; 260K в паспортном режиме не вывел второй ключ и сумму; `benchmarks/v2_9b_32k_80k_audit.json`).*

## Контейнер весов и бинарные пакеты рантайма (v3.0.0)

| Файл / Архив | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-9b-cuckoo-v2_1-sgne-s4.sph` | Единый контейнер Cuckoo 4-8-6 (4,88 bpw) + встроенный 15-тензорный MTP + 114 поворотов (CUDA, Metal, CPU) | 5,61 ГБ (5 606 268 160 Б) | `e67d9cb7fd9f6f5bd16e2e6126ffc38e0557ac61d67a4584ffc06bb89249e863` |
| `tokenizer.json` | Стандартный BPE словарь Qwen3.5-9B | 12,81 МБ (12 807 982 Б) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CUDA 12.4 static (sm_75 – sm_90, glibc 2.35) | 35,74 МБ (35 743 054 Б) | `42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Cuckoo Engine v3.0.0 macOS arm64 Apple Metal (M1 – M4) + NEON CPU | 2,02 МБ (2 024 167 Б) | `ecfb2774e95eaca3aab43766aff48bb1925e96308e28fee505344bae8c9cefeb` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CPU (glibc 2.35, AVX-512 / AVX2 / scalar) | 1,84 МБ (1 838 786 Б) | `7480b5479ee7aa64618ec50bc67885cad35d9745a4064e638d5003dc6c4830ec` |
| [cuckoo-engine-bin-windows-x86_64.zip](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-windows-x86_64.zip) | Cuckoo Engine v3.0.0 Windows x64 MSVC 2022 CPU (AVX-512 / AVX2 / scalar) | 2,75 МБ (2 745 953 Б) | `239cc886d2ca1c31e8c40a4ab68e831ecfa5192d7b8fb2cdf597d470533828c9` |

## Быстрый старт (CLI, Python и OpenAI HTTP-сервер)

```bash
# 1. Загрузка весов (5,61 ГБ), словаря и рантайма Cuckoo Engine v3.0.0
huggingface-cli download Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo   qwen35-9b-cuckoo-v2_1-sgne-s4.sph tokenizer.json --local-dir ./weights

| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CUDA 12.4 static (sm_75 – sm_90, glibc 2.35) | 35,74 МБ (35 743 054 Б) | `42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Cuckoo Engine v3.0.0 macOS arm64 Apple Metal (M1 – M4) + NEON CPU | 2,02 МБ (2 024 167 Б) | `ecfb2774e95eaca3aab43766aff48bb1925e96308e28fee505344bae8c9cefeb` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CPU (glibc 2.35, AVX-512 / AVX2 / scalar) | 1,84 МБ (1 838 786 Б) | `7480b5479ee7aa64618ec50bc67885cad35d9745a4064e638d5003dc6c4830ec` |
| [cuckoo-engine-bin-windows-x86_64.zip](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-windows-x86_64.zip) | Cuckoo Engine v3.0.0 Windows x64 MSVC 2022 CPU (AVX-512 / AVX2 / scalar) | 2,75 МБ (2 745 953 Б) | `239cc886d2ca1c31e8c40a4ab68e831ecfa5192d7b8fb2cdf597d470533828c9` |
mkdir -p ./cuckoo_sdk && tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz --strip-components=1 -C ./cuckoo_sdk

# 2. Прямой запуск рассуждений из командной строки
./cuckoo_sdk/bin/cuckoo_llm   --model ./weights/qwen35-9b-cuckoo-v2_1-sgne-s4.sph   --tokenizer ./weights/tokenizer.json   --backend auto --mode thinking   --prompt "Напиши потокобезопасный LRU-кэш на Rust с O(1) get и put."

# 3. OpenAI-совместимый HTTP-сервер до 262 144 токенов с 4-битным сферическим KV-кэшем
python3 ./cuckoo_sdk/python/serve_cuckoo.py   --model ./weights/qwen35-9b-cuckoo-v2_1-sgne-s4.sph   --tokenizer ./weights/tokenizer.json   --lib ./cuckoo_sdk/lib/libsph_shared.dylib   --kv-codec turbo --max-seq 262144 --port 8080
```

## Ограничения

- **Текстовый режим:** визуальный энкодер исходной модели удалён при упаковке для экономии памяти.
- **Строгие символьные и слоговые инструкции:** без внешних инструментов задачи AllenAI IFBench вызывают петли на уровне 12 – 24% и в 16-bit, и в Cuckoo.
- **Неполный остаток сверхдлинного LongBench v2 и паспортный NIAH 260K:** в LongBench v2 пройдены 85 из 100 документов (незавершённый остаток 15 документов относится к сверхдлинному диапазону от 128K до 194K), а проверка NIAH 260K прошла в жадном режиме, но не вывела второй ключ в паспортном режиме.
- **Собственный формат контейнера:** файлы `.sph` исполняются через `cuckoo-runtime` v0.2.3 и не поддерживаются стандартными загрузчиками PyTorch или vLLM.

## Поддержка исследований

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Модель, контейнер `.sph`, заголовки C11 и сопутствующие бинарные сборки распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) только для личного и некоммерческого исследовательского использования. **No patent license is granted for commercial use.** Защищено патентными заявками РФ № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007 и № 2026138397 (ФИПС). Базовая модель Qwen/Qwen3.5-9B (Copyright Alibaba Cloud) атрибутирована в [`NOTICE`](NOTICE) и [`THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt`](THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt).
