# Morse Decoder — Контур (Kaggle)

Решение соревнования [Morse Decoder](https://www.kaggle.com/competitions/morse-decoder) от Контура: по аудиозаписи сигнала в азбуке Морзе распознать переданный текст (задача speech-to-text).

## Содержание
1. [Задача](#задача)
2. [Данные](#данные)
3. [Структура проекта](#структура-проекта)
4. [Конвейер обработки аудио](#конвейер-обработки-аудио)
5. [Модели](#модели)
6. [Результаты](#результаты)
7. [Окружение](#окружение)
8. [Как воспроизвести](#как-воспроизвести)

## Задача
Дана аудиозапись передачи в азбуке Морзе (файлы `.opus`). Нужно распознать переданный текст — сообщение на русском языке (заглавные буквы кириллицы, цифры, пробел).

Метрика качества — **Character Error Rate (CER)**: чем ниже, тем лучше. При обучении используется CTC-loss, качество контролируется по val-CER (доля ошибочных символов по расстоянию Левенштейна).

## Данные

Исходные данные лежат в `datasets/original/`:

| Файл | Описание |
|------|----------|
| `morse_dataset/morse_dataset/*.opus` | 35 000 аудиозаписей Морзе (общая папка для train и test) |
| `train.csv` | 30 000 строк — `id` (имя `.opus` файла) и `message` (переданный текст) |
| `test.csv` | 5 000 строк — только `id` |
| `sample_submission.csv` | пример файла ответа |
| `logbook.txt` | вспомогательный файл |

Формат `sample_submission.csv` / итогового ответа:

```csv
id,message
30001.opus,ТЕКСТ
```

Подготовленные признаки лежат в `datasets/processed/` (генерируются ноутбуками ETL и в git не хранятся):
- `morse_dataset/` — mel-спектрограммы (размерность `[80, T]`);
- `morse_envelope/` — огибающие Гильберта (одномерные, ~100 Гц, z-score нормировка).

## Структура проекта

```
├── datasets/
│   ├── original/            # исходные данные (не в git)
│   └── processed/           # подготовленные признаки (не в git)
│       ├── morse_dataset/   # mel-спектрограммы [80, T]
│       └── morse_envelope/  # огибающие Гильберта [T]
└── notebooks/
    ├── 1_EDA.ipynb                    # разведочный анализ аудио и текста
    ├── 2_ETL.ipynb                    # ETL: шумоподавление + mel-спектрограммы
    ├── 2_ETL_v2.ipynb                 # ETL v2: шумоподавление + огибающие Гильберта
    ├── 3_MODEL_LSTM.ipynb             # BiLSTM на mel-спектрограммах
    ├── 3_MODEL_LSTM_v2.ipynb          # multi-scale CNN + BiLSTM на огибающих
    ├── 3_MODEL_Transformer.ipynb      # CNN + Transformer Encoder (GELU FFN)
    ├── 3_MODEL_Transformer_SwiGLU.ipynb# CNN + Transformer со SwiGLU FFN
    ├── cipher.py                      # эксперимент: дешифровка подстановочного шифра
    ├── best_model*.pt                 # веса моделей (не в git)
    └── submission*.csv                # готовые предсказания (не в git)
```

## Конвейер обработки аудио

Обработка одинакова для ETL v1 и v2 (см. `2_ETL*.ipynb`), аудио загружается с `sr = 8000`:

1. **Шумоподавление** через спектральное вычитание в STFT (`n_fft=2048`, `hop=256`) со «спектральным полом» и фазой из исходного сигнала.
2. **Поиск доминантной частоты** тона в диапазоне 300–1500 Гц (95-й перцентиль спектра).
3. **Полосовой фильтр Баттерворта** 4-го порядка вокруг доминантной частоты (`sosfiltfilt`, двунаправленно).
4. Из очищенного сигнала:
   - **v1**: mel-спектрограмма (80 мел-фильтров, `fmax=sr/2`) → `power_to_db` → `.npy [80, T]`;
   - **v2**: огибающая через преобразование Гильберта → сглаживание скользящим окном → даунсэмплинг до ~100 Гц → z-score нормировка → `.npy [T]`.

Данные для модели: строится словарь символов (`<blank>=0` для CTC), train/val-сплит 90/10, батчи паддятся (`pad_sequence`).

## Модели

Все модели — CTC-архитектуры «audio → последовательность символов», декодирование жадное (greedy), метрика — CER.

| Ноутбук | Вход | Архитектура |
|---------|------|-------------|
| `3_MODEL_LSTM` | mel `[T,80]` | 3-слойный двунаправленный LSTM (256) → Linear, scheduler WarmRestarts |
| `3_MODEL_LSTM_v2` | огибающая `[T,1]` | multi-scale 1D-CNN (kernel 5/15/31) → BatchNorm → 3-слойный BiLSTM (256) → LayerNorm+Linear |
| `3_MODEL_Transformer` | огибающая `[T,1]` | 1D-CNN (даунсэмплинг ×4) + позиционное кодирование + `TransformerEncoder` (d_model=256, 8 голов, 4 слоя, GELU) |
| `3_MODEL_Transformer_SwiGLU` | огибающая `[T,1]` | 1D-CNN (GELU+Dropout) + Transformer со SwiGLU FFN и локальной маской внимания (окно 5) |

За тренировкой — early stopping по `best_cer` (patience), оптимизатор AdamW, косинусные расписания LR, сохранение лучших весов в `best_model*.pt`. Лучшие веса затем используются для предсказания на `test.csv` с записью `submission*.csv`.

`cipher.py` — отдельный эксперимент по дешифровке подстановочного шифра сообщений (поиск ключа подстановки методом спуска/имитации отжига с n-граммной языковой моделью).

## Результаты

Готовые предсказания для тестового множества:
- `submission.csv`
- `submission_v2.csv`
- `submission_transformer.csv`
- `submission_transformer_swiglu.csv`

## Окружение

Проект использует conda-окружение `kontur_morse_code_pytorch` (Python 3.9, PyTorch 2.5.1 CUDA 12.1). Полный список зависимостей — в [requirements.txt](requirements.txt).

## Как воспроизвести

```bash
# 1. Создать окружение
conda create -n kontur_morse_code_pytorch python=3.9
conda activate kontur_morse_code_pytorch
# 2. Установить зависимости (PyTorch CUDA — с официального индекса, см. requirements.txt)
pip install -r requirements.txt
# при необходимости: pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 3. Положить исходные данные соревнования в datasets/original/ (см. структуру выше)

# 4. Запуск в Jupyter (папка notebooks), по порядку:
#    1_EDA.ipynb → 2_ETL(или _v2).ipynb → 3_MODEL_*.ipynb
```

> Примечание: в `notebooks/*.ipynb` пути к данным указаны относительно папки `notebooks/` (например `../datasets/original/train.csv`).