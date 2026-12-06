# Лабораторная работа №3. Обнаружение СИЗ с YOLOv8

Дисциплина «Введение в искусственный интеллект», ПетрГУ, 2026. Автор: `Осипов Владислав Алексеевич`. Ветка: `lab/03-ppe`.

Репозиторий основан на проекте [Construction-Site-PPE-Detection](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)
(Kaggle, YOLOv8n). Исходный проект воспроизведён и переработан: заменено разбиение данных (по группам, без утечки),
добавлены конфигурации, тесты, замер задержки, разбор ошибок. Файлы оригинала (`assets/`, `output/`, `results/`,
`source_files/`, веса) в репозиторий не входят.

Учебный детектор не должен быть единственным механизмом допуска к опасной работе или автоматического наказания.
Критические решения требуют человеческого контроля и независимых мер безопасности.

## Структура

```
make_split.py        групповое разбиение 70/15/15 и сведение 25 классов к 10
configs/             ppe.yaml (данные), e1.yaml, e2.yaml (эксперименты)
src/                 groups.py, train.py, evaluate.py, latency.py, error_gallery.py,
                     e0_pretrained.py, make_manifest.py, split_report.py, review_sample.py
tests/               test_data.py, test_gallery.py, test_model.py
data/                README.md (паспорт данных), splits_manifest.json (файлы по частям)
reports/             lab03-report.md, результаты E0–E2, метрики test, задержка
runs/                журналы и веса обучения (в git не входит)
```

## Окружение

Проверено на: Windows, Python 3.12.9, NVIDIA GTX 1650 (4 ГБ), ultralytics 8.4.224, torch 2.15.0 (CUDA).
Версии зафиксированы в `requirements-course.txt`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# torch с поддержкой CUDA: команда с https://pytorch.org/get-started/locally/
pip install ultralytics pytest pyyaml
```

Файл `requirements-course.txt` создан командой `pip freeze` и содержит версии torch с суффиксом CUDA (`+cuXXX`),
установка torch из него напрямую с PyPI не сработает. Установи torch по команде с pytorch.org, остальное из файла.

Проверка GPU: `python -c "import torch; print(torch.cuda.is_available())"`. Если `False`, обучение пойдёт на CPU и займёт часы.

## Данные

Roboflow Universe, construction-site-safety, версия 30, CC BY 4.0. Подробности, ограничения лицензии, таблица сведения
классов и правила разметки в [`data/README.md`](data/README.md). Изображения в репозитории нет.

1. Скачать версию 30 в формате YOLOv8, распаковать в `data/data/raw_v30` (папки `train`, `valid`, `test`).
2. В `configs/ppe.yaml` прописать `path:` на свой каталог `data/ppe_grouped`.

## Воспроизведение

```powershell
python make_split.py                         # data/ppe_grouped, seed 42
python -m src.make_manifest                  # data/splits_manifest.json
python -m pytest tests -q                    # проверки данных, галерей, схемы предсказания

python src/e0_pretrained.py                  # E0: yolov8n.pt без обучения, 10 кадров
python src/train.py configs/e1.yaml          # E1: базовое решение, 50 эпох, imgsz 640
python src/train.py configs/e2.yaml          # E2: imgsz 800, batch 8
python src/evaluate.py e1-opora configs/ppe.yaml 640        # один раз на замороженном test
python src/evaluate.py e2-imgsz800 configs/ppe.yaml 800
python src/latency.py                        # медиана и p95 по этапам
python src/error_gallery.py e2-imgsz800 800  # галереи ошибок, reports/gallery/
```

Перед повторным `make_split.py` удалить `data/ppe_grouped`. Результаты обучения пишутся в `runs/ppe/<имя>`.

## Результаты (test, по одному запуску)

|                    | P     | R     | mAP50 | mAP50-95 | `predict`, медиана / p95, мс |
| ------------------ | ----- | ----- | ----- | -------- | ---------------------------- |
| E1 (640, batch 16) | 0.738 | 0.509 | 0.556 | 0.309    | 9.9 / 13.0                   |
| E2 (800, batch 8)  | 0.642 | 0.507 | 0.534 | 0.295    | 12.9 / 17.7                  |

Задержка: GTX 1650, батч 1, FP32, первый запуск (`reports/latency_run*.json`).
Test содержит 652 объекта на 107 изображениях, у `vehicle` 8 объектов, у `Safety Vest` 20.
Метрики по ним ненадёжны. Полный анализ, метрики по классам, ограничения и разбор ошибок в
[`reports/lab03-report.md`](reports/lab03-report.md).

Ограничения: один запуск на конфигурацию (seed 42), в E2 изменены два параметра, AMP отключён автоматически,
ручная проверка разметки не выполнена.

## Использование ИИ

ИИ использовался как вспомогательный инструмент для диагностики окружения, поиска опечаток в коде и структурирования текста.
