# Маршрутизация SNN на кубике 3×3×3

## Оценка готовых весов

Запускайте из корня репозитория в чистом Bash на одной свободной GPU. Исходная сборка использовала CUDA 12.8, Rust и архитектуру `sm_89`. Нужны входы сборки `.vast-next/inside_fold_schedule`, `.vast-next/inside_combo.SHA256` и артефакты `results/beam/cube3/{path25,segments25,local25,route25}`.

```bash
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 CUBE_COPIES=2
export CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1
SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 bash training/beam/build_cube_batch.sh front
bash training/beam/eval_cube_routes.sh route-replay
```

[Скрипт](eval_cube_routes.sh) создаёт новый каталог `route-replay`. Если он уже существует, запуск останавливается. Чекпойнты копируются в `paired/out` внутри нового каталога. Каждый режим проходит проверку на 1090 фиксированных переходах и поиск с шириной 8, бюджетом 128 и 25 тактами на позицию. Трансформер использует CUDA Graph. Прогрев исключён из замеров.

Для всех 29 режимов используются 200 исходных и 400 новых стартов. Для 21 режима добавлены ещё 400 стартов подтверждения. Итого 79 файлов `*_summary.csv`. В таблице вызовов `measure` число 2 или 3 задаёт количество панелей. Для дополнительной проверки добавьте строку с новым именем до сборки отчётов. Варианты сгруппированы по режиму, поэтому порядок запуска отличается от двух исходных серий.

В корне нового каталога лежат `search.csv` с итогами поиска, `paired-outcomes.csv` с попарными сравнениями на одинаковых стартах, `response.csv` с оценками политики и расстояния на фиксированных переходах и `usage.csv` со статистикой масок. Утилиты Rust собираются автоматически. Метки кратчайших путей используются только для оценки.

## Повторное обучение

Команды объединяют настройки исходных запусков `.vast-next/route.sh` и `.vast-next/delayroute.sh`. Используются [отрезки mixed](CUBE_SEGMENTS.md), 10 эпох, seed 1 и 32 позиции на шаг. Для `late32` первые 3584 обновления проходят с полным вычислением блоков. Тренировочные запуски независимы.

```bash
set -euo pipefail
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 SHD_CUBE_FAST_BACKWARD=1
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_MMA_GRAD=1 CUBE_CREDIT=local CUBE_CORE_SAMPLES=32 CUBE_EPOCHS=10
export CUBE_AUX_WEIGHT=0 CUBE_LOCAL_CACHE=1 CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral
unset CUBE_STEPS CUBE_ROUTE_DENSE_STEPS
mkdir route-train
bash training/beam/build_cube_batch.sh train
for arm in gate32 gate23 frozen32 late32 catalog32 catalog36 shuffle32; do
  (
    dir=route-train/$arm
    mkdir "$dir"
    export CUBE_ROUTE_FILE="$dir/final.gate" CUBE_ROUTE=off CUBE_LOCAL_MODE=0
    case "$arm" in
      gate32) export CUBE_ROUTE=learn CUBE_ROUTE_K=32 ;;
      gate23) export CUBE_ROUTE=learn CUBE_ROUTE_K=23 ;;
      frozen32) export CUBE_ROUTE=frozen CUBE_ROUTE_K=32 ;;
      late32) export CUBE_ROUTE=learn CUBE_ROUTE_K=32 CUBE_ROUTE_DENSE_STEPS=3584 ;;
      catalog32|catalog36|shuffle32) export CUBE_LOCAL_MODE="$arm" ;;
    esac
    cube-train/run pure-path-fit "$dir" >"$dir/train.log" 2>&1
  )
done
```

Для оценки новых весов семи моделей после сборки `front` выполните `CUBE_RETRAINED=route-train bash training/beam/eval_cube_routes.sh route-retrained`. Веса `mixed`, [локальной модели](CUBE_LOCAL.md) и [трансформера](CUBE_PATH.md) остаются общими. Готовые маски каталога и файлы `energy*.gate` получены из `segments25/mixed/out/mixed/final.io` утилитами [cube_route_catalog.rs](cube_route_catalog.rs) и [cube_gate_energy.rs](cube_gate_energy.rs).

## Замена неактивных блоков

Нужна та же сборка `front` с флагами из первого раздела. Из корня репозитория выполните по одному запуску для нужной выборки в новом каталоге.

```bash
bash training/beam/replay_cube_response.sh curve-replay curves
bash training/beam/replay_cube_response.sh large-replay large
```

Первая команда воспроизводит 19 режимов на 400 стартах, вторая — 15 режимов на 2 000 стартах. Обе используют готовую калибровку из `results/beam/cube3/route25/large/paired/curves/`. Для новой калибровки на тех же 8 192 обучающих позициях добавьте третьим аргументом `fit`. При повторной калибровке возможны небольшие изменения из-за асинхронных межблочных сообщений. Сохраняйте таблицы вместе с породившим их комплектом `final.io` и `final.f32le`.

[Реализация калибровки](cube_response_curve.rs) сохраняет два массива по 998 чисел FP32 — минимум и обратный шаг. Затем идут 998 × 64 пары FP32 — ожидаемые числа спайков в двух окнах. `CUBE_RESPONSE_TABLE` задаёт файл для [подготовки входа на GPU](../shd/cube_path.cuh). Для чистой SNN оставьте переменную неопределённой. При заданном файле нужны `CUBE_LOCAL_SKIP=1`, `CUBE_EVENT_RESET=1`, `CUBE_LOCAL_MODE=0` и `CUBE_PATH_MODE=integral`.

| CUBE_RESPONSE_MODE | Что вычисляется |
|---|---|
| only | Вход по событиям, симуляция пропущена во всех позициях |
| full | Таблица, вход заново по всем 48 цветам |
| root | Симуляция в корне, затем разности отклика |
| replace | Таблица в неактивных блоках, остальные симулируются |
| delta | Разность табличных откликов добавлена к старым счётчикам |
| damped | Половина отклонения предыдущих счётчиков от кривой сохранена |

Последние три режима требуют маски блоков. [Команды основной проверки](eval_cube_large.sh) и [проверки обновления счётчиков](eval_cube_curves.sh) задают все флаги для реальных запусков. [Сравнение](cube_curve_compare.rs) считает отличие от полной SNN по одинаковым переходам и парные интервалы по задачам. Отчёт и ссылки на таблицы находятся в [route25](../../results/beam/cube3/route25/README.md).
