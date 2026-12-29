# Кубик. Обучение пакетом и оценка слоя луча

[Результаты и профиль](../../results/beam/cube3/batch25/README.md) · [Протокол генерации и метрики](CUBE_PURE.md)

Нужны исходники и неизменённое расписание из [проекта кубика](CUBE.md), Linux, Rust и CUDA devel. Проверено на RTX 4090, sm_89, CUDA 12.8. Обучение и поиск собираются в разных каталогах. В специализированном ядре поиска сохранение напряжений отключено, поэтому применять его для обратного прохода нельзя.

~~~bash
export SHD_CUDA_ARCH=sm_89
bash training/beam/build_cube_batch.sh train
bash training/beam/build_cube_batch.sh front
# Полное обучение с нуля. По умолчанию 10 эпох, по 512 обновлений Adam.
CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 cube-train/run pure-batch trained
# Оценка финального чекпойнта. Режим поиска определяется префиксом метки.
CUBE_COPIES=2 cube-front/run pure-frontier trained trainedpair
~~~

Чистая SNN использует файлы final.f32le и final.io. Веса в оперативной памяти обновляются на GPU. Сохранение, выбор по валидации и проверка последней эпохи используют тот же формат, что и одиночный путь. Число CUBE_COPIES ограничивается снизу единицей, сверху двумя для обучения и числом полных групп по 46 SM для совместного запуска. На вход передаётся только состояние родителя.

## Сопоставление с последним экспериментом

В записываемом рабочем каталоге fine должны находиться оба файла [прежней SNN](../../results/beam/cube3/q64/fine/). В matchcore нужен [трансформер](../../results/beam/cube3/q64/matchcore/final.bin). Вызов pure-frontier с именем, начинающимся на trans, использует трансформер. Результаты пишутся в каталог чекпойнта.

~~~bash
cube-front/run pure-gpu-eval fine single
CUBE_COPIES=1 cube-front/run pure-frontier fine layer
CUBE_COPIES=2 cube-front/run pure-frontier fine pair
cube-front/run pure-big-eval matchcore
cube-front/run pure-frontier matchcore trans_layer
~~~

## Один обратный проход и короткое окно

[Замеры и ограничения](../../results/beam/cube3/credit25/README.md). Старый режим двух проходов остаётся доступен по умолчанию. Для одного прохода на всех родителях и двух независимых копий сети на RTX 4090 подходит следующая команда.

~~~bash
bash training/beam/build_cube_batch.sh train
CUBE_CREDIT=local CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 \
  cube-train/run pure-batch local
~~~

Вариант CUBE_CREDIT=local останавливает градиент при переходе от получателя к отправителю. Сами дальние веса обучаются. При CUBE_CREDIT=full градиент проходит ещё один межрегиональный переход. CUBE_CORE_SAMPLES=k задаёт число позиций с обратным проходом через ядро после перемешивания, по умолчанию 32. При k меньше 32 CUBE_DRIVE_CV принимает 0 (простая выборка), 1 (прогноз и поправка на вероятность выборки) или impute (прогноз только пропущенных производных). Все 32 позиции всегда участвуют в обучении считывания.

Специализированный инференс загружает общий для импульсов ток один раз. Сборка ниже обрабатывает 25 тактов, без развёртки цикла по пять. CUBE_QUEUE=1 разрешает запуск блоков всего слоя через обычную очередь CUDA. При значении 0 остаётся совместный запуск с ограничением CUBE_COPIES. Очередь влияет на момент доставки спайков. Это явный выбор при запуске.

~~~bash
SHD_CUBE_FAST_INFER=1 CUBE_UNROLL=1 CUBE_EARLY=0 CUBE_PREFIX=25 bash training/beam/build_cube_batch.sh front
CUBE_QUEUE=1 cube-front/run pure-frontier local schedule

# Тот же чекпойнт. Вторая часть считывания нормируется по 5 тактам.
SHD_CUBE_FAST_INFER=1 CUBE_UNROLL=1 CUBE_EARLY=3 CUBE_PREFIX=15 bash training/beam/build_cube_batch.sh front
CUBE_QUEUE=1 cube-front/run pure-frontier local p15
~~~

CUBE_PREFIX задаётся при полной сборке front и допускает от 11 до 25 тактов. Буфер сохраняет шаг 25. Обучение использует все 25 тактов. Для строк original, fast, queued, u1pair, u1, delay, p15, p20 из отчёта вместо local указать путь к весам fine и метку строки. Для original выключить SHD_CUBE_FAST_INFER. Для fast и queued задать CUBE_UNROLL=5 и CUBE_EARLY=3. Для остальных использовать CUBE_UNROLL=1 и CUBE_EARLY=3, кроме delay с CUBE_EARLY=0. Выбор CUBE_QUEUE=0 соответствует original, fast и u1pair. Такты p15 и p20 задаются явно, у остальных CUBE_PREFIX=25.

Анализ потерь пути читает готовые CSV после завершения поиска. Здесь fine и matchcore — каталоги с результатами поиска соответствующих моделей.

~~~bash
rustc --edition 2021 -O training/beam/cube_trace.rs -o cube_trace
./cube_trace fine/p15_trace.csv matchcore/trans_trace.csv fine/u1_trace.csv >losses.csv
~~~

## Короткие сравнения обучения

CUBE_STEPS задаёт число полных пакетов первой эпохи после перемешивания всей эпохи. Режим с префиксом пропускает валидацию. При полном обучении CUBE_EPOCHS задаёт число эпох. Отсчёт каждого независимого запуска начинается с той же инициализации. Обе команды ниже используют 2 048 родителей.

~~~bash
CUBE_STEPS=64 SHD_CUBE_FAST_BACKWARD=0 cube-train/run pure-fit serial
CUBE_STEPS=64 CUBE_COPIES=2 CUBE_MMA_GRAD=1 cube-train/run pure-batch opt2
~~~

Дополнительные режимы из [таблицы](../../results/beam/cube3/batch25/training.csv) выбираются при сборке и запуске. В таблице 0 означает выключенный вариант, 1 — включённый. Для serial, gpu, pair, fused и opt0 при сборке задать SHD_CUBE_LOCAL_PARTIALS=0 и SHD_CUBE_SPECIALIZE=0. Для spec и opt1 при сборке задать SHD_CUBE_LOCAL_PARTIALS=0 и SHD_CUBE_SPECIALIZE=1. Для opt2 используется сборка по умолчанию.

| Режим | Команда | CUBE_COPIES | SHD_CUBE_FAST_BACKWARD | CUBE_MMA_GRAD |
|---|---|---:|---:|---:|
| serial | pure-fit | 1 | 0 | 0 |
| gpu | pure-batch | 1 | 0 | 0 |
| pair | pure-batch | 2 | 0 | 0 |
| fused, spec | pure-batch | 2 | 1 | 0 |
| opt0, opt1, opt2 | pure-batch | 2 | 1 | 1 |

Для разложения старого цикла на этапы включить CUBE_TRAIN_PROFILE=1 с CUBE_STEPS=10 для pure-fit. Профиль второго прохода охватывает 256 родителей, сквозной профиль пропускает первый пакет и измеряет 256 следующих родителей. Для сравнения градиентов на одном общем входе доступен CUBE_COMPARE_GRAD=1 с CUBE_STEPS=1 и включённым SHD_CUBE_FAST_BACKWARD. Обычное обучение эти измерения не выполняет.
