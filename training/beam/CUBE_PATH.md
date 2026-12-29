# Наследование состояния SNN при поиске на кубике 3×3×3

[Результаты на RTX 4090](../../results/beam/cube3/path25/README.md) · [Базовая сборка](CUBE_BATCH.md)

Вход состоит из 48 цветов. В корне задаётся `x = b + W s` по всем цветам, где `s` кодирует один активный цвет на позицию. После хода CPU формирует пары старого и нового цветов только для изменившихся наклеек. Для режима `delta` GPU суммирует соответствующие разности столбцов матрицы W. В режиме `integral` GPU прибавляет эту сумму к предыдущей проекции в FP32. Математически она равна проекции текущего кубика с возможной разницей из-за округления. Оба режима подают импульсы на тактах 0, 10, 20. Голова читает две группы счётчиков за 10 и 15 тактов.

В каждом слое Rust выбирает единственного предка после удаления дубликатов. Состояния нейронов остаются в двух чередующихся буферах GPU. Дочерние блоки читают напряжения и спайки напрямую по индексу предка. Остальные данные, включая входящие сообщения, копируются отдельным ядром. Размер параметра ядра с событиями фиксирован. Сокращение объёма передачи по PCIe здесь не предполагается. Один вызов обслуживает слой шириной до 8.

При обучении каждый батч из 32 позиций состоит из четырёх траекторий. Данные получены блужданием от цели. Внутри траектории идём в обратном порядке, чтобы последний наблюдаемый ход не выдавал ответ простым обращением. Порядок траекторий перемешивается заново каждую эпоху. Метки берутся из известных путей текущей эпохи. Веса обновляются после четырёх траекторий. Градиент проходит через 200 тактов локальной динамики с учётом потерь во всех восьми окнах. У дальней связи обучается вес на стороне получателя, градиент к отправителю через сообщения остановлен. Для `delta` градиент по полной проекции позиции i равен разности градиентов входа i и i+1. Последний берётся с нулём справа. Для `integral` это градиент входа i.

Команды из корня репозитория в чистом окружении. Использованы CUDA 12.8, sm_89, Rust и C++17. Можно выполнять обучение в отдельных контейнерах с одинаковыми исходниками. Перед поиском перенести в общий каталог по паре final.io и final.f32le каждой SNN и final.bin трансформера. Выбор чекпойнта зафиксирован после 10-й эпохи.

~~~bash
export SHD_CUDA_ARCH=sm_89 CUBE_COPIES=2 CUBE_CREDIT=local CUBE_CORE_SAMPLES=32
export CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1
export CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0
SHD_CUBE_PATH=1 bash training/beam/build_cube_batch.sh train
CUBE_PATH_ORDER=1 cube-train/run pure-batch out/walk
CUBE_PATH_MODE=delta cube-train/run pure-path-fit out/delta
CUBE_PATH_MODE=integral CUBE_COMPARE_GRAD=1 cube-train/run pure-path-fit out/integral

SHD_CUBE_PATH=1 bash training/beam/build_cube_batch.sh front
cube-front/run pure-frontier out/walk reset
cube-front/run pure-frontier out/integral integral_reset
CUBE_PATH_MODE=delta cube-front/run pure-path-eval out/delta delta
CUBE_PATH_MODE=integral cube-front/run pure-path-eval out/integral integral

# Сборка со специализацией для независимых позиций заменяет cube-front.
SHD_CUBE_PATH=0 SHD_CUBE_FAST_INFER=1 bash training/beam/build_cube_batch.sh front
CUBE_PATH_ORDER=1 cube-front/run pure-big-fit out/trans
cube-front/run pure-frontier out/walk fast
cube-front/run pure-frontier out/trans trans
CUBE_GRAPH=1 cube-front/run pure-frontier out/walk fastgraph
CUBE_GRAPH=1 cube-front/run pure-frontier out/trans transgraph

# Разбор потери кратчайшего пути по записанным слоям после поиска.
rustc --edition=2021 -O training/beam/cube_trace.rs -o cube-trace
./cube-trace out/*/*_trace.csv >losses.csv
rustc --edition=2021 -O training/beam/cube_path_value.rs -o cube-path-value
CUBE_PAIRED_CHANGES=changes.csv ./cube-path-value out/*/*_trace.csv >values.csv
~~~

Режим `integral_reset` заново вычисляет вход по полной доске и сбрасывает динамику на каждой позиции. Так можно проверить полезность сохранённой истории при тех же весах. Возможны малые различия из-за порядка сложения и асинхронной доставки. Режим `reset` использует тот же исполняемый файл и отдельно обученные независимые позиции. Режимы `fast` и `fastgraph` используют те же веса, что `reset`.
