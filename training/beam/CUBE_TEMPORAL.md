# Кубик на 25 тактах. Временное обучение и ранжирование

[Результаты](../../results/beam/cube3/temporal25/README.md) · [Окружение и базовый протокол](CUBE_BATCH.md)

Команды из корня проекта. На каждом старте обучения модель получает прежнюю инициализацию и тот же поток примеров. Метрики считаются по последнему чекпойнту. Для обслуживания сохранённых весов нужны final.io и final.f32le, для трансформера нужен final.bin. Скрипт сборки меняет исполняемые файлы в cube-train или cube-front. При смене типа входа пересобрать нужный каталог полностью.

~~~bash
export SHD_CUDA_ARCH=sm_89 CUBE_COPIES=2 CUBE_CREDIT=local CUBE_CORE_SAMPLES=32
export CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1
export CUBE_QUEUE=1 CUBE_PREFIX=25 CUBE_EARLY=0 CUBE_UNROLL=1
export SHD_CUBE_SHIFT=0 SHD_CUBE_SWAP_LATE=0
bash training/beam/build_cube_batch.sh train
SHD_CUBE_FAST_INFER=1 bash training/beam/build_cube_batch.sh front

# У обычной SNN и трансформера можно переиспользовать готовые веса local и matchcore.
CUBE_AUX_WEIGHT=0.3 cube-train/run pure-batch aux
CUBE_RANK_WEIGHT=0.5 cube-train/run pure-batch rank
CUBE_RANK_WEIGHT=0.5 CUBE_AUX_WEIGHT=0.3 cube-train/run pure-batch joint
CUBE_RANK_WEIGHT=0.5 cube-front/run pure-big-fit transrank
for pair in 'local base' 'aux aux' 'rank rank' 'joint joint' 'matchcore trans' 'transrank transrank'; do
  set -- $pair
  cube-front/run pure-frontier "$1" "$2"
done

# Профиль реального слоя. Счёт и передача данных входят во время.
# Разворачивание детей и поиск здесь не выполняются.
for graph in 0 1; do
  export CUBE_GRAPH=$graph
  CUBE_REPLAY_TRACE=local/base_trace.csv cube-front/run pure-frontier local base"$graph"
  CUBE_REPLAY_TRACE=local/base_trace.csv cube-front/run pure-frontier matchcore trans"$graph"
done

# Полный поиск с прогретыми CUDA Graphs. Имя, начинающееся на trans, выбирает трансформер.
for pair in 'local basegraph' 'aux auxgraph' 'matchcore transgraph' 'transrank transrankgraph'; do
  set -- $pair
  CUBE_GRAPH=1 cube-front/run pure-frontier "$1" "$2"
done

# Временная перестановка входа. Один и тот же флаг нужен на обучении и при оценке.
export CUBE_GRAPH=0 SHD_CUBE_SHIFT=1
bash training/beam/build_cube_batch.sh train
cube-train/run pure-batch shift
SHD_CUBE_FAST_INFER=1 bash training/beam/build_cube_batch.sh front
cube-front/run pure-frontier shift shift
SHD_CUBE_SWAP_LATE=1 SHD_CUBE_FAST_INFER=1 bash training/beam/build_cube_batch.sh front
cube-front/run pure-frontier shift swap
~~~

**Временное обучение.** На первой половине окна отсутствующие признаки второго интервала равны центру считывания, поэтому дают нулевой вклад. На тактах 15 и 20 второй интервал нормируется по 5 и 10 тактам. Считывание и цель общие. Ошибка на такте 25 имеет коэффициент 1, остальные по 0,075. Входящие производные суммируются до обратного прохода с учётом длины окна. Отчёт policy_ce отражает исходную кросс-энтропию на конечном такте. Слагаемые ранжирования и промежуточных ответов в этой колонке отсутствуют.

**Позиция в топ-8.** В [cube_rank.cuh](../shd/cube_rank.cuh) положительный ход ведёт к меньшей длине известного пути в данном блоке блужданий. Сглаженная граница восьмого конкурента сравнивается с logsumexp логитов положительных ходов. Температура и отступ равны 0,25. Штраф применяется к 18 ходам одного родителя. На уровне луча всё ещё могут конкурировать до 144 детей от разных родителей. Исходная ошибка по ходам и оценке длины остаётся активной.

**Переносимость.** Формат весов не содержит способа подачи импульсов. Для shift использовать сборку SHD_CUBE_SHIFT=1 с обычным порядком. Флаг SHD_CUBE_SWAP_LATE=1 предназначен только для диагностики на том же чекпойнте. У остальных моделей SHD_CUBE_SHIFT=0.
