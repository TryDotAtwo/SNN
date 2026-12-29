# Обучение SNN на отрезках траекторий кубика

[Результаты](../../results/beam/cube3/segments25/README.md) · [Наследование состояния](CUBE_PATH.md)

Сохраняются 10 эпох, один seed 1, тот же поток блужданий и те же 32 примера на каждом обновлении. В режиме `cuts` каждое ребро внутри исходной траектории с вероятностью 1/4 становится границей между двумя отрезками. В режиме `mixed` используются те же границы, но с вероятностью 1/4 меняется направление всего отрезка. Границы независимы от перестановки блужданий. На границе заново задаются состояние нейронов и полная проекция входа. Остальные позиции наследуют состояние, входная проекция обновляется разностью. Количество тактов на позицию равно 25. Градиенты проходят внутри каждого отрезка длины 1–8 позиций с остановкой на входящих дальних сообщениях. Все отрезки батча вносят вклад в один шаг Adam.

Направления относятся к блужданию от цели, расстояния размечены по известным путям текущей эпохи. Возрастание метки не сертифицирует ошибку хода. Сеть видит только цвета кубика. Для оценки используются точные расстояния отложенной панели. Теги правильности ходов доступны только коду отчёта. Остальные условия описаны в [базовом протоколе](CUBE_PATH.md).

Команды из корня проекта в окружении CUDA 12.8 с Rust. Переменная `prev` указывает на сохранённые результаты предыдущего опыта. Содержимое `out/` создаётся в чистом рабочем каталоге. Два обучения можно выполнять параллельно на отдельных GPU. Для оценки перенести обе пары final.io и final.f32le на одну карту.

~~~bash
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 SHD_CUBE_FAST_BACKWARD=1
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_CREDIT=local CUBE_CORE_SAMPLES=32
export CUBE_MMA_GRAD=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0
prev=results/beam/cube3/path25
bash training/beam/build_cube_batch.sh train
bash training/beam/build_cube_batch.sh front
CUBE_SEGMENTS=cuts CUBE_PATH_MODE=integral CUBE_COMPARE_GRAD=1 cube-train/run pure-path-fit out/cuts
CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral cube-train/run pure-path-fit out/mixed

mkdir -p out/{walk,trans,integral}
cp "$prev"/walk/out/walk/final.{io,f32le} out/walk/
cp "$prev"/integral/out/integral/final.{io,f32le} out/integral/
cp "$prev"/paired/out/trans/final.bin out/trans/
moves="$prev/paired/changes.csv"
roots="$prev/paired/out/integral/integral_test.csv"
net=cube-front/run
for arm in cuts mixed; do
  CUBE_PATH_MODE=integral "$net" pure-path-eval "out/$arm" "$arm"
  "$net" pure-frontier "out/$arm" "${arm}_reset"
  CUBE_PATH_MODE=integral "$net" pure-probe "out/$arm" "$arm" "$moves" "$roots"
  CUBE_PATH_MODE=reset "$net" pure-probe "out/$arm" "${arm}_reset" "$moves" "$roots"
done
CUBE_PATH_MODE=integral "$net" pure-path-eval out/integral whole
"$net" pure-frontier out/walk reset
"$net" pure-frontier out/trans trans

for tool in cube_trace cube_segment_report cube_undo; do
  rustc --edition 2021 -O "training/beam/$tool.rs" -o "$tool"
done
./cube_trace out/*/*_trace.csv >losses.csv
./cube_segment_report "$moves" out/*/*_probe.csv >probe.csv
./cube_undo out/*/*_trace.csv >undo.csv
~~~

В `probe.csv` значение paired_rank_fraction сравнивает оценку расстояния двух детей одного родителя, когда один стал ближе к цели, а второй нет. Меньшая оценка у первого даёт 1, равенство 0,5. Сначала усредняются все такие пары для каждого родителя, затем все родители с обоими типами ходов. Для старых моделей взяты записанные оценки исходной панели. Для новых фиксированные дети заново подаются после каждого корня с общим слотом предка. Список ходов не зависит от выбора новых сетей. В `undo.csv` у всех вариантов поиска сопоставляются только общие дети первого слоя текущего опыта. Для каждого считается вероятность хода назад, который отсеивается дедупликацией. Это другой набор, поскольку у моделей может различаться состав луча.
