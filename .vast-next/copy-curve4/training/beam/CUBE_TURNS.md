# Кубик с однократным предъявлением стартовых цветов

[Замеры и ограничения](../../results/beam/cube3/turn25/README.md). Сборка на Linux с Rust и CUDA 12.8. Используются те же входы сборки и предыдущие чекпойнты, что в [CUBE_ROUTING.md](CUBE_ROUTING.md). Все команды выполняются из корня проекта в чистой оболочке.

## Поиск

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 CUBE_COPIES=2
export CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 bash training/beam/build_cube_batch.sh front
bash training/beam/replay_cube_turns.sh turns-replay
```

[Скрипт воспроизведения](replay_cube_turns.sh) копирует входы в новый каталог. [Режимы](eval_cube_turns.sh) запускаются последовательно на одной GPU. Путь out/trans/transgraph_large_test.csv содержит решения прошлой серии, он используется только в отдельном режиме `CUBE_TURN_SCRIPT` после загрузки весов. В живом поиске действуют обычные критерии W8/B128. Новый запуск обучения необязателен.

## Обучение двух сетей

```bash
set -euo pipefail
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 SHD_CUBE_FAST_BACKWARD=1
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_MMA_GRAD=1 CUBE_CREDIT=local CUBE_CORE_SAMPLES=32 CUBE_EPOCHS=10
export CUBE_AUX_WEIGHT=0 CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral CUBE_TURN=1
mkdir turns-train
bash training/beam/build_cube_batch.sh train
for arm in turnraw turntrace; do
    trace=0
    if [[ $arm == turntrace ]]; then trace=1; fi
    mkdir "turns-train/$arm"
    CUBE_TURN_TRACE=$trace cube-train/run pure-path-fit "turns-train/$arm"
done
rustc --edition=2021 -O training/beam/cube_learn_moves.rs -o turns-train/learn
turns-train/learn turns-train/maps.bin
```

В опыте два обучения шли на разных машинах. Для оценки только что обученных сетей в чистом окружении после сборки front используйте `CUBE_RETRAINED=turns-train bash training/beam/replay_cube_turns.sh turns-retrained`. Скрипт берёт сохранённую детерминированную перестановку из turn25/maps.bin. Если изменили обучение перестановок, замените этот вход в скрипте.

## Граница данных

- В [Rust](cube_pilot_graph.rs) полное состояние нужно для порождения детей, проверки цели, дедупликации и отчёта. После корня вход модели при `CUBE_TURN=1` строится только по последней команде выбранной ветки. В [кодировке](cube_turn.rs) это одна из 18 постоянных последовательностей из 48 значений 0–5. Она переиспользует входные синапсы сети. Первые две цифры однозначно кодируют номер хода. Размер передаваемой структуры сам по себе не стал меньше.
- При обучении и фиксированном воспроизведении код действия устанавливается по переходу между соседними состояниями из записанной последовательности. В живом поиске действие берётся из уже выбранного пути. Для меток по-прежнему используется исходная доска. Сброс в начале отрезка обучения соответствует предъявлению новой исходной позиции.
- В [CUDA](../shd/cube_path.cuh) прямой режим заново суммирует только веса кода поворота без чтения старой проекции. При `CUBE_TURN_TRACE=1` след на некорневой позиции равен 0,95 предыдущего следа плюс 0,25 проекции команды. Обратный проход аккумулирует производную по всему отрезку. `CUBE_CLEAR_TRACE=1` убирает первое слагаемое, сохраняя масштаб 0,25. `CUBE_EVENT_RESET=1` сбрасывает нейронную динамику независимо от следа и дискретной памяти.
- `CUBE_TURN_MAP=maps.bin` задаёт отдельную модель перехода. Для каждой команды и целевой наклейки выбирается источник с минимумом ошибок на обучении. Формат — 18 × 48 байт, порядок [команда][приёмник]. Один из шести битов активен для каждой позиции. Ядро relay_turn берёт биты из слота реального родителя, применяет карту, сохраняет новую маску и формирует три импульса для SNN либо обращается к таблице отклика. Состояния предыдущего и текущего слоёв хранятся раздельно. Добавлена явная дискретная память, её переход обучается отдельно от SNN.
- В `CUBE_BLIND_TURN=1` только модель получает код поворота 0 при каждом переходе. Движок поиска по-прежнему совершает реальные ходы.
