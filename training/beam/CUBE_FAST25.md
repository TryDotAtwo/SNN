# Сборка для Cube3 с 25 тактами

[Сравнение на RTX 4090](../../results/beam/cube3/fast25/README.md). Используются готовые [веса совместного обучения](CUBE_JOINT.md). Данные берутся из результатов локального проекта. Для запуска в Linux нужны CUDA 12.8, Rust и штатные входы [сборки](CUBE_BATCH.md). Команды выполняются из корня репозитория в чистом рабочем каталоге. Скрипт пересобирает cube-front и cube-variants.

## Один быстрый вариант с полной памятью

```bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
mkdir replay25
mkdir -p replay25/out/{joint,trans}
src=results/beam/cube3/joint25
cp "$src"/joint/out/joint/{final.f32le,final.io,perm.bin,weights.bin} replay25/out/joint/
cp "$src"/paired/out/trans/final.bin replay25/out/trans/
SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 SHD_CUBE_EVENT_CELLS=1 SHD_CUBE_PACKED_CARRY=1 \
 SHD_CUBE_FAST_INFER=1 SHD_CUBE_HALF_SLAB=1 SHD_CUBE_LOCK25=1 CUBE_UNROLL=2 CUBE_EARLY=1 \
 bash training/beam/build_cube_batch.sh front
CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_GRAPH=0 CUBE_TURN=1 CUBE_EVENT_RESET=0 \
 CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral CUBE_ROUTE_PANEL=large CUBE_LOCAL_MODE=0 \
 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0 CUBE_SPIKE_PACK=1 CUBE_SPIKE_WEIGHTS=replay25/out/joint/perm.bin \
 cube-front/run pure-path-eval replay25/out/joint half_two
```

## Все варианты

Подготовьте `replay25` приведёнными выше командами до сборки. Для полной серии вместо сборки одного ядра запустите [сценарий](eval_cube_fast25.sh). Вспомогательные объектные файлы переиспользуются при совместимых флагах.

```bash
for phase in all carry combine cells; do
    bash training/beam/eval_cube_fast25.sh replay25 "$phase" >"replay25/$phase.log" 2>&1
done
rustc --edition=2021 -O training/beam/cube_turn_report.rs -o replay25/report
pairs=()
for f in replay25/out/*/*_summary.csv; do
    name=${f##*/}
    pairs+=("${name%_summary.csv}=${f%_summary.csv}_test.csv")
done
replay25/report replay25 "${pairs[@]}"
```

## Параметры

- `SHD_CUBE_HALF_SLAB=1` включает упаковку в момент привязки модели. Одинаковое значение требуется при компиляции `shd_full_cuda.cu` и `full_forward.cu`. Исходный чекпойнт не меняется.
- `SHD_CUBE_LOCK25=0` сохраняет исходное поведение. Значение 1 требует сохранения всего состояния (`CUBE_EVENT_RESET=0`), 2 требует сохранения только спайков памяти (`CUBE_EVENT_RESET=1`). Оба варианта рассчитаны на 25 тактов с тремя одинаковыми входными импульсами. Несовместимые вызовы отклоняются.
- `CUBE_EARLY` и `CUBE_UNROLL` задаются во время компиляции. Первое число определяет, сколько тензорных модулей выполняют MMA до обработки дальних входов. Второе задаёт развёртку тактов.
- Плотная маршрутизация использует `CUBE_SPIKE_PACK=0` и `weights.bin`. Сжатая использует `CUBE_SPIKE_PACK=1` и `perm.bin`. Это выбор представления межходовых синапсов, независимый от упаковки локальных весов в FP16.

