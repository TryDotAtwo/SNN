# Реакция SNN на ход кубика

[Результаты](../../results/beam/cube3/events25/README.md) · [Подготовка отрезков](CUBE_SEGMENTS.md) · [Наследование состояния](CUBE_PATH.md)

Один полный корень на 25 тактов. Для каждого следующего слоя CPU формирует список изменённых цветов относительно победившего предка. У всех режимов одинаковые 998 входных областей и полная нейронная динамика внутри окна. Обозначим входную проекцию текущего кубика через X, изменение проекции через D. Корень получает X на тактах 0, 10 и 20. У детей следующие варианты.

| Имя | Такт 0 | Такты 10 и 20 | Что хранится вне нейронов |
|---|---|---|---|
| trace | X | X | FP32-проекция, которую обновляют суммой разностей весов |
| onset | X + 0,5 D | X | Та же проекция |
| impulse | D | 0 | Для входа нужны только старые и новые цвета изменившихся наклеек |

На остальных тактах внешний ток равен нулю. В режиме trace D поступает от хоста в виде событий, X обновляется на GPU. В режиме onset коэффициент применяется только на первом такте после хода. В градиенте по X учитываются оба появления X в разностях соседних позиций. Для impulse adjoint берётся только с первого такта каждого ребёнка с поправкой за следующего ребёнка. В начале отрезка во всех схемах дифференцируются все три импульса корня.

Оптимизируется ошибка на 25 тактах с коэффициентом 1 и ошибки на 5, 10, 15, 20 тактах с коэффициентами по 0,15. Считывание разделено на два интервала. Доступные интервалы нормированы по наблюдённой длине, отсутствующий второй интервал даёт нулевой вклад. Одна и та же линейная голова обслуживает все горизонты. На каждом отрезке выполняется один обратный проход.

## Запуск из корня проекта

CUDA 12.8, C++17, Rust. Для переиспользования контролей нужны прежние файлы из results/beam/cube3. Для независимых сборок front используйте отдельные каталоги или сохраните каждый собранный каталог целиком вместе с динамическими библиотеками. В командах ниже подразумевается чистый рабочий каталог. На разных GPU можно независимо обучить три модели. Сравнение времени проводится на одной свободной карте.

~~~bash
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0 CUBE_GRAPH=0
export SHD_CUDA_ARCH=sm_89 CUBE_MMA_GRAD=1 CUBE_CREDIT=local SHD_CUBE_FAST_BACKWARD=1
export CUBE_PROBE_POLICY=1
SHD_CUBE_PATH=1 bash training/beam/build_cube_batch.sh train
(
  export CUBE_AUX_WEIGHT=0.6 CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral
  cube-train/run pure-path-fit out/trace
  CUBE_ONSET=0.5 cube-train/run pure-path-fit out/onset
  CUBE_PATH_MODE=delta CUBE_EVENT_ONCE=1 cube-train/run pure-path-fit out/impulse
)
export SHD_CUBE_FAST_INFER=1
SHD_CUBE_PATH=0 bash training/beam/build_cube_batch.sh front
mv cube-front stateless
SHD_CUBE_PATH=1 SHD_CUBE_PACKED_CARRY=1 bash training/beam/build_cube_batch.sh front
mv cube-front packed
SHD_CUBE_PATH=1 bash training/beam/build_cube_batch.sh front
prev=results/beam/cube3
mkdir -p out/{mixed,trans}
cp "$prev"/segments25/mixed/out/mixed/final.{io,f32le} out/mixed/
cp "$prev"/path25/paired/out/trans/final.bin out/trans/
moves="$prev/path25/paired/changes.csv"
roots="$prev/path25/paired/out/integral/integral_test.csv"

for m in trace onset impulse; do
  export CUBE_PATH_MODE=integral CUBE_ONSET=0 CUBE_EVENT_ONCE=0
  if [[ "$m" == onset ]];then export CUBE_ONSET=0.5; fi
  if [[ "$m" == impulse ]];then export CUBE_PATH_MODE=delta CUBE_EVENT_ONCE=1; fi
  for k in 5 10 15 25; do
    export CUBE_EVENT_TICKS=$k
    for variant in mem cold packed; do
      if [[ "$m" == impulse && "$variant" == packed ]];then continue; fi
      export CUBE_EVENT_RESET=0
      net=cube-front/run
      if [[ "$variant" == cold ]];then export CUBE_EVENT_RESET=1; fi
      if [[ "$variant" == packed ]];then net=packed/run; fi
      name="${m}_${variant}_$k"
      "$net" pure-probe "out/$m" "$name" "$moves" "$roots"
      "$net" pure-path-eval "out/$m" "$name"
    done
  done
done
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_ONSET=0 CUBE_EVENT_ONCE=1
for variant in packed cold; do
  if [[ "$variant" == cold ]];then net=cube-front/run; export CUBE_EVENT_RESET=1
  else net=packed/run; export CUBE_EVENT_RESET=0; fi
  "$net" pure-probe out/trace "trace_single_${variant}_25" "$moves" "$roots"
  "$net" pure-path-eval out/trace "trace_single_${variant}_25"
done
export CUBE_EVENT_ONCE=0 CUBE_EVENT_RESET=0
for m in mixed trace onset; do
  stateless/run pure-frontier "out/$m" "${m}_fast"
  CUBE_GRAPH=1 stateless/run pure-frontier "out/$m" "${m}_graph"
done
CUBE_PATH_MODE=reset cube-front/run pure-probe out/mixed mixed "$moves" "$roots"
CUBE_PATH_MODE=trans cube-front/run pure-probe out/trans trans "$moves" "$roots"
CUBE_PATH_MODE=trans CUBE_GRAPH=1 cube-front/run pure-probe out/trans transgraph "$moves" "$roots"
cube-front/run pure-frontier out/trans trans
CUBE_GRAPH=1 stateless/run pure-frontier out/trans transgraph

rustc --edition=2021 -O training/beam/cube_move_report.rs -o move-report
./move-report out/*/*_probe.csv >response.csv
CUBE_CHANGE_ROOTS="$roots" ./move-report out/*/*_probe.csv >size.csv
CUBE_COMPARE_ENDPOINTS=1 ./move-report out/trace/trace_mem_{5,25}_probe.csv
~~~

Каждый файл *_probe.time.csv содержит замер после прогрева для всех ширин 1–8. Измеряется только обработка пакета детей, от вызова с готовыми цветами до возвращения всех выходов на CPU. Агрегированное время на ребёнка не равно задержке одиночного запроса. Время решения в *_summary.csv учитывает все уровни со стартом, передачу данных и работу поиска.

Флаг CUBE_EVENT_RESET сбрасывает состояние нейронов, адаптацию и почтовые ящики. Проекция входа и схема импульсов остаются прежними. CUBE_EVENT_TICKS действует на потомков, а в корне всегда используется 25. Статическое поле ticks=25 в сообщении Rust относится к исходному окну. Фактическая длина дочернего окна напечатана CUDA-драйвером в event child_ticks. Режимы с коротким окном действительно завершают обработку через k шагов. Поэтому глубже первого слоя наследуемое состояние тоже меняется.
