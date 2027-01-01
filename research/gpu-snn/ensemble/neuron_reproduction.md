# Один гибридный варп. Воспроизведение пятой серии

[Протокол](neuron_protocol.md) · [Программный интерфейс](cell_usage.md) · [Архивы измерений](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/main/research/gpu-snn/ensemble/generation5)

Выполнять на GPU с nvcc, cuobjdump, cuBLAS и Python с numpy 2, scipy, scikit-learn, h5py, threadpoolctl и cupy-cuda12x 13.6.0. Использовать один каталог на исполнителя. ROOT указывает на этот каталог, FINISH — абсолютный Unix-срок в секундах. Ограничить всё задание внешним timeout. Каталоги private-* с моделями нужны до конца всех связанных измерений. Для пятой серии опубликованы только сводные JSON. Исходные записи, индивидуальные решения и модели не входят в архивы.

~~~bash
export ROOT="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${FINISH:?Set absolute stop time}"
bootstrap() {
  cd "$ROOT" || return 1
  SRC="$1"
  curl -fsSL --retry 5 "https://raw.githubusercontent.com/TryDotAtwo/SNN/$SRC/research/gpu-snn/ensemble/bootstrap_peers.py" -o bootstrap.py &&
  python3 bootstrap.py "$SRC" && cd research/gpu-snn/ensemble
}
RUN=3a1cedec63df23fe953e8c072bca7689c63e2453
HELD=a5ff8786f8e31e936beccabb5304df10732d14f4
POOL=471ce4c7fd7b7c66d5460c9917c0c0f098300dbb
~~~

Для каждой задачи из image series forecast speech separation memory anomaly control symbol events shd nmnist задаём name. Независимые задания распределяются по исполнителям. В серии использовали девять RTX. Измерение времени каждой модели идёт без параллельного обучения на том же устройстве.

~~~bash
if [ "$name" = anomaly ]; then
  bootstrap "$POOL"
  python3 cell_pool.py "$name" "$SRC" "$ROOT" "$FINISH"
else
  bootstrap "$RUN"
  python3 cell_panel.py "$name" "$SRC" "$ROOT" "$FINISH"
fi
PARENT="$SRC"
if [ "$name" = nmnist ]; then bootstrap 2dc8244610970bce35b4e4269a60c3a851bed903; else bootstrap "$HELD"; fi
python3 cell_confirm.py "$name" "$PARENT" "$SRC" "$ROOT" "$FINISH"
~~~

У anomaly первые три обучения сохранились из последовательного запуска RUN. При возобновлении POOL заимствовал их и совмещал работу остальных в независимых потоках. На чистом запуске POOL выполняет все строки. Потреблённое время перекрывающихся обучений нельзя складывать. Первая строка для каждого исполняемого пути измеряет конкретные выбранные веса. Для одинакового ядра влияние смены весов проверяется отдельно у выбранных моделей. В замерах с повторными запросами повторы одного входа не являются независимыми наблюдениями. Для дальнейших решений приоритет имеют раздельные порядки вызова на всех доступных запросах. Когда оценка колеблется вокруг единицы, считаем вопрос открытым. Число повторений из старого протокола не служит правилом для новых измерений.

Следующие вызовы независимы при наличии родительских файлов. Перенос на SSC и девять дополнительных групп SHD использует зафиксированное объединение выборов SHD. Для cell_groups задать part от 0 до 2, для distill_groups от 0 до 1. Папки моделей между машинами не пересылаются.

~~~bash
bootstrap "$HELD"
set -- softpre-1-box-direct pre-4-fast-factor softpre-0-box-factor lif-0-fast-factor
python3 cell_panel.py ssc "$SRC" "$ROOT" "$FINISH" "$@"
python3 cell_confirm.py ssc "$SRC" "$SRC" "$ROOT" "$FINISH"
python3 cell_groups.py "$part" 3 "$SRC" "$ROOT" "$FINISH" "$@"
bootstrap ba88998f3f48b768e0efb6bf7f321f590720ab93
python3 distill_groups.py "$part" 2 "$SRC" "$ROOT" "$FINISH"
~~~

Для name=shd родитель RUN, для name=ssc родитель HELD. Для каждого скрипта используется исходный каталог той задачи.

~~~bash
bootstrap eadb0ddaf240d74b422a5025fe1dbf91ead25eff
python3 lif_student.py "$name" "$SRC" "$PARENT" "$ROOT" "$FINISH"
bootstrap 6bcea6b34c65947bfa9a9b722fa398bb9de4f255
python3 target_controls.py "$name" "$SRC" "$PARENT" eadb0ddaf240d74b422a5025fe1dbf91ead25eff "$ROOT" "$FINISH"
bootstrap 628a1fa3412e309a8ac86d9e9fc253a3e348da85
python3 axes_panel.py "$name" "$SRC" "$PARENT" "$ROOT" "$FINISH"
bootstrap 7a1db6d884ccf3ad33c466c13bfc5b30509785f4
python3 replay_panel.py "$name" "$SRC" "$PARENT" "$ROOT" "$FINISH"
bootstrap 610669a78a1c13511bc2cecad11112e169ff0dc4
python3 kinetic_panel.py "$name" "$SRC" "$PARENT" "$ROOT" "$FINISH"
~~~

Для речи проверка смещения использует исходное ядро CTC. Сначала получаем дополнительный скрипт, затем возвращаем зависимости CTC. Для symbol нужна собственная папка RUN.

~~~bash
bootstrap c2b771123132cb8be37598d72c5962417d7117f4
python3 digit_edits.py "$RUN" "$SRC" "$ROOT"
bootstrap 7d8d2230460d533b0f1148087d44d330745264b1
python3 alignment.py "$SRC" "$RUN" "$ROOT" "$FINISH"
bootstrap 21a76d84646e538a99673375ec61d93b6bc09213
bootstrap 7d8d2230460d533b0f1148087d44d330745264b1
python3 blank_bias.py 21a76d84646e538a99673375ec61d93b6bc09213 "$RUN" "$SRC" "$ROOT" "$FINISH"
bootstrap a084557d253b7d7271958538f64f4e91fa4a83af
python3 token_table.py "$SRC" "$RUN" "$ROOT" "$FINISH"
~~~

Сводка использует опубликованные записи без обучения. Дополнительный аргумент учитывает раздельную проверку качества на N-MNIST.

~~~bash
bootstrap 2dc8244610970bce35b4e4269a60c3a851bed903
python3 -u neuron_summary.py 7949d72ce8d11a4eaa7a50b1b5a3dbcca1794c32 "$SRC" "$ROOT" '{"confirm_nmnist":"2dc8244610970bce35b4e4269a60c3a851bed903"}'
~~~
