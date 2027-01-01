# Hybrid spiking ensembles on one GPU

Research log, starting from [the original project](https://github.com/TryDotAtwo/SNN/tree/c70b43800d9e204d0620afd323213df773584d17). Code Apache-2.0. Original text and measurements CC BY 4.0.

## Качество и время ответа при разных размерах запроса

[Результаты 41 обучения](shape_results.md) · [Протокол выдачи](shape_protocol.md) · [Загрузка весов](checkpoints.md) · [Открытые результаты](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/main/research/gpu-snn/ensemble/generation6)

При поштучной выдаче спайковые контроли тратили меньше времени на один верный ответ на всех четырёх классификациях. С пакетами исходный гибридный варп выигрывал на трёх. На аномалиях мягкий сброс улучшил F1 и сократил медианную задержку при обеих формах входа. Веса 13 доступных контрольных точек загружены обратно из открытого набора и восстановлены.

## Обучение одного варпа при ограничении скорости

[Результаты 1344 обучений](neuron_results.md) · [Повторение](neuron_reproduction.md) · [Обучение и дообучение](cell_usage.md) · [Измерения](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/21502c401c1e3e2fb368a26a4c574d678e57b937/research/gpu-snn/ensemble/generation5)

## Сравнение с другими спайковыми сетями

[Двенадцать сравнений, 87 обучений](peer_results.md) · [Методика и запуск](peer_protocol.md) · [Литература и внешние реализации](peer_design.md) · [Адаптивный варп и дообучение](adaptive_warp.md) · [Агрегаты](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/503140c68f8b43f1a946663547e1a63f3b3c36bf/research/gpu-snn/ensemble/generation4)

Варп выиграл пять из десяти исходных задач у выбранной по валидации SNN. На полном SHD у него 66,65% против 88,12% у однослойной adLIF. На полном N-MNIST получено 96,43% против 97,95% у adLIF и 98,54% у свёрточной LIF на SpikingJelly. На позднем адресе и тексте каждый из трёх варпов обошёл каждую из четырёх однослойных SNN в этой серии.

В отдельной [проверке переноса на девять дикторов](held_groups.md) добавление тока с обучаемой зависимостью от спайка и потенциала помогло на всех девяти группах при 18 проходах. Точность по записям выросла с 50,56% до 54,87%. У adLIF с проекцией на 32 канала на этих разбиениях 68,58%. [Параллельное считывание](decode_cost.md) ускорило самостоятельную генерацию 67 символов на одной записи с 6,552 до 0,804 мс при тех же выходах.

## Один обучаемый варп на 1984 нейрона

[Результаты по десяти задачам](results3.md) · [Метод, API и запуск](method3.md) · [Модель и дообучение](contacts3.py) · [CUDA-инференс](resident3.cu) · [Агрегаты](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/3dbc475045868888186e83530417a56f9a8bcca1/research/gpu-snn/ensemble/generation3)

Реплики на разных входах объединяют градиенты перед одним обновлением общей модели. Проверены полный и усечённый обратный проход, пересчёт, следы, локальные ошибки, эволюция масок, новые веса и перестановки адресов. На исходных десяти задачах коэффициенты исходящих спайков улучшили восемь результатов по отношению к прямому BPTT. Подстановка фиксированных констант вернула одиночный изолированный проход в пределы 5% от исходной задержки в трёх сравнениях.

## Вторая серия на 999 936 нейронах

**[Эволюция, иерархия и адресный возврат](results2.md)** · [Метод и запуск](method2.md) · [Подбор модели](cross2.py) · [Пересчёт сводки](review2.py) · [34 архива на HF](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/e9e2c8a107fee4b6eb25a4d3d65740aec3039b1d/research/gpu-snn/ensemble/generation2)

504 варпа по 1984 нейрона на один вход, от 63 до 504 экспертов. На десяти задачах получено 1720 строк сравнений. Обучение локальной динамики улучшило 47 из 70 пар относительно фиксированных экспертов. Скрещивание улучшило 31 из 70 относительно независимого обучения. В двухуровневой эволюционировавшей сети прямой путь от варпов к верхним нейронам помог на 8 из 10 задач, сам адресный возврат при таком пути — на трёх. Медианная задержка всей схемы с прямой связью и возвратом в 2,38 раза выше, чем у изолированных эволюционировавших экспертов с одним прямым рекуррентным уровнем.

Разбиение обошло связную модель по тестовой оценке в 7 задачах из 10. Убедительной прикладной победы одновременно над связной SNN и сильным компактным решением не получилось. В [отчёте](results2.md) разделены результаты по задачам, эффект адреса и содержания, цена синхронизации, проверка одинаковых весов в двух режимах на одной RTX 4090 и ограничения потокового измерения.

## Основная серия на реальной SNN

**[Результаты 10 задач и 841 сравнения](results.md)** · [Метод и повторение](native_method.md) · [Программа](charter.md) · [Адаптивный вызов](auto.py) · [14 архивов на HF](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/6a8d206fed20044ca28ba711e4405bc762eb9dba/research/gpu-snn/ensemble)

Десять одновременно арендованных однокарточных узлов, одна задача на узел. 1 003 904 клетки на вход. Сопоставлены исходная связная сеть, 506 самостоятельных варповых сетей и 253 сети по два варпа. Испытаны пять способов разнообразия, простые и спайковые головы, редкие возвратные команды, пакетное и потоковое исполнение с обычными streams и Green Contexts.

Многомасштабные эксперты помогли на нескольких задачах относительно связной сети. Одновременного убедительного выигрыша у сильного компактного решения не установлено. На разделении голосов контроль с маской, зависящей только от времени, объясняет большую часть эффекта. При позднем запросе своевременный возврат адреса снимает доказанное ограничение канала, а прямой доступ эксперта к адресу даёт тот же результат.

[Обзор для десяти задач](task_evidence.md) и [решения о дополнительных проверках](findings_plan.md) дополняют первоначальное исследование. Весь основной код и отчёты находятся в этом каталоге. Остальной проект используется как неизменённая исходная реализация. Ниже оставлены первоначальная постановка и меньший пилот для сопоставления.

## Evidence and decisions before measurement

* [Wijesinghe et al., Table 3](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2019.00504/full) at 1,000 total cells report 86.9% for one liquid and 89.0% for four with a common readout. Separate classifiers with partitioned training data reach 82.5% and 83.1%. The latter change two variables. Their cost estimates do not establish GPU latency. Keep training examples common, rewire recurrent contacts at fixed fan-in, and compare the same readouts across graphs. Report variable-contact comparisons separately.
* [Neculae et al.](https://arxiv.org/abs/2010.14619) study pooling predictions of trained spiking classifiers. Compare mean probabilities and a jointly fit decoder. Record individual errors, joint failures and the gap to oracle selection. Pooling may fail even with complementary errors. [HRF-Res](https://github.com/AuroraMicheli/HRF-Res) provides a useful same-reservoir readout comparison. [LiquidCortex](https://github.com/rmems/LiquidCortex.jl) uses sparse matrix operations for multiple lobes. Neither establishes costs for register-resident bidirectional spike coupling.
* [Late pairs](../learning/late_results.md) give 4900 versus 571 complete quartets under a restricted head. [Cuts](../learning/cuts.md) require separated information for that obstruction. Two threshold cells detecting the two unequal ordered bit pairs and a spike OR already remove it when the retrieved bits reach the head. [Voice](../learning/voice_results.md) shows why input alignment matters. Following [fresh windows](../learning/fresh_plan.md), freeze selection before held-out scoring. No personal data used here.
* [Implementation](../../../region_snn_device.cuh) reads old spikes in both directions. Preserve this clock. The 46 × 12 × 1920 example and [the relay configuration](../README.md) are distinct. Neither sets ensemble size. Extend [selection](../selection.md) with graph and delivery contracts. Use compiled occupancy and actual workspace. A multiwarp CTA can share memory but cannot claim an SM exclusively.
* [Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html) and [guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html). Query resource geometry and verify returned groups. Default 7.x/8.x alignment is two SMs. Never assume one. Disjoint SMs allow concurrent work but do not guarantee progress or isolate memory bandwidth. Use finite launches with producer events recorded before waits, bounded buffers and a serial fallback. Charge the reduced producer capacity against possible overlap.

## What feedback can buy

Consider an upstream expert with a retained arbitrary n-bit record X. Only the head learns a later address i. Allow a fixed p-bit publication before the address, one b-bit return message and a fixed q-bit reply. All information including spike timing is counted. For exact retrieval, 0 ≤ p ≤ n, the optimal worst-case reply length is

    q = ceil((n − p) / 2^b).

Fix a largest publication class. It contains at least 2^(n−p) records. Collect a record's replies to every possible return message into one string. Within this class equal strings imply identical answers at every address, hence identical records. The string has at most q·2^b bits. Conversely publish p fixed coordinates, partition the rest as evenly as possible among return messages and reply with the requested group padded to q bits. For already published coordinates ignore the reply. This is an information optimum with unrestricted computation, not a cost guarantee for LIF implementation.

For uniform independent records and addresses with average bit error e ≤ 1/2, the same table plus publication yields a reconstruction at distortion e. Conditional entropy is bounded by the sum of the binary entropies of coordinate errors, hence p + q·2^b ≥ n(1 − h₂(e)). Independent shared randomness can be conditioned on before applying concavity. Variable lengths or observable timing require counting the full transcript alphabet.

With a common address at the expert one outgoing bit suffices without feedback. With enough head storage a full initial publication also suffices. Therefore test restricted routing separately from common input. Compare genuine feedback with an identical schedule carrying constant messages and with direct address delivery. The first removes the information, the second tests whether recurrence is needed. An unrestricted compact indexed store is mandatory. This bound says nothing about a shared-input accuracy gain.

## First comparisons

Use a public non-personal temporal classification task alongside controlled retrieval. Separate feature generation from head training to reuse identical spikes. Charge end-to-end service independently, including copies, queuing, dropped or late answers, first response, period, workspace, training and compilation. For equal arrival traces count correct on-time answers over all requests. Window and incremental decoding must see the same time bins. Test changed dynamics separately. Reject a speed explanation if equal-quality compact processing dominates. With insufficient evidence for a prior, give break-even work at measured savings and defer optional tuning when even its maximum remaining saving cannot repay it.
