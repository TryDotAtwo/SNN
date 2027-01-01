# Контрольные точки на Hugging Face

[Аномалии, 4 модели](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/blob/5bf45e96516304e0c365af339c1286e10a9c2a2a/research/gpu-snn/ensemble/generation6/weights_shape_anomaly-f908b095c9cf5e4c4c01a279aa6d15d89c2996ab.zip) · [События камеры, 3 модели](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/blob/5bf45e96516304e0c365af339c1286e10a9c2a2a/research/gpu-snn/ensemble/generation6/weights_shape_events-f908b095c9cf5e4c4c01a279aa6d15d89c2996ab.zip) · [Изображения, 4 модели](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/blob/5bf45e96516304e0c365af339c1286e10a9c2a2a/research/gpu-snn/ensemble/generation6/weights_shape_image-f908b095c9cf5e4c4c01a279aa6d15d89c2996ab.zip) · [Начало и продолжение обучения, 2 точки](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/blob/5bf45e96516304e0c365af339c1286e10a9c2a2a/research/gpu-snn/ensemble/generation6/weights_cell_api-dbb38ad696a2858a85c15aa9b64aa397ac3aa26a.zip)

Все 13 контрольных точек повторно скачаны на вычислитель по неизменяемым адресам и загружены [проверкой](verify_checkpoint.py). Ранний архив исходной модели для аномалий входит также в полный набор и не считается дважды.

Публикация весов включена в ходе шестой серии. Модели первых пяти уже удалённых исполнителей этой серии не восстанавливались для архива. Имена файлов `weights_<задача>-<ревизия>.zip`. Обычные shape_panel.py и cell_api.py после записи результата собирают [архив](checkpoint_bundle.py). Каждый архив должен быть передан отдельно от агрегатов в ту же папку набора TryDotAtwo/snn-gpu-results с помощью однообъектной подписанной загрузки с вычислителя. Перед освобождением машины по опубликованной ревизии проверяется фактическая загрузка архива и восстановление моделей. Ключ Hugging Face на вычислитель не передаётся.

Архив содержит manifest.json, выбранные веса FP32, параметры нормировки, центр считывания и параметры нейрона. Нет оптимизатора, индивидуальных признаков, записей, ответов по примерам или логов. При продолжении моменты Adam инициализируются заново. Для спайковых контролей входные статистики берутся у исходного эксперта той же задачи. Формат относится к одиночному варпу и контрольным сетям Peer.

~~~python
from checkpoint_bundle import restore
from engine3 import Engine

model, weights = restore(archive, label, Engine(42, "cell_build", study=True))
if weights is None:
    prediction = model.prepare(len(x)).predict(x)
else:
    prediction = model.predict(x, weights)
~~~

label — ключ из models в manifest.json. Для дообучения гибридного эксперта используйте model.finetune из [руководства](cell_usage.md). Ревизия в manifest.json задаёт код обучения. Для файлов, созданных до включения упаковки, используйте checkpoint_bundle.py из bbd0c4efa0addb5142ecbc520766097f57c2652c с теми же исходниками модели. Повторная загрузка с исходной ревизии результатов не требует доступа к обучающим данным.
