# A9.4.3 — GPU replay МГУ270 (без scoring)

Исходная база реализации: `c35e3d1c16c329d19cf9b8f1e022f4f729c66637`.
Это инженерная проверка четырёх фиксированных A8, не исследовательский результат.
Запуск — только пользователем после приёмки кода, A9.3 TRANSFER VERIFIED и принятого CPU A9.4.2.
Из чистого checkout `DriveMemDyn-DataAstra`, после проверки очереди:

```bash
sbatch scripts/drivememdyn/data_astra/run_a9_gpu_replay.sbatch
```

Launcher запрашивает одну GPU в `batch`, без закрепления узла или физического индекса.
`CUDA_VISIBLE_DEVICES` сохраняется от Slurm; Python требует ровно одну видимую A100,
использует логический `cuda:0`. Другие GPU не опрашиваются и не выбираются.
Требуются существующие runtime/envs/drivesuprim39, runtime/ и >=1 GiB до soft quota.
Не устанавливает зависимости, не переносит файлы, не меняет модель, scorer или данные.
Задание не возобновляется: каждая попытка создаёт новый приватный `runtime/a9-gpu-JOB.*`;
`flock` исключает второй запуск этого launcher. Повторный запуск в прежний каталог запрещён.

## Разделение этапов

1. `infer`: SHA-pinned index/marker, роль/выборка, A8 request/environment/execution
   используются только для происхождения и фиксированных входов. Модель получает только
   наблюдения из `inputs/a7/` и `inputs/photos/`, checkpoint и исходный словарь.
   `offline_only/`, reference exports/episodes/scores, Metric Cache не читаются.
   Не вызывается полная `transfer.verify`: она читает offline payload и относится к A9.3.
   A8 `verified.json` не открывается и не десериализуется: его summary содержит метрики.
   Из закреплённого индекса пакета проверяется только SHA этого маркера.
2. Фиксируются source pins, точная пара `REFERENCE` против принятой Astra
   `astra_diagnostic_export_off`, версии пакетов A8, checkpoint и фактический
   teacher vocabulary `18a101fb60587aa7de811c71e4652f4009e3ddd4a9323148e505c744cfc5f78e`.
   Несовпадение пакетов — STOP, не автоматическая установка или ослабление.
3. FP32/batch1/seed42, TF32 и benchmark выключены, eval/no_grad.
   По каждому эпизоду: 11 JPEG-троек, SHA, RGB/размер/непустота, A7 history/status.
   Локально точно сравниваются входы teacher list path и независимого crop/current path,
   затем записанные и перечитанные ready image/status `.npy` и третий forward.
   Сравниваются все головы/кандидаты/выбор, не только final_traj.
   Три forward на эпизод — дополнительная диагностика, не A8 latency benchmark.
4. Все четыре собственных экспорта сохраняются, перечитываются и фиксируются в
   `exports.json`. GPU-процесс заканчивается. Отдельный `compare` процесс без CUDA
   читает только сохранённые собственные и эталонные **экспорты**, не метрики.

## Приёмка и диагностика

Строго: 256/256 полных множеств абсолютных ID на каждом из четырёх токенов,
точные траектории по ID, тот же baseline ID и final_traj, IMI, конечные FP32 головы
и selection scores; точные локальные входы и pins. Нет допуска на траектории.
После STOP 363672 на Singapore согласован единый критерий решения локально и с Astra.
В `parity/` отдельно записаны list_report и ready_report относительно current;
`exact_export=false` не означает отказ, если совпало решение. Все три экспорта
сохраняются и перепроверяются. PASS не утверждает численную идентичность оценок.
Порядок кандидатов, их локальные ранги, ранги каждой головы и selection scores
(ties: absolute ID ascending), max/mean абсолютных дельт — отдельная диагностика.
На величину конечных logits/selection deltas **не вводится порог**.
Одинаковый baseline при неполном пересечении ID не даёт PASS.

`comparison.json` сохраняет FAIL и нарушения по токенам; `*_failure.json` — traceback,
`*_runtime.json` — время/RSS/источники. `inference.json` содержит устройство, config,
teacher SHA, время трёх путей и peak GPU allocated. `execution.json` содержит ревизию,
dirty=false, команду, пакеты, job/host, helper/input pins. JPEG повторно хешируются перед
завершением обоих этапов. `ready_inputs/` — локальные тензоры и их SHA/shape/dtype;
**эталона готовых тензоров Astra нет, сравнение их хешей с Astra не заявляется**.

`verified.json` появляется только после повторного чтения всех собственных экспортов,
parity, ready-input hashes, сравнения и хешей записанных артефактов. Последующая запись
launcher `exit-code`/quota snapshots не включена в marker (они ещё не существовали).
Отсутствие marker, ненулевой exit-code, прерванная job — не PASS и не разрешение на 1176.
Вернуть RUN_DIR, job ID, exit-code, comparison.json, inference.json и VERIFIED_SHA256.

## Локальные проверки

```bash
python -B -m unittest discover -s scripts/drivememdyn/data_astra -p test_a9_gpu_replay.py -v
bash -n scripts/drivememdyn/data_astra/run_a9_gpu_replay.sbatch
```

Синтетика покрывает полные/неполные/дублированные ID, точность траекторий и baseline,
NaN/Inf/неполные головы, порядок/ранги/дельты без выдуманного порога, запись/порчу файлов,
запрет раннего доступа к эталонным экспортам/метрикам/offline, причинность history,
видимую GPU с физическим индексом не 0 и AST grammar Python 3.9.
Реальный Python3.9/CUDA/A100/Slurm, файлы пакета и численный паритет с Astra локально не проверены.
