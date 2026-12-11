# Перенос данных Astra → МГУ270

## Актуальный сокращённый комплект — 11.12.2026

По согласованию с пользователем полный перенос `exp_v2` прекращён. В `/scratch/pr0201/drivememdyn` сохранён скопированный `dataset`, но удалены только75122 regular `*.pcd` из `dataset/sensor_blobs/test`; камеры, логи и карты сохранены. Отдельно удалён `exp_v2/drex_transfer`. Исходники Astra не изменялись. Это ограничение для текущего camera-only DriveSuprim R34: неприменимость LiDAR к будущим моделям не утверждается.

Точечно перенесены `exp_v2/model_ckpt/drivesuprim_r34.ckpt` (593591742 bytes) и `exp_v2/metric_cache/test/ori` (3770348605 bytes); наблюдён `exit_code=0`. SHA256 checkpoint совпал с ожидаемым `73db58e4ed4353f2238623f11c9ab409cf02470929a585a1b425266077d52a21`. Для cache подтверждены12146 файлов и точное покрытие metadata по опубликованному `scene_filter/navtest.yaml`: duplicates/missing/extra/missing_local_files =0. Это не checksum-проверка содержимого cache и не runtime smoke.

Исходный metadata CSV **не переписывался**: пути начинаются `/workspace/exp_v2/metric_cache/test/ori/`. Для native runtime используется отдельная run-local metadata с отображением prefix на `/scratch/pr0201/drivememdyn/exp_v2/metric_cache/test/ori/`, без копирования cache и изменения оригинала. Loader читает сохранённые пути напрямую.

Последняя наблюдённая квота после pool64: used946791572 KiB, soft965738496 KiB, запас18,07 ГиБ. Отдельный runtime прошёл CUDA matmul/NMS/attention, R34 inference и end-to-end pool64 на4GPU. Полный navtest ещё не выполнен. См. актуальную [точку возобновления](STATE.md); промежуточные записи ниже сохраняют историю, а не текущие блокеры.

**Приведённые ниже команды полного scope — история прежнего плана. Не запускать старые `copy`/`transfer_detached.sh start`: они восстановят исключённые PCD и `drex_transfer`. Старый full-scope `verify` также не соответствует намеренно сокращённой копии.** Новая передача/сверка должна учитывать согласованный состав явно; старый marker v2 не переписывать задним числом.

## Правила вычислительной работы на МГУ270

- По уточнению пользователя 11.12.2026: несколько compute-узлов, на каждом два физических процессора и восемь A100; свободный узел выбирает планировщик. Не привязывать обычный запуск к `cn05` или другому имени. `--cpus-per-task` задаёт CPU-ресурсы задачи, а не число физических процессорных сокетов; наличие восьми GPU не требует запрашивать все восемь.
- По сообщению пользователя, при уже выполняющемся задании `pr0201` следующее встаёт в очередь. Перед новой аллокацией проверить `squeue -u pr0201`; не плодить дубликаты и не останавливать существующие jobs автоматически. Точная реализация ограничения в QoS/account configuration не проверена.
- Login `slurm-master01.sc.test`, пользователь `pr0201`, HOME `/scratch/pr0201`; вычисления выполнять через Slurm, partition `batch`. Для короткой диагностики `--immediate=60` намеренно ограничивает ожидание ресурсов: если выделение не удалось, это не результат проверки Python/модели. Для длительного запуска отдельно выбрать очередь и сохранение логов, не обещать сохранение foreground `srun` после закрытия терминала.
- Наблюдён job334945 на `cn05.sc.test`: две выделенные A100-SXM4-80GB, driver580.178.04; torch видит обе GPU, но CUDA kernel ещё не проверен. Python в compute-выводе 3.12.3 против прежнего login 3.10.12; причина расхождения пока не установлена. Lightning/Hydra/timm/nuplan/Shapely не импортируются, R34 inference ещё не запускался.
- Старый `/scratch/pr0201/drex_runtime/venv` не менять. Наличие Docker/Enroot CLI и `comnetx_latest.sqsh` не доказывает готовность NAVSIM runtime. Следующий шаг — уже выданная read-only проверка symlinks, `pyvenv.cfg` и Python prefixes на login/compute; затем выбор отдельного воспроизводимого окружения с учётом квоты.
- Проверка symlinks завершена: login разрешает прежний venv Python в `/usr/bin/python3.10`, compute `cn01` — в `/usr/bin/python3.12`; pyvenv.cfg общего venv указывает Python3.12.3. Смена версий объяснена разными системными интерпретаторами за ссылкой. Dockerfile проекта использует Python3.9, torch2.0.1 cu118 и torchvision0.15.2; фактический runtime Astra ещё сверить. Не устанавливать зависимости DriveSuprim в старый Drex venv и не менять ссылки для исправления login.
- Данные и код: `/scratch/pr0201/drivememdyn/{dataset,exp_v2}` и `/scratch/pr0201/.worktrees/DriveMemDyn-ad4509064398`. Metadata всё ещё содержит `/workspace/exp_v2/...`; перед smoke обеспечить разрешение этих путей. Полный R34 EPDMS-протокол использует две GPU на одном узле; диагностический запрос одной GPU не меняет этот протокол.
- Фактический Astra runtime подтверждён: Python3.9.23, torch2.0.1+cu118, torchvision0.15.2+cu118, numpy1.23.4, Lightning2.2.1, Hydra1.2.0, timm1.0.30, nuplan-devkit1.2.0, Shapely2.0.7, mmcv-full1.7.2, mmdet2.28.2, mmengine0.10.7, xformers0.0.21; исходное conda-окружение allocated7221628/logical7037667 KiB. Предложен отдельный micromamba prefix `/scratch/pr0201/drivememdyn/runtime/envs/drivesuprim39` с собственным Python вместо старого системно-зависимого venv. Первый шаг — только bootstrap Python3.9.23, не установка всех зависимостей и не inference. Лог планируется в `runtime/bootstrap.log`; существующий runtime не перезаписывать, при ошибке сначала проверить лог. Контейнер оставить альтернативой при проблемах native libs; суммарный peak space установки ещё не измерен.
- Bootstrap выполнен: job335454/cn01, micromamba2.10.0, отдельный Python3.9.23 подтверждён; лог `runtime/bootstrap.log`. Последняя quota used927564284 KiB, запас до soft около36,406 ГиБ. Следующий ещё не выполненный этап — сохранить версионный constraints Astra и установить core PyTorch/NumPy с CUDA matmul-проверкой; это не полный NAVSIM runtime. Constraints по `pip list --format=freeze` не переносит editable sources и не фиксирует их VCS revision.
- Torch stage выполнен: job335631/cn01, `runtime/torch-install.dFAtJFw8.log`; numpy1.23.4, torch2.0.1+cu118, torchvision0.15.2+cu118, CUDA11.8 и реальный matmul на одной GPU подтверждены. Это ещё не R34/двух-GPU проверка.
- Base stage принят по пользовательскому выводу: все перечисленные базовые импорты успешны, `pip check` без нарушений, BASE DEPS READY. Quota used939137368 KiB, запас до soft около25,37 ГиБ. Далее — wheels mmcv-full1.7.2/mmdet2.28.2/mmengine0.10.7/xformers0.0.21 и CUDA native-op checks; пока не выполнено. Затем отдельно nuplan с проверкой provenance Astra, metadata paths и R34 smoke. Полное окружение ещё не готово.

### Текущий итог установки окружения

- Python3.9.23, torch2.0.1+cu118/torchvision0.15.2+cu118, базовые зависимости с Astra constraints, mmcv-full1.7.2/mmdet2.28.2/mmengine0.10.7/xformers0.0.21 установлены в отдельный `runtime/envs/drivesuprim39`; CUDA matmul/NMS/attention и pip check прошли.
- Nuplan1.2.0 установлен из Astra commit `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`, provenance и core imports подтверждены.
- Импорт DriveSuprimAgent и MetricCacheLoader успешен. `DCN v3 unsupported, ignored` относится к необязательному для выбранного resnet34 пути InternImage; точная причина исключения ещё не диагностировалась, собирать DCNv3 для R34 сейчас не требуется.
- Массовые установки завершены. Не добавлять openmim/DCNv3/новый toolkit/контейнер без выявленного блокера. Далее пути и копия metadata, sample cache deserialization, создание модели/веса, feature/inference/scoring smoke и две GPU/DDP; новые пакеты только точечно при конкретной ошибке. Это пока не успешный R34 inference и не новый EPDMS.
- Обновление12.12.2026: job349115/cn16, HEAD `ad45090643986e4f8832e4f3c24dffb828b5aaf1` — реальный single-scene R34 teacher inference успешен, checkpoint hash/cache deserialization/scene/features OK, finite trajectory(1,40,3). Лог `runtime/r34-smoke.WuWU2bPH.log`, trajectory `.log.trajectory.npy`. Scoring/DDP ещё не проверены, нового EPDMS нет. Последняя quota used946791312 KiB, запас до soft18,07ГиБ. Рекомендованный следующий gate — фиксированный малый end-to-end пул на2GPU с adjacent original frames; после его приёмки полный navtest.
- Последующий pool64 принят по пользовательскому выводу:64/64 valid,52 adjacent pairs, mean_score0.893796718316376, `POOL64 ACCEPTED`/`POOL64 READY`. Артефакты `runtime/r34-pool64.iNsX2akg`, CSV `output/2026.12.11.21.22.07.csv`, SHA256 `f6ec27e78a5f3ead4a665842eae73221bd704fcc23672aed8d69e60e55f9981a`. Это инженерная проверка DDP4/model/scoring/CSV с `worker=sequential`, не улучшение относительно исторических83,0677 и не полный navtest. Ray не проверен.

## Полный navtest на МГУ270: протокол запуска

Цель — получить полный валидный CSV исторического R34 на12146 navtest сценах после успешного pool64, а не проверять новую архитектуру. Контрольная опора —83,0676746838 EPDMS; близость числа сама по себе не доказывает эквивалентность исполнения.

- Сохраняются teacher, refinement1/3/256, FP32, batch1, seed42, human penalty filter и scorer weights5/5/2/2/2.
- Вариант исполнения МГУ270: DDP4 на одном узле, CPU-scoring `worker=sequential` на rank0; исторический wrapper с guard2GPU не меняется. Ray не вводится.
- План ресурсов: partition `batch`,1node/1task/4GPU/20CPU/128G/12h, без закрепления узла.12h — запрашиваемый лимит, не прогноз длительности; доступность128G/12h в правилах partition ещё не подтверждена.
- Используется проверенный отдельный runtime, без установки пакетов. Оригинальные cache/metadata, dataset, Astra и старый Drex runtime не изменяются; predictions pickle отключён.
- Перед вычислением нужны clean source revision, checkpoint hash/пустые missing/unexpected keys, точное raw metadata покрытие без duplicates, frozen manifest12146 и минимум10ГиБ до soft quota. Автоматической очистки нет.
- Приёмка: ровно12146 уникальных ожидаемых valid tokens, finite score[0,1], одна согласованная average-строка, свидетельство4rank/device0..3, хотя бы одно доступное finite значение two-frame comfort[0,1] и согласованное среднее comfort. Отсутствие соседнего кадра допускает NaN comfort; независимое полное перечисление adjacent pairs этим launcher не выполняется.
- Run-local metadata/manifest, параметры/Hydra config, окружение, hardware/job/revision, log, CSV SHA и acceptance сохраняются отдельно от checkout. Успешный submit не означает успешный benchmark; после задания нужны CSV-приёмка и exit status.

Файлы launcher: `scripts/drivesuprim/evaluation/msu270_navtest.sbatch` и `msu270_navtest.py`; локальные stdlib synthetic checks — `test_msu270_navtest.py`. После публикации пользователь получает точный SHA и создаёт отдельный detached worktree от него; старый checkout не переключается. Submit — **только из корня нового clean worktree**, поскольку скрипт использует `SLURM_SUBMIT_DIR`, а не путь Slurm spool:

```bash
sbatch scripts/drivesuprim/evaluation/msu270_navtest.sbatch
squeue -u pr0201
```

Перед submit проверить отсутствие дублирующего задания через `squeue -u pr0201`. После `Submitted batch job JOB_ID` терминал можно закрыть. Имя `interactive` здесь нужно механизму Lightning2.2.1, а не интерактивному терминалу. Лог Slurm: `/scratch/pr0201/drivememdyn/runtime/msu270-navtest-JOB_ID.log`; он появится при старте job. Первая строка `RUN_DIR=...` указывает уникальный каталог `runtime/r34-navtest-JOB_ID.XXXXXXXX`.

В `RUN_DIR` сохраняются `revision.txt`, `git-status.txt`, `environment.txt`, `gpus.csv`, quota snapshots, `command.txt`, `tokens.txt`, `manifest.csv`, `metric-cache/metadata/local.csv`, `overrides.json`, `checkpoint-keys.json`, `provenance.json`, `rank-{0..3}.json`, `run.log`, `output/` с Hydra config/CSV, `summary.txt`, `acceptance.json`, `exit-code`. `flock` не допускает одновременного полного прогона этим launcher. При обычной ошибке пишется ненулевой exit-code; SIGKILL/сбой узла могут не дать выполнить trap, поэтому отсутствие exit-code не означает успех.

Финальные маркеры успеха — **`FULL NAVTEST ACCEPTED`**, **`FULL NAVTEST READY`** и exit-code0. Для проверки планировщика после завершения: `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed`. При ошибке прислать job ID и первый traceback/конец Slurm-лога; автоматически не повторять и не менять precision/scorer/refinement.

Локально наблюдены Bash -n PASS и28/28 stdlib synthetic checks на WSL Python3.12 после приёмки Orchestrator (в том числе detached worktree, path/coverage safety, malformed results, rank evidence, quota/lock/exit-code и Python3.9 grammar). Это не серверная Slurm/GPU проверка и не фактический запуск на Python3.9; полный job ещё не отправлен.

## Подтверждённая структура

Источник — вывод пользователя от 06.12.2026, не прямой доступ агента к серверам.

| Astra, физический путь на хосте | Путь в контейнере `egorov_drivesuprim` | Наблюдавшийся размер | Планируемый путь на МГУ270 |
|---|---|---|---|
| `/auto/ws/diffusiondrive_workspace/dataset` | `/workspace/dataset`, read-only mount | около 222 ГиБ | `/scratch/pr0201/drivememdyn/dataset` |
| `/auto/ws/diffusiondrive_workspace/exp_v2` | `/workspace/exp_v2`, writable mount | около 131 ГиБ | `/scratch/pr0201/drivememdyn/exp_v2` |

Исходный scope до сокращения 11.12: весь `dataset` и весь `exp_v2`, кроме строго `exp_v2/drivemem_data/.downloads/`. Кэш скачанных архивов остаётся на Astra. Не исключаем произвольно `*.tar`/`*.zip` из других каталогов и не меняем сохранённые результаты. Планировалось сохранить карты, извлечённые изображения, логи сцен, checkpoints, metric caches, остальной `drivemem_data`, manifests, split records и прежние экспериментальные результаты. Это имеющиеся в этих корнях рабочие файлы, а не утверждение о наличии полного официального NAVSIM trainval: например, `dataset/traj_pdm_v2` в инвентаризации занимает лишь 4 КиБ.

Приблизительные 353 ГиБ получены из `du`; это не точный размер сетевой передачи и не гарантия достаточности квоты. На МГУ270 пользователь и `$HOME` — `pr0201`, `/scratch/pr0201`, login — `slurm-master01.sc.test`. По `df` на общей Lustre `/scratch` достаточно свободного места и inode, но пользовательская/групповая/проектная квота **не подтверждена**. Не считать свободное место всей файловой системы квотой пользователя.

**Обновление по присланной пользовательской квоте:** used 669,764 ГиБ, soft limit 921 ГиБ, hard limit 1024 ГиБ. Остаток — 251,236 ГиБ до soft / 354,236 ГиБ до hard. Новая полная копия ~353 ГиБ практически исчерпала бы hard limit и превысила soft; **её пока не запускать**. Сначала проверить существующие `~/datasets` (~114 ГиБ) и `~/drex_runtime/data` и определить переиспользование/дополнительную квоту. Общий `du` пользователя не завершился за отведённое время. Каталоги `.cache` (~85 ГиБ) и `enroot` (~100 ГиБ) не считаются автоматически доступным для очистки местом.

На обоих хостах есть `rsync` и `tar`. Прямой SSH с МГУ270 на `egorov@93.180.62.99`, порт `27434`, успешно проверен пользователем с интерактивным паролем. Пароль вводится только в терминале; не записывать его в команды, файлы, Git или чат. Копирование идёт напрямую между серверами, не через ноутбук.

### Ещё проверить на login МГУ270 — без запуска заданий

```bash
(
echo '=== Квота Lustre, если утилита доступна ==='
if command -v lfs >/dev/null 2>&1; then
  lfs quota -u "$USER" /scratch
else
  echo 'lfs отсутствует: достаточность квоты уточнить у администратора.'
fi
echo '=== Доступ к Docker daemon на login-узле ==='
timeout 20s docker version
)
```

Этот блок ничего не устанавливает, не меняет права и не запускает контейнеры. Даже успешный доступ к daemon на login-узле не подтверждает доступ на Slurm compute-узле или GPU runtime. Недостаточная/неизвестная квота и невозможность запуска окружения — разные вопросы; не подменять один другим.

## Сначала найти прежние копии

Пользователь сообщил, что небольшой перенос уже выполнялся. Поэтому **353 ГиБ не считаются недостающим объёмом**. До выбора окончательного назначения нужны пути старой копии и read-only сравнение её структуры с Astra. Каталоги с похожими именами или извлечённый пакет Drex не объявляются полным зеркалом NAVSIM. Совпадающие готовые данные надо переиспользовать после проверки, а не передавать заново без причины.

`rsync --dry-run --stats` показывает размер файлов, которые по его условиям требуют передачи, но не точное число будущих сетевых байтов: при настоящей передаче действует дельта-алгоритм. По умолчанию быстрый отбор использует размер/mtime, а финальная checksum-сверка проверяет содержимое. Отдельно учитываются свободная квота, дополнительное место для partial/temp и окружение.

По уточнённому дереву пользователя `~/datasets` содержит сторонние графовые наборы, а не показанное зеркало NAVSIM. В `~/drex_runtime/data`:

| Существующий каталог | Размер | Статус повторного использования |
|---|---|---|
| `navsim_train_v1` | ~18 ГиБ | Пакет прежнего опыта; соответствие исходному layout ещё не установлено |
| `astra_trainval_raw_v1` | ~35 ГиБ | Есть `sensor_blobs` и `navsim_logs`; кандидат для read-only сравнения |
| `astra_trainval_inventory_v1` | ~164 МиБ | Сохранить; это не полный raw dataset |
| `drivemem_spatial_dac_v1` | ~125 МиБ | Сохранить; это отдельный пакет пилота |

Все ~53 ГиБ нельзя заранее объявить совпавшими с Astra или вычесть из дополнительного места для **отдельной** новой копии. Экономия диска появится только при безопасном фактическом переиспользовании существующих файлов без второй полной копии; экономия сети сама по себе не освобождает квоту. Даже идеальное переиспользование всех 53 ГиБ даёт грубую оценку ~300 ГиБ нового места, выше текущего остатка до soft limit (~251,2 ГиБ).

### Read-only сравнение существующего raw root — login МГУ270

Блок не копирует данные и не меняет Drex. Он сравнивает одинаковые относительные пути с двумя вероятными источниками; совпадения только по размеру/mtime пока предварительные. Не убирать `--dry-run` и не превращать старый Drex root в фактическое назначение переноса.

```bash
(
set -euo pipefail
target=/scratch/pr0201/drex_runtime/data/astra_trainval_raw_v1
test -d "$target"
for source in \
  /auto/ws/diffusiondrive_workspace/dataset \
  /auto/ws/diffusiondrive_workspace/exp_v2/drivemem_data; do
  echo "=== Оценка совпадений: $source -> $target ==="
  LC_ALL=C rsync -aH --dry-run --stats --no-owner --no-group \
    -e 'ssh -p 27434' \
    "egorov@93.180.62.99:$source/" "$target/"
done
echo '=== Состав 103 ГиБ writable data root на Astra ==='
ssh -p 27434 egorov@93.180.62.99 \
  'du -h --max-depth=1 /auto/ws/diffusiondrive_workspace/exp_v2/drivemem_data'
)
```

Старый budget runbook указывает на `.downloads/drivemem_camera` как сохраняемый cache исходных архивов. Его текущий размер надо измерить, а не предполагать. Исключать архивы, менять состав «всех данных», удалять их на Astra или чистить другие проекты без решения пользователя нельзя.

### Полученная статистика dry-run

- Основной `dataset`: 236754653214 байт = 220,495 ГиБ; все 676399 regular files требуют передачи при сравнении с прежним raw root. Это сравнение конкретного layout, не поиск одинаковых файлов по всему МГУ270.
- `exp_v2/drivemem_data`: 110273426677 байт = 102,700 ГиБ. Для передачи выбраны 19 новых regular files общим размером 91557780956 байт = 85,270 ГиБ. Остальные 26712 regular files (17,430 ГиБ) пропущены по размеру/mtime; checksum-идентичность ещё не проверена.
- `du` на Astra: `.downloads` ~86 ГиБ, `navsim_logs` ~13 ГиБ, `sensor_blobs` ~5,3 ГиБ. Крупный объём архивного cache теперь подтверждён; пути всех 19 новых файлов пока не перечислены.

Архивы не являются прямыми входами уже подготовленного набора: штатный loader читает извлечённые изображения и scene logs. Но archives могут содержать ещё не извлечённые кадры для будущего расширения. Поэтому вариант «оставить `.downloads` на Astra» экономит место, но не равнозначен переносу абсолютно всего доступного материала и требует решения пользователя. Полностью независимый перенос всех архивов требует достаточной квоты; малый остаток до hard limit не является рабочим запасом.

## Подготовленные команды

**Пока не выполнять `copy`: сначала подтверждённое удаление ниже, повторная квота и dry-run рабочего набора v2.** `plan` безопасно печатает будущие команды без подключения и записи. `dry-run` создаёт только служебные marker/control/logs, а не копию данных. Скрипт v2 должен включать согласованное исключение `.downloads` в source marker и применять его одинаково в dry-run/copy/verify; старый marker v1 полного переноса не принимается автоматически.

### Подтверждённое удаление старых копий — login МГУ270, Bash

После явного подтверждения точного списка пользователь разрешил удалить четыре каталога **без отдельного резервирования**. Это необратимое удаление на МГУ270; полнота восстановления старых копий из Astra не доказана. Выполнять только когда старые DriveSuprim/Drex jobs больше не используют эти каталоги. Скрипт не останавливает jobs и не трогает ни Astra, ни models/runs/venv, ни весь `drex_runtime`.

```bash
(
set -Eeuo pipefail
trap 'rc=$?; echo "ОШИБКА: строка $LINENO, код $rc" >&2' ERR
test "$(id -un)" = pr0201
for c in realpath mountpoint rm lfs; do command -v "$c" >/dev/null; done

base=/scratch/pr0201/drex_runtime/data
test -d "$base"
test "$(realpath -e -- "$base")" = "$base"
targets=(
  "$base/navsim_train_v1"
  "$base/astra_trainval_raw_v1"
  "$base/astra_trainval_inventory_v1"
  "$base/drivemem_spatial_dac_v1"
)

# Validate all four paths BEFORE deleting any of them.
for p in "${targets[@]}"; do
  if [[ -L "$p" ]]; then echo "ОТКАЗ: symlink $p" >&2; exit 1; fi
  if [[ -e "$p" ]]; then
    test -d "$p"
    test "$(realpath -e -- "$p")" = "$p"
    if mountpoint -q -- "$p"; then
      echo "ОТКАЗ: отдельный mount $p" >&2
      exit 1
    fi
  fi
done

for p in "${targets[@]}"; do
  if [[ -d "$p" ]]; then
    printf 'Удаление: %s\n' "$p"
    rm --one-file-system -rf -- "$p"
  else
    printf 'Уже отсутствует: %s\n' "$p"
  fi
done
for p in "${targets[@]}"; do
  if [[ -e "$p" || -L "$p" ]]; then
    echo "ОШИБКА: остался $p" >&2
    exit 1
  fi
done
echo '=== Четыре подтверждённых каталога отсутствуют. Квота после удаления ==='
lfs quota -u pr0201 /scratch
)
```

Источник истины о свободной квоте — новый вывод после удаления, не арифметическое обещание возврата ровно 53 ГиБ. Предварительно ожидается около 304 ГиБ до soft limit против рабочего набора ~267 ГиБ; размещение на Lustre, временные файлы и целевое окружение требуют запаса. Если весь согласованный набор не помещается, остановиться и изменить план, а не переносить случайную часть «сколько влезет».

### Получить код и показать план — login МГУ270, Bash

```bash
(
set -euo pipefail
repo="$HOME/drivesuprim"
git -C "$repo" fetch origin \
  refs/heads/DriveMemDyn:refs/remotes/origin/DriveMemDyn
rev="$(git -C "$repo" rev-parse refs/remotes/origin/DriveMemDyn)"
code="$HOME/.worktrees/DriveMemDyn-${rev:0:12}"
if [[ ! -e "$code" ]]; then
  mkdir -p "$HOME/.worktrees"
  git -C "$repo" worktree add --detach "$code" "$rev"
fi
test "$(git -C "$code" rev-parse HEAD)" = "$rev"
test -z "$(git -C "$code" status --porcelain)"
bash "$code/scripts/drivememdyn/transfer_from_astra.sh" plan
)
```

### Dry-run — только после выбора назначения

Пример для нового отдельного корня по умолчанию. Не заменять им прежнюю копию вслепую.

```bash
(
set -euo pipefail
rev="$(git -C "$HOME/drivesuprim" rev-parse refs/remotes/origin/DriveMemDyn)"
code="$HOME/.worktrees/DriveMemDyn-${rev:0:12}"
test "$(git -C "$code" rev-parse HEAD)" = "$rev"
bash "$code/scripts/drivememdyn/transfer_from_astra.sh" dry-run
)
```

### Копирование — отдельное явное действие

Только после проверки dry-run, достаточности квоты и принятого решения об очистке прежних копий. Выполнять на login МГУ270, если правила кластера разрешают длительные передачи оттуда; иначе использовать предназначенный кластером transfer-узел. Приведённый ниже `copy` — foreground-вариант: терминал не закрывать; пароль Astra вводится интерактивно для каждого подключения. Для фонового варианта используйте `transfer_detached.sh start` из обновлённого worktree. Не запускать его параллельно с уже работающим foreground copy.

После прерывания можно продолжить проверенное partial state, не меняя destination. При сообщении о lock сначала проверить, не остался ли активный процесс прежней передачи; lock не снимать вслепую. Проверка checksum остаётся отдельной стадией, независимо от способа запуска.

Для фонового режима требуется одно интерактивное SSH-соединение с Astra, созданное до подтверждения запуска; оба rsync используют его через приватный control socket на том же login-хосте. Пароль не записывается в файлы, переменные или аргументы команд. Если соединение утрачено, фоновые подключения не должны запрашивать пароль или бесконечно переподключаться: job завершается ошибкой с сохранением partial state. После обычного закрытия SSH-терминала фоновой процесс продолжает работу, но это не защищает от перезагрузки узла, исчерпания квоты или кластерной политики принудительной очистки login jobs. Не запускать вторую передачу при активном lock первой.

Фоновый запуск (переменная `code` указывает на новый проверенный worktree):

```bash
bash "$code/scripts/drivememdyn/transfer_detached.sh" start
```

Закрывать терминал только после сообщения `STARTED`. Launcher напечатает точную status-команду и пути stdout/stderr. Позже на том же login-хосте:

```bash
bash "$code/scripts/drivememdyn/transfer_detached.sh" status
```

`state=succeeded` и `exit_code=0` означают только завершение copy, не checksum verify. Ненулевой код status означает ошибку или неподтверждённое состояние; не снимать lock вслепую. На другом login-хосте наличие процесса может быть неподтверждённым. Реальные OpenSSH/logout-политики МГУ270 пока не проверены; локальные stub-регрессии проверяют технический протокол, не поведение кластера.

```bash
(
set -euo pipefail
rev="$(git -C "$HOME/drivesuprim" rev-parse refs/remotes/origin/DriveMemDyn)"
code="$HOME/.worktrees/DriveMemDyn-${rev:0:12}"
test "$(git -C "$code" rev-parse HEAD)" = "$rev"
bash "$code/scripts/drivememdyn/transfer_from_astra.sh" copy
)
```

### Финальная сверка — после прекращения записи в источник

При необходимости сначала повторить `copy` после прекращения записи для последней дельты. `SOURCE_QUIESCENT=1` — явное подтверждение пользователя, а не команда остановки jobs.

```bash
(
set -euo pipefail
rev="$(git -C "$HOME/drivesuprim" rev-parse refs/remotes/origin/DriveMemDyn)"
code="$HOME/.worktrees/DriveMemDyn-${rev:0:12}"
test "$(git -C "$code" rev-parse HEAD)" = "$rev"
SOURCE_QUIESCENT=1 bash "$code/scripts/drivememdyn/transfer_from_astra.sh" verify
)
```

В `verify` флаг `--delete` используется **только с `--dry-run`**, чтобы обнаружить лишние файлы назначения; удаления не выполняются. `COPY ... succeeded` не заменяет `VERIFY PASS`, а `VERIFY PASS` не подтверждает работоспособность целевого окружения. Все стадии сохраняют отдельные логи в `<destination>/.transfer-control/logs/`; copy показывает общий live progress, dry-run/verify — лишь короткий конец вывода.

## Границы и безопасность

- Используется отдельный корень `drivememdyn`, не существующий `drex_runtime`. Исходные данные на Astra остаются на месте.
- Первый этап — проверка плана; второй — явное возобновляемое копирование; третий — отдельная полная сверка. Ненулевой код `rsync`, включая исчезнувшие исходные файлы, не трактуется как успех.
- Уже начатый перенос можно продолжать только в каталог с тем же подтверждённым источником. Чужой непустой каталог назначения не перезаписывать.
- Не следовать автоматически за внешними symlinks и не подменять их содержимое. После переноса абсолютные, сломанные или выходящие за корень назначения ссылки требуют разбора до признания пакета самодостаточным.
- На Astra есть активный GPU-процесс неизвестного назначения. Если он пишет в `exp_v2`, первичное копирование не является согласованным снимком. Перед финальным проходом и проверкой нужно дождаться окончания записи либо согласовать её приостановку с владельцем. Скрипты не останавливают процессы и не создают файловый snapshot.
- Полная checksum-сверка читает все файлы с обеих сторон и может занять существенное время. Успех означает совпадение проверенных данных в окне сверки, не доказательство отсутствия последующих изменений источника.

## Что перенос данных ещё не решает

Код DriveMemDyn доставляется через Git в отдельный checkout/worktree; старый checkout Drex не переключается. Новый вычислительный протокол и архитектура не вводятся этим переносом.

Окружение не лежит в `dataset`/`exp_v2`. На Astra зафиксированы:

- image ref: `drivesuprim:cu118`;
- image ID: `sha256:7d4b20c2299de2574c750010128d598b8228b33218b87c04defa760232e05975`;
- действующий Python ранее наблюдался в `/opt/conda/envs/drivesuprim`.

На МГУ270 найден только бинарник `docker`; доступность daemon, права пользователя, GPU runtime и поддержка Docker на Slurm compute-узле пока **не проверены**. Apptainer/Singularity в присланном `command -v` не найдены. Не экспортировать и не загружать многогигабайтный образ вслепую. Сначала проверить доступный способ запуска и изменения writable layer контейнера: исходный image не обязательно включает установленные позднее пакеты.

Перенос считается готовым для расчётов только после проверки файлов, разрешения путей/ссылок и отдельного малого NAVSIM v2 smoke в разрешённой compute-аллокации МГУ270. Существующий Drex venv не объявляется подходящим окружением полного scorer. Повторять старое обучение или разметку ради миграции не требуется.

## Проверки скрипта

Bash-синтаксис проверен. Локальная синтетическая регрессия со stub `rsync` прошла: guard/resume/marker, ошибки rsync 23/24 и записи лога, различия и лишние файлы, контроль symlinks, ограниченный консольный вывод с полными логами. Реальная передача, серверные версии утилит и квота этими тестами не проверены. Владельцы/группы файлов не переносятся как привилегированная операция; ACL/xattrs и hardlinks между двумя отдельными корнями не гарантируются.

Версия рабочего набора v2 отдельно проверена: исключение применяется только к exp_v2, одинаково во всех режимах; marker старого полного переноса и несовпадающий filter отвергаются; audit не проходит внутрь намеренно исключённого `.downloads` и не объявляет его проверенным. Архивы на Astra не изменяются.
