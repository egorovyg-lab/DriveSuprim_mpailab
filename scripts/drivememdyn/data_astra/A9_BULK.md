# A9.6 — остаток банка: 1164 новых эпизода

Инженерный этап, **не** оценка EPDMS/эффекта памяти и не разрешение query.
Полный банк/ссылки на A8 и A9.5 консолидируются отдельно в A9.7.
Старые реализации, результаты и pins не меняются. Никаких автоматических
submit/transfer/очистки/публикации нет.

## Контракт и разделение доступа

- До inference: точное непересекающееся разбиение разрешённых **1180 ID** на
  4 A8 + 12 принятых A9.5 + **1164 новых**, отсортированных по token.
  Никакого выбора по score, резервов или замены отказавшего эпизода.
  Итог A9.6: **297984 уникальные пары**, **598296 scorer calls**, без retries.
- `a9_bulk.py prepare` — отдельная CPU-проверка прежнего пилота:
  `/scratch/pr0201/drivememdyn/runtime/a9-pilot-bank.wnRW5Ge4`,
  SHA256 `verified.json`
  `d8b366d0f4310e32de8e291f5e8526467430ee1ee7376983d0ba4e9916a32012`.
  Повторно проверяет 24 accepted-маркера и их содержимое, 10 legacy/2 fixed,
  исходный manifest и effective protocol. При воспроизведении identity берётся
  **набор Python helpers из исторического Git tree**, а не сегодняшний
  `*.py`, расширенный A9.6. Нужен доступный Git object исходной ревизии
  `46d152bec3ce90cbc491f04bcf9c131710233258`.
  Читает прежние score только в этом CPU preflight; в новый `control.json`
  пишет исключительно ID и контрольные SHA/идентификаторы, не метрики.
- GPU проверяет causal assignment, контрольные ID и SHA прежнего manifest;
  не открывает старые score/verified summaries, offline logs или caches.
  Только current causal image/status идут в неизменный A9.5 inference path:
  `[1,3,512,2048]`/`[1,8]`, teacher FP32, batch1, seed42, eval/no_grad,
  TF32/benchmark off, одна Slurm-visible A100, одна загрузка teacher.
  Неизменные checkpoint/vocabulary/runtime pins проверяются прежними helpers.
  GPU gate отклоняет не-A100 и несколько видимых GPU; нет physical override.
- Manifest детерминирован для данной чистой ревизии/контроля/входов:
  episodes/photos, Python helpers, новые shell launchers, control SHA,
  package/raw/effective protocol, модель и настройки. Нет времени/случайности.
  Фиксируется до первого forward. Другой manifest блокирует resume.
- Отдельный CPU Slurm job: **строго 1 узел, 1 task, без GPU**,
  64 процесса по умолчанию, жёсткий максимум 64, резерв 32.
  Динамическая очередь отдаёт следующий эпизод освободившемуся worker;
  нет статических partition/array/nested pool. Все thread limits = 1.
  Имена compute-узлов не закрепляются.
- Coordinator проверяет пакет целиком до fork и после завершения workers;
  окружение/source/maps сверяются до и после. Сначала семантически проверяются
  **все** существующие accepted results, только затем разрешается новая работа.
  CPU coordinator не импортирует NumPy/Torch до fork; отдельный GPU job уже
  завершён. Read-only metadata наследуется COW. Workers не хешируют весь пакет
  и карты заново; source import checks остаются прежними. Собственный log SHA
  проверяется непосредственно перед pickle для каждого эпизода.
- У worker свои tmp/cache/logs и новый transaction/cache на попытку.
  Старт процессов разнесён на 0.25 с. Semaphore ограничивает четырьмя
  одновременно читаемые raw logs/строящиеся caches; после build слот
  освобождается, **scoring не сериализован**. Это ограничение I/O/RAM, не
  изменение численного протокола. Максимум один активный эпизод на worker.
- Scoring полностью прежний: pristine bytes/новые scorer и simulator на
  каждую пробу, baseline → 256 forward → 256 reverse → baseline_repeat =
  **514**. Девять finite `[0,1]` метрик, abs=1e-8/rtol=0, safety atol=0,
  оба regret, ID/order/call/cache/provenance checks.
  Используется исправленный TTC из A9.5:
  `stopped_speed_threshold=float("5e-03") == 0.005`,
  effective protocol
  `e233ef12c3eed637b7d963d4f5650c11e4b3b475321a5bc1432a50db994801e7`.
  Каждый новый score сохраняет проверяемый `scoring_adapter.json`.

## Команды запуска пользователем

Нужны чистая доставка **одной неизменной ревизии** (`DriveMemDyn-DataAstra`
или detached), рабочий Python 3.9 env, пакет A9.3/карты/веса, сохранённый
принятый A9.5 и его Git history. Изменённый checkout отклоняется.
Этот комплект не делает commit, не доставляет исходники и не отправляет jobs.

Сначала в корне checkout на login (только повторное чтение прежних результатов,
без модели/scorer, никакой новой разметки):

```bash
squeue -u pr0201
lfs quota -u pr0201 /scratch
umask 077
export A9_BULK_CONTROL=/scratch/pr0201/drivememdyn/runtime/a9-bulk-control.json
/scratch/pr0201/drivememdyn/runtime/envs/drivesuprim39/bin/python -B scripts/drivememdyn/data_astra/a9_bulk.py prepare "$A9_BULK_CONTROL"
```

Сохранить `CONTROL_SHA256`. Затем, после проверки очереди/quota/inodes:

```bash
sbatch --export=ALL scripts/drivememdyn/data_astra/run_a9_bulk.sbatch
```

Дождаться успешного GPU job: `A9.6 INFERENCE PASS`, 1164 accepted infer.
Взять **ровно RUN_DIR из его журнала**, не выбирать «последний» каталог.
Лишь после окончания GPU allocation отправить CPU job:

```bash
read -r -p 'GPU RUN_DIR: ' A9_BULK_RUN
export A9_BULK_RUN
sbatch --export=ALL scripts/drivememdyn/data_astra/run_a9_bulk_cpu.sbatch
```

Резерв при неподходящих доступных CPU/RAM ресурсах — 32 процесса (не запускать
одновременно с прежним job):

```bash
sbatch --cpus-per-task=32 --mem=64G --export=ALL scripts/drivememdyn/data_astra/run_a9_bulk_cpu.sbatch
```

По умолчанию CPU запрашивает 96 GiB/6 часов, GPU 16 GiB/2 часа. Это бюджеты,
**не измеренные пики/гарантия времени**. 64-процессная память реального NAVSIM
локально не измерялась; наблюдать MaxRSS/cgroup, quota/inodes и Slurm status.
При OOM/timeout — STOP и сохранить свидетельства; 32-процессный resume допустим,
не меняет математический протокол. Launcher требует ≥16 GiB до soft quota:
это только защитный минимум, не резервирование и не верхняя оценка выхода.
При нехватке не чистить прежние/частичные результаты автоматически.

Независимая финальная проверка чтением с диска (без inference/scorer):

```bash
A9_BULK_PHASE=verify sbatch --export=ALL scripts/drivememdyn/data_astra/run_a9_bulk_cpu.sbatch
```

## Resume, отказы и артефакты

Повторить соответствующий launcher с тем же `A9_BULK_RUN` и ревизией;
для GPU resume `A9_BULK_CONTROL` уже не нужен. CPU workers могут быть 64 или 32.
Нет автоматической dependency-chain и нет пересчёта A8/A9.5.

Переиспользуется атомарный протокол A9.5: `attempts/STAGE/TOKEN/UUID`,
fsync bytes/directories → no-replace hardlink
`accepted/{infer,score}/TOKEN.json`. Маркер связан с SHA **нового** manifest;
schema транзакционного конверта остаётся прежней, schema run — A9.6.
Только accepted marker означает успех. Partial attempts остаются
свидетельствами, scoring возобновляется с начала 514 проб данного эпизода,
не с середины. Принятое не перезаписывается и не пересчитывается.

Global launcher/run locks и 64 worker locks блокируют конкурирующих писателей.
TERM/INT приводит к terminate/reap всех children. При SIGKILL coordinator
оставшиеся workers сохраняют inherited run lock и собственные locks:
дождаться Slurm cleanup/их завершения, не удалять locks. При аварийном выходе
worker coordinator прекращает job, сохраняет частичные данные и provenance.
Нельзя считать частично выполненный queue успехом.

Повреждение accepted bytes/cache/calls/adapter, чужие/лишние token,
изменение manifest/source/maps/package, неверные count/order/ID,
несовпадение повторов — STOP без ремонта/замены принятых результатов.
Если первая запись control/manifest прервана, оставить каталог свидетельством
и создать новый. Невостребованные pending-файлы не считаются принятыми.

`verified.json` публикуется только после полной дисковой семантической проверки
1164 результатов; после публикации весь отчёт снова воспроизводится с диска.
Содержит 1164/297984/598296, SHA manifest и 2328 accepted markers, summaries,
допуски/safety, effective adapter, `query_authorized=false`.
`cpu_completion.json` содержит wall успешной попытки до final report,
число workers, worker runs/известные ошибки и SHA invocation provenance.
`invocations/` — command, host/job/Python/platform, exit/error, wall и RSS.
`episode.json` — времена build/roundtrip/score и RSS worker. `model_id` —
SHA собственного inference.json с timing, не переносимая identity весов.
GPU timing/peak memory сохраняются неизменным exporter.
CPU stdout сообщает каждый принятый token, прогресс, episode time и wall.
Времена предыдущих попыток не суммируются с успешным wall; фактических
проб с retries может быть больше 598296. Сохранять также Slurm/launcher logs:
SIGKILL может не оставить invocation.json.

## Локальная приёмка

```bash
python -B -m unittest discover -s scripts/drivememdyn/data_astra -p test_a9_bulk.py -v
bash -n scripts/drivememdyn/data_astra/a9_bulk_launch.sh scripts/drivememdyn/data_astra/run_a9_bulk.sbatch scripts/drivememdyn/data_astra/run_a9_bulk_cpu.sbatch
```

POSIX integration запускать на локальном Linux: реальные fork/flock/queue,
два процесса на четырёх эпизодах, normal entry `score → resume → verify`
с неизменным verified SHA, сбой worker/partial attempt/resume без дублей,
повреждения и лишние записи. Также exact 1180 partition, исключения/дубли,
исторический helper glob, подготовка ID-only control, causal context без
чтения offline/метрик, новый adapter и AST Python 3.9.
Windows пропускает реальные fork-тесты; RSS synthetic stub=0 не замер памяти.
Реальные CUDA/NAVSIM, Slurm, Python 3.9 runtime, Lustre hardlink/flock/fsync,
память/throughput 64 workers и реальное разбиение данных здесь не проверены.
При отказе FS guarantees — STOP, не подменять overwrite/ослабленной проверкой.
Предполагаются неизменные source/data и отсутствие злонамеренного same-UID;
это не защитный sandbox.

### Наблюдавшиеся проверки, 17.12.2026

База `da793c0642560d2695e81bd6e7fe4aa22007e080`, ветка
`DriveMemDyn-DataAstra`. Восемь новых незакоммиченных файлов только в этом
каталоге; tracked diff и index пусты. Ни commit/push, ни кластер не использовались.

- Полная Windows-регрессия:
  `python -B -m unittest discover -s scripts/drivememdyn/data_astra -p 'test_*.py'`
  — **105 tests, OK, skipped=4**, 232.718 с (до добавления последнего guard-теста).
- Финальный A9.6 suite с новым guard-тестом:
  `python -B -m unittest discover -s scripts/drivememdyn/data_astra -p test_a9_bulk.py -v`
  — Windows **10 tests, OK, skipped=2**, 3.126 с;
  локальный WSL/Linux с `python3` — **10 tests, OK**, 6.248 с.
  Windows skips — два настоящих fork/flock integration tests.
- Последний Linux normal-entry fixture: 4/1024/2056,
  один SHA `7ff6e335a49332cee9c54ded2a53af8d392280e1a74dba62ac28cc05f4b57547`
  через score/resume/verify. Это SHA синтетической фикстуры, не реального банка.
  Отдельный injected failure после 16 проб оставляет partial calls; resume
  создаёт новые attempts и ровно по одному accepted marker на token.
- AST `feature_version=(3,9)` — PASS в suite; `bash -n` трёх новых shell-файлов
  — exit 0. `git diff --check` — exit 0; Git object прежнего pilot revision
  доступен локально (`git ls-tree`/`git show`).

Все эти проверки — локальное инженерное свидетельство, не запуск A9.6 на данных.
