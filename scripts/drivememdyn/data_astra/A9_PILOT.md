# A9.5 — ограниченный пилот 12 ячеек на МГУ270

Только инженерная проверка формирования банка. **Не массовая разметка**, не
измерение эффекта памяти/EPDMS. Четыре A8 уже приняты CPU/GPU и не пересчитываются.
Задания отправляет пользователь; этот комплект не отправляет задания, не
переносит данные и ничего не публикует.

## Контракт

- Вход: принятый пакет A9.3 с прежними закреплёнными index/marker SHA, 1176 pending
  из разрешённых 1180. По одной позиции в каждой из 12 ячеек карта×команда.
  Выбор детерминированный: минимальные `(index−10, token)` в ячейке.
  **Истинного last_index нет в causal-проекции**, поэтому конец лога не
  угадывается по максимальному доступному кадру. Предпочитается известная
  начальная граница. Никаких score при отборе, замен отказов или резервов.
- `manifest.json` фиксируется атомарно **до первого inference**: выбранные
  эпизоды, правило, фото SHA, revision, helper SHA, checkpoint/teacher vocab,
  исходный package/protocol. Изменение любого из них блокирует resume.
- GPU: одна Slurm-visible A100, логический cuda:0 без физического override,
  FP32 batch1 seed42, TF32/benchmark off, eval/no_grad. Один teacher на серию.
  Только `inputs/` подаются модели; `control/` служит лишь назначению.
  Прежние pinned A8 request/environment читаются как provenance без метрик.
  Ни offline pickle, ни scoring/экспорты A8 не открываются GPU-фазой.
  Прежний `replay.observation` собирает **current** image `[1,3,512,2048]` и
  status `[1,8]`. Принятый ранее A9.4 GPU parity не пересчитывается.
- Отдельный CPU Slurm job **без GPU**: 4 независимых OS-процесса, 3 эпизода
  каждому, все thread limits=1, без вложенного pool. Координатор проверяет
  полный пакет до workers и перед финальной приёмкой. Каждый worker заново
  сверяет control/protocol, source, карты, окружение и собственный log SHA
  непосредственно **до pickle**; не хеширует чужие 6.6 ГБ четыре раза.
- Прежние `cache_smoke.build_one/probe`: новый Scene/cache и roundtrip,
  pristine bytes/новые scorer и simulator на каждый вызов. На эпизод
  baseline → 256 forward → 256 reverse → baseline_repeat = **514**.
  Девять метрик, finite `[0,1]`, abs=1e-8/rtol=0; safety atol=0; оба regret.
  A8 contract/scorer/model не изменены. Локальный адаптер заменяет только
  token на временной копии для старой allowlist четырёх A8, после собственной
  строгой проверки pending-token; численные проверки вызываются прежние.

## Запуск (только после отдельного решения пользователя)

Потребуются чистая доставка исходников **одной неизменной ревизии** в
`DriveMemDyn-DataAstra` или detached checkout, уже работающий Python 3.9 env,
карты/веса и завершённый A9.4. Изменённый checkout намеренно отклоняется.
Данный исполнитель не делает commit, передачу файлов или запуск.

В корне выделенного checkout на login сначала проверить доступную очередь,
quota/inode и отсутствие другого владельца. Нет привязки к узлу; A100
проверяется внутри allocation. При другой GPU — STOP, не fallback.
CPU job запрашивает 16 ГБ на четыре процесса; это бюджет, не измеренный peak.
Launcher требует ≥2 ГиБ до soft quota, но это не резервирование и не гарантия
достаточности; оставлять запас для прерванных попыток, ничего не очищать.

```bash
squeue -u pr0201
lfs quota -u pr0201 /scratch
sbatch scripts/drivememdyn/data_astra/run_a9_pilot.sbatch
```

Дождаться успешного GPU job: `A9.5 INFERENCE PASS`, 12 accepted infer,
`RUN_DIR=...` из его журнала. Только затем отдельный CPU job. Ввести **ровно**
путь из журнала (не искать «самый новый» каталог).

```bash
read -r -p 'GPU RUN_DIR: ' A9_PILOT_RUN
export A9_PILOT_RUN
sbatch --export=ALL scripts/drivememdyn/data_astra/run_a9_pilot_cpu.sbatch
```

После CPU PASS повторное независимое чтение с диска (без scorer/inference):

```bash
A9_PILOT_PHASE=verify sbatch --export=ALL scripts/drivememdyn/data_astra/run_a9_pilot_cpu.sbatch
```

Никакого автоматического afterok-chain. GPU allocation заканчивается до
CPU job. CPU launcher отклоняет job с GPU allocation даже при пустом
CUDA_VISIBLE_DEVICES.

## Прерывание / возобновление / отказы

Повторить нужный launcher с тем же экспортированным `A9_PILOT_RUN` и той же
ревизией. GPU resume тоже принимает этот путь:

```bash
sbatch --export=ALL scripts/drivememdyn/data_astra/run_a9_pilot.sbatch
```

- Только `accepted/{infer,score}/TOKEN.json` означает принятый эпизод.
  Сначала повторно проверяются manifest, все SHA и смысловое содержимое;
  повреждённое принятое не заменяется. `verified.json` — общий PASS.
- Каждая попытка пишет в `attempts/STAGE/TOKEN/UUID/`, включая собственный
  уникальный cache. Сначала полная запись/повторное чтение, затем атомарный
  no-replace hardlink маркера. После interruption частичная попытка остаётся
  свидетельством; новая попытка не использует её файлы. **Возобновление по
  эпизодам**, не с середины 514 вызовов. Принятые эпизоды не пересчитываются.
- Общие launcher/run locks и отдельные worker locks блокируют конкурирующих
  писателей, в том числе оставшийся worker после SIGKILL координатора.
  TERM/INT обрабатываются с остановкой/reap дочерних процессов. После
  SIGKILL дождаться остановки/завершения оставшихся workers; не снимать lock.
- Чужой manifest, лишний accepted token, symlink, изменённый cache/log/source,
  неверные ID, неполные/переставленные calls, повтор или несовпадение метрик —
  STOP без перезаписи. При сбое до фиксации manifest нет inference:
  оставить каталог свидетельством и создать новый, не «лечить» его удалением.
- Hardlink/flock/fsync на реальном Lustre не проверены локальной синтетикой.
  Их отказ — STOP, не ослаблять гарантии и не подменять rename/overwrite.
  Проверки предполагают неизменность источников на время работы, не являются
  sandbox против злонамеренного пользователя с тем же UID.

## Артефакты и приёмка

`verified.json`: **12 / 3072 уникальные (token, absolute_id) / 6168** принятых
scorer calls, оба regret, список safety/допуски, SHA manifest и всех accepted
markers. `model_id` каждого эпизода — SHA своего сохранённого inference.json
(как в A8 включает timing; это не переносимая идентичность весов).

`attempts/`: экспорт, inference GPU timing/memory/RSS/settings либо calls,
scores, episode, cache и owner. `invocations/`: command, job/host/Python,
exit/error, wall и peak RSS каждого worker и координатора, включая попытки.
`cpu_completion.json`: wall успешной CPU-попытки до финальных publication checks,
worker runs, известные ошибки, SHA их provenance. Полный wall, включая финальное
чтение/публикацию, — `elapsed_s` успешной `invocations/score-*.json`.
Resume не включает прошлые попытки в wall успешного job;
их времена сохранены отдельно. Ошибки SIGKILL могут не успеть записаться:
сохранять также Slurm status и launcher logs `runtime/a9-pilot-{gpu,cpu}-JOB.log`.
RSS — high-water процесса, не сумма одновременно живущих workers.
Общее время двух jobs с ожиданием очереди не выдаётся за CPU wall.

Успех проверяется с диска, не наличием файла или loop counters. Счётчики относятся
к принятым попыткам; фактическая затрата при retry больше 6168 и сохраняется
в частичных `calls.jsonl`. Никаких научных выводов/допуска query из этого PASS.

## Локальные проверки

```bash
python -B -m unittest discover -s scripts/drivememdyn/data_astra -p test_a9_pilot.py -v
bash -n scripts/drivememdyn/data_astra/a9_pilot_launch.sh scripts/drivememdyn/data_astra/run_a9_pilot.sbatch scripts/drivememdyn/data_astra/run_a9_pilot_cpu.sbatch
```

Синтетика: 12 ячеек, tie-break и запрет A8/дублей, отсутствие чтения offline при
подготовке inference; serial против 4 настоящих процессов (scores/calls/оба
regret), 12/3072/6168 через production disk validator; interruption/resume без
перезаписи принятого, повреждения/чужой manifest/лишние данные, допуски и
AST Python 3.9. POSIX flock/symlink test запускается дополнительно на локальном
Linux; Windows RSS в синтетике — stub=0, **не замер памяти**.
Не проверены реальные CUDA/NAVSIM, Slurm, Python 3.9 runtime и Lustre.

### Наблюдавшиеся проверки реализации, 16.12.2026

База `d8f34adeeb22d93e405ab66e7861b07e1ee66175`, ветка
`DriveMemDyn-DataAstra`; восемь новых незакоммиченных файлов только в этом
каталоге, index пуст. Старые model/scorer/contracts не изменялись.

- Windows Python 3.13.14:
  `python -B -m unittest discover -s scripts/drivememdyn/data_astra -p 'test_*.py'`
  — **93 tests, OK, skipped=2**, 81.793 с. Пропуски: POSIX flock и старый
  symlink-тест A9 pack на Windows.
- Локальный Linux/WSL Python 3.12.3:
  `python3 -B -m unittest discover -s scripts/drivememdyn/data_astra -p test_a9_pilot.py -v`
  — **11 tests, OK**, 17.742 с, в том числе реальный flock/symlink и четыре
  отдельных процесса. CPU normal entry `score → score-resume → verify` с
  внедрёнными синтетическими зависимостями сохранил один и тот же verified SHA.
- `bash -n` трёх новых launcher-файлов — exit 0.
- AST `feature_version=(3,9)` четырёх новых Python-файлов — PASS в тестах.
- `git diff --check` — exit 0; index по-прежнему пуст.

Это **не** результаты 12 реальных эпизодов МГУ270. Реальных запусков, сетевого
доступа к данным, commit/push и изменений `mighty-pixel` не было.
