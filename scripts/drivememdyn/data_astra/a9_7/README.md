# A9.7 — проверка и описательный offline-индекс банка

Только новый подкаталог; непосредственный родительский `*.py` не расширяется.
Нет inference, scoring, загрузки pickle, сети, изменения старых результатов
или разрешения query. Используется стандартная библиотека и прежние дисковые
валидаторы. Это **описание фиксированного банка, не эффект памяти**.

## Приёмка и происхождение

- Полный pinned пакет A9.3/A8 проверяется прежним `a9_replay.package_context`.
  Перед чтением payload индекс проверяется на отсутствие query-путей.
- A9.5: путь и SHA из `a9_bulk.PILOT/PILOT_SHA`, прежний `verify_all`,
  исходный manifest из Git tree `46d152bec3ce90cbc491f04bcf9c131710233258`.
  Recovery adapter реконструируется с revision из аутентифицированного маркера.
- A9.6: `/scratch/pr0201/drivememdyn/runtime/a9-bulk-bank.pE7ITAXw`;
  `verified.json` SHA256
  `dcc4deab22f43b7d98b91178bd606fbbb86194426e1a126fbfc77b0ca4f39923`;
  `control.json` SHA256
  `4fd9786f872dcc8e718200c4362ded885e972d8d889d10893ec85959366dddf7`.
  Manifest/adapter реконструируются для **исторического**
  `fcd96db1c88c7b3da7b07e66c08da9f868b75950`, не текущего HEAD:
  полный исторический immediate Python helper set и три bulk shell launcher
  проверяются через `git ls-tree/show`. Текущие родительские helpers/launchers
  должны иметь те же байты. Никакого monkeypatch исторического кода.
- Проверяются все accepted marker/artifact/cache/call/adapter SHA и прежняя
  семантика ID, порядка 514 calls, safety и численной повторяемости.
  Проверяются source/vocabulary/maps pins. Перед публикацией все источники
  индекса повторно хешируются.
- Exact assignment: 4 A8 + 12 A9.5 + 1164 A9.6 = **1180**; **302080**
  уникальных `(token, absolute ID)`; **606520 логических** вызовов.
  Это не число фактических вызовов с неудачными попытками/retries.
  Проверяется конкретная принадлежность **14 legacy / 1166 fixed**.
- Старые источники не меняются, даже lock-файлы не создаются. Требуется
  отсутствие активных писателей и неизменность источников на время проверки.
  Повторные SHA-проверки — не защита от злонамеренного same-UID/ABA writer.

## Запуск (выполняет пользователь отдельно)

Нужны чистая доставка исходников A9.7, Git objects обеих исторических ревизий,
Python 3.9 env и прежние данные на МГУ270. Текущий HEAD может содержать A9.7;
историческая identity банка от этого не меняется. Локально эти файлы оставлены
**без commit** по handoff; dirty checkout launcher отклонит.

Из корня доставленного clean checkout после проверки очереди/quota/inodes:

```bash
sbatch --export=ALL scripts/drivememdyn/data_astra/a9_7/run_a9_7.sbatch
```

Launcher запрашивает 1 узел/1 task/**1 CPU**, без GPU и закрепления узла,
все thread limits = 1. Python запускается прямо в batch-задании. Бюджет 8 GiB/2 часа —
не измеренная гарантия. Читаются и хешируются крупные данные; I/O может
доминировать. Не запускать одновременно с изменением исходных runs.
`RUN_DIR` в Slurm log — новый `mktemp` каталог mode 0700:
`/scratch/pr0201/drivememdyn/runtime/a9-consolidated-XXXXXXXX`.

Выход:

- `index.json`: отсортированные tokens, 256 absolute IDs, source/protocol,
  ссылки на исходные artifacts и SHA; общий inventory источников, без копий
  trajectories, фотографий, logs или caches.
- `report.json`: по всему банку, картам, командам, map×command и отдельно
  legacy/fixed; baseline/oracle/safe oracle (mean/median/max), оба regret
  и `R-R_safe` в п.п.; числа/доли **строго** `>0, >5, >10, >20`, нули.
  `max_repeat_delta` включает forward/reverse и standalone baseline/repeat,
  в исходных единицах метрик `[0,1]`.
- `summary.txt`: та же компактная сводка, также печатается в log.
- `execution.json`: команда, текущая/историческая revision, Python/platform,
  host/job/allocation/thread limits, отсутствие sampling/inference/scoring.
- `verified.json`: атомарная no-replace публикация после повторной дисковой
  проверки всех sources и выходных файлов. Содержит их SHA и итоговые counts;
  везде `query_authorized=false`. SHA маркера печатается в log.
- При отказе нет успешного acceptance; `failure.json` и частичные файлы
  сохраняются. Не ремонтировать старые данные; новый запуск — новый каталог.
  Повторная публикация в занятый каталог запрещена.

Общий отчёт **смешивает два исторических TTC-протокола** (14/1166), поэтому
не является гармонизированным benchmark. Protocol slices сохранены явно.
Нет статистических тестов эффекта, доверительных интервалов, переоценки
teacher, выбора по score, изменений split или новых научных утверждений.

## Локальные проверки

```bash
python -B -m unittest discover -s scripts/drivememdyn/data_astra/a9_7 -p test_consolidate.py -v
bash -n scripts/drivememdyn/data_astra/a9_7/run_a9_7.sbatch
git diff --check
```

Синтетические проверки: полный normal `run()` → index/report/marker для
1180/302080/606520; реальная сохранённая 514-call transaction → прежний disk
validator → full-size fixture publication; повреждения SHA/provenance/calls,
дубли tokens/IDs, неверная protocol attribution, строгие пороги, no-replace,
исторические Git helpers/launchers, CPU/GPU guards, AST Python 3.9.
Fixture collector не подменяет production validators: это явный аргумент
`run`, не monkeypatch. Production `collect()` с настоящими данными не
вызывался локально.

Локальная синтетика — только инженерное свидетельство. Реальные bank SHA,
Slurm allocation, Python 3.9 runtime, Lustre durability/permissions и
полнота реального банка принимаются только отдельным запуском на МГУ270.

### Наблюдавшаяся локальная приёмка

База/HEAD `fcd96db1c88c7b3da7b07e66c08da9f868b75950`,
`DriveMemDyn-DataAstra`; index и tracked diff пусты, только четыре новых
untracked файла `a9_7/`. Commit/push/сеть/кластер не использовались.

- Указанный suite A9.7: Windows Python 3.13 — **9 tests OK**, 13.888 с;
  локальный WSL Python 3.12.3 — **9 tests OK**, 50.285 с.
- WSL потребовал только process-local исправления Git path mapping:
  `.git` этого Windows worktree ссылается на `D:/...`; первый Linux прогон
  отказал на historical Git test, остальные тесты прошли. Повтор выполнен
  командой ниже, без изменения Git config или worktree metadata:

  ```bash
  GIT_DIR=/mnt/d/DriveSuprim_mpailab/.git/worktrees/data-astra GIT_WORK_TREE="$PWD" python3 -B -m unittest discover -s scripts/drivememdyn/data_astra/a9_7 -p test_consolidate.py -v
  ```

- Родительский regression:
  `python -B -m unittest discover -s scripts/drivememdyn/data_astra -p test_a9_bulk.py -v`
  — **10 tests OK, skipped=2**, 3.779 с; skips — прежние fork/flock tests Windows.
- `bash -n scripts/drivememdyn/data_astra/a9_7/run_a9_7.sbatch` — exit 0.
  AST `feature_version=(3,9)` входит в прошедший suite.
- `git diff --check` — exit 0; index не менялся.

Это не исполнение под Python 3.9 и не проверка реальных данных.
