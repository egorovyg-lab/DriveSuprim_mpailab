# DrexDrive: выбор манёвра при поперечном конфликте

**Стадия:** `drexdrive-cross-traffic/local-contract-v0`, локальный синтетический прототип, не эксперимент на NAVSIM. Ветка [`forecast55`](MAP_AXIS_COVERAGE.md#диагностика-первых-отказов-проекции-forecast55) остаётся на паузе. Исходные результаты — в [`RESEARCH_STATE.md`](RESEARCH_STATE.md). Работа только офлайн и в симуляции.

## Что проверяем

Первый тип сцен: другой автомобиль может занять ту же локальную зону, через которую один из наших манёвров предлагает проехать. Для будущего пилота правило отбора должно зависеть только от начальных наблюдений, допустимой карты и предложений, а не от записанного будущего или баллов. Привязка зоны к реальному NAVSIM пока не определена. В прототипе зона задаётся явно, траектории уже построены, а идентификаторы вариантов и объектов — локальные условные коды.

[`build_interaction_card`](cross_traffic.py#L142) принимает строго заданные поля: прямоугольная зона и габарит эго; для объектов — локальные ID и начальное состояние `state_t0` (поза центра, размеры и вектор скорости) или `null`; для вариантов — ID и 41 предложенная поза за 0–4 с с общей стартовой позой. Вход также задаёт исходный `baseline_id` и признак полноты наблюдений. Метры, радианы, шаг 0,1 с. Строгая схема блокирует неожиданные поля, но не доказывает происхождение значений внутри разрешённых.

Карточка `cross-traffic-v0` содержит один и тот же список вариантов для правила и будущего запроса Drex. Для каждого варианта — тики занятости зоны эго и каждым объектом, тики совместной занятости, признак неопределённости и смещение конечной точки как кинематический признак, **не** балл `ego_progress`. Объекты прогнозируются с постоянной скоростью и курсом из `t=0`. Синтетический контроль: `fast` делит зону с объектом на тиках 17–23; `delayed` проходит ту же зону на тиках 25–35 и выбирается правилом.

[`select_candidate`](cross_traffic.py#L225) работает на неизменённой карточке: исключает совместные тики и неизвестный трек; при неполном покрытии или если ни один вариант не проходит, возвращает `None`, без скрытого перехода к baseline. Среди оставшихся выбирает большее смещение конечной точки, при равенстве — меньший ASCII ID. Сортировка не зависит от порядка входных строк. Это прозрачный синтетический контроль: сравниваются прямоугольники по дискретным отсчётам, без временного запаса и проверки между отсчётами. Совместная занятость зоны не доказывает контакт, а её отсутствие — безопасность.

## Два независимых условия перед пилотом

| Проверка | Имеющееся доказательство | Что ещё нужно |
|---|---|---|
| Причинный вход и тип сцены | [Прямолинейный адаптер](navsim_straight.py#L121) читает начальные треки. Синтетика подтверждает форму карточки и различие между общей зоной и одновременным пребыванием в ней. | Собрать доступные к `t=0` наблюдения, проверить происхождение поз, прогнозов и карты, определить воспроизводимое выделение зоны и заморозить отбор по целым поездкам до чтения оценок. Не считать пропуск наблюдения свободным проездом. |
| Запас полезных альтернатив | Старый [опыт с ранжированием DriveSuprim](RESEARCH_STATE.md#журнал-результатов) и [его протокол](../../docs/drex_max_research_plan.md#вопрос-и-границы-первого-опыта) подтверждают наличие архивного сравнения кандидатов на TRAIN. Их общий резерв и результат не относятся автоматически к поперечным конфликтам. | Без нового скоринга проверить, можно ли связать отобранные сцены со штатной траекторией и уже оценёнными альтернативами: `scene/session`, точный ID и хеш поз, закреплённые кеш и скорер, raw PDM и NC/TTC/DAC для тех же траекторий. Новая траектория «уступить» не наследует балл старого кандидата. Если соответствие или полезные альтернативы не подтверждены — не запускать Drex. |

Гипотеза для будущего парного пилота: на заранее выбранном типе сцен выбор Drex Max v1 улучшает локальный raw PDM относительно правила **на тех же вариантах, карточках и проверках**. Штатный DriveSuprim — отдельный контроль исходного качества. Сообщать полный знаменатель, fallback/воздержания, прогресс и защищённые компоненты; не смешивать локальный raw PDM с PDMS/EPDMS. Новые поездки — отдельная стадия, сгруппированная по целым поездкам. Порог практической пользы, достаточное число поездок и бюджет реального пилота определяются до просмотра его исходов, после проверки доступности входов и оценок. Пока этот этап не разрешён.

## Локальная проверка и чекпойнт

Windows PowerShell, корень проекта:

```powershell
python -B -m unittest scripts.drex_drive.test_cross_traffic -v
```

Согласованный Git-preflight: выход `0`, индекс пуст, только существующие изменения вне трёх новых файлов. Владелец реализации `ses_dc41b6f3affeJbJ0acMeaZCHip` передал `cross_traffic.py` и `test_cross_traffic.py` с восемью успешными синтетическими тестами. Владелец приёмки отложил вычисление аннотаций типов (не меняет алгоритм), проверил записи о доступности данных и запустил команду выше на финальном коде в Windows: 8 тестов, 0,009 с, выход `0`. Python на Astra не проверялся. Кеши, реальные оценки, модель, Astra и holdout не открывались. Открытый gate — независимая локальная проверка стабильных файлов. Бюджет этапа — только указанный локальный тест до 120 с, без staging, коммита и новых запусков. Ворота по [`RESEARCH_WORKFLOW.md`, §§1–3, 8–9](../../docs/workflows/RESEARCH_WORKFLOW.md).

Локальная приёмка завершена. Независимое read-only ревью — `PASS` (`ses_dc414379cffevFDM07NIF41Y1V`, GPT-6.1 Terra / OpenAI; прежних рассуждений не видел, межпровайдерная независимость не заявлена). Повторный scoped status: выход `0`, индекс пуст, три новых файла задачи; прежние изменения пользователя сохранены. Следующий отдельный этап — подтвердить происхождение причинного входа и парную привязку существующих оценок к целевым сценам и траекториям. Интеграции с Drex и реального пилота нет.

## `drexdrive-cross-traffic/archive-readiness-v0`: проверка метаданных

Вопрос: можно ли связать строки оценок архива pool64 с точными ID сцен и кандидатов? Проверка полного закреплённого TRAIN-инвентаря (ожидание: 651 сцена, 32 поездки, 41 664 строки); без выборки, сравнения политик, дельт, оценивания неопределённости или seed модели. Это проверка наличия данных, не тест гипотезы пилота.

- [`cross_traffic_archive.py`](cross_traffic_archive.py) в Astra читает лишь фиксированные JSON. Связка из [`navsim_straight.py:204–220`](navsim_straight.py#L204-L220): закреплённые байты `artifacts/identity.json` → SHA `audit_request.json` → SHA `package_manifest.json`. Исторический `artifacts/report.json` должен сообщать `complete` и 41 664 успешных сверок; его наблюдённый SHA в новом отчёте не является независимым закреплением или подтверждением исторического скорера. С тем же архивным якорем сверяется закреплённый [`inventory.json`](map_axis_coverage.py#L114-L125): `token → session_id` обязан совпасть для каждой сцены, не только по общим числам. Ровно одна копия инвентаря стадируется из хоста в контейнер на той же Astra. Файлы, на которые указывают метаданные, не открываются.
- Единица подсчёта — строка `(scene token, candidate_local)`. Дубликат, чужая сцена, отсутствие идентичности/кандидатов у сцены, нарушение связки или лимита → `incomplete`. Отдельно для всех строк: `stored_vectors.complete/missing/invalid` по четырём столбцам `pdm_score`, `no_at_fault_collisions`, `time_to_collision_within_bound`, `drivable_area_compliance`. `complete` у вектора означает однозначное выравнивание названий с конечными числовыми значениями; отсутствие требуемого поля/значения — `missing`, несогласованная форма, повтор столбца или нечисловое/неконечное требуемое значение — `invalid`. Эти категории не содержат самих оценок и не означают, что альтернатива полезна или пригодна для карточки.
- Даже итоговый `status: complete` означает только успешную инвентаризацию; **`pilot_ready: false`**. `candidate_vocab` — указатель, не хеш точных оценённых поз и не доказательство системы координат или шкалы времени. Штатный `baseline_local` извлекался из [`real_data.load_inputs`](navsim_straight.py#L608-L615), не из проверяемой связки; его не угадываем. Манифест и ссылки на кеши не удостоверяют происхождение начальных наблюдений. Ни `bound_context`, ни `real_data.load_inputs`, ни кеши, pickle, vocab-массивы, изображения, модель, симулятор/скорер или holdout не используются. Карточка `cross_traffic` не получает архивных меток или будущих треков.

Чтобы закрыть ворота, владельцы источников должны отдельно подготовить согласованное локальное агрегатное подтверждение проверенной привязки исходного baseline ID и точных оценённых байтов поз к vocab, системе координат и временным отсчётам, а также происхождения, момента и причинной доступности наблюдений. Без выгрузки сырых данных. Затем отдельным этапом заморозить причинное семейство сцен по целым поездкам до просмотра дельт. Нынешний скан когорту не отбирает и пилот не допускает.

### Ручная доставка и одна попытка CPU

**Локальный Windows PowerShell, публикация пользователем после независимой приёмки и scoped commit родителя.** Вводится полный SHA из квитанции коммита, не предполагаемый SHA. Ветка и точный шестипутевой состав проверяются; без соответствия остановиться. Перед выполнением подтвердить, что ревью приняло содержимое этого коммита.

```powershell
& {
    Set-Location -LiteralPath 'D:\DriveSuprim_mpailab' -ErrorAction Stop
    $rev = Read-Host 'Полный SHA проверенного коммита cross-traffic'
    if ($rev -cnotmatch '^[0-9a-f]{40}$') { throw 'Нужен полный SHA' }
    $branch = git branch --show-current
    if ($LASTEXITCODE -ne 0 -or $branch -cne 'codex/drex-drive') { throw 'Другая ветка' }
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -cne $rev) { throw 'HEAD не совпадает с коммитом задачи' }
    $paths = @(git diff-tree --no-commit-id --name-only -r $rev)
    if ($LASTEXITCODE -ne 0) { throw 'Не получен состав коммита' }
    $expected = @('cross_traffic.py', 'test_cross_traffic.py', 'cross_traffic_archive.py',
                  'test_cross_traffic_archive.py', 'run_cross_traffic_archive.sh', 'CROSS_TRAFFIC_PILOT.md') |
        ForEach-Object { "scripts/drex_drive/$_" }
    if ($paths.Count -ne $expected.Count -or (Compare-Object $expected $paths -CaseSensitive)) { throw 'Неожиданный состав' }
    $pattern = '^(https://github\.com/|git@github\.com:|ssh://(git@)?(github\.com|ssh\.github\.com:443)/)egorovyg-lab/DriveSuprim_mpailab(\.git)?$'
    $fetch = @(git remote get-url --all origin)
    if ($LASTEXITCODE -ne 0 -or $fetch.Count -ne 1 -or $fetch[0] -cnotmatch $pattern) { throw 'Неожиданный fetch URL' }
    $push = @(git remote get-url --push --all origin)
    if ($LASTEXITCODE -ne 0 -or $push.Count -ne 1 -or $push[0] -cnotmatch $pattern) { throw 'Неожиданный push URL' }
    $base = git rev-parse "origin/codex/drex-drive"
    if ($LASTEXITCODE -ne 0) { throw 'Не определена база публикации' }
    $pending = @(git rev-list "$base..$rev")
    if ($LASTEXITCODE -ne 0 -or $pending.Count -ne 1 -or $pending[0] -cne $rev) { throw 'Неожиданный диапазон' }
    $remote = @(git ls-remote --exit-code origin refs/heads/codex/drex-drive)
    if ($LASTEXITCODE -ne 0 -or $remote.Count -ne 1 -or $remote[0] -cne "$base`trefs/heads/codex/drex-drive") { throw 'База origin изменилась' }
    git push origin "${rev}:refs/heads/codex/drex-drive"
    if ($LASTEXITCODE -ne 0) { throw 'Push не выполнен; Astra не синхронизировать' }
}
```

**Хост Astra, Bash: синхронизация пользователем после подтверждённой публикации.** Только fast-forward до введённого SHA; вычислений нет.

```bash
(
  set -euo pipefail
  read -r -p 'Полный опубликованный SHA cross-traffic: ' rev
  [[ $rev =~ ^[0-9a-f]{40}$ ]] || exit 2
  cd /auto/ws/drivesuprim_workspace/DriveSuprim
  test "$(git branch --show-current)" = codex/drex-drive
  dirty=$(git status --porcelain --untracked-files=all -- scripts/drex_drive navsim)
  test -z "$dirty"
  origin=$(git remote get-url --all origin)
  [[ $origin =~ ^(https://github\.com/|git@github\.com:|ssh://(git@)?(github\.com|ssh\.github\.com:443)/)egorovyg-lab/DriveSuprim_mpailab(\.git)?$ ]]
  git fetch origin refs/heads/codex/drex-drive
  test "$(git rev-parse FETCH_HEAD)" = "$rev"
  git merge --ff-only "$rev"
  test "$(git rev-parse HEAD)" = "$rev"
)
```

**Хост Astra, Bash: одна отдельно разрешённая CPU-попытка после синхронизации, wall cap 120 с.** Нужны штатный Docker-контейнер `egorov_drivesuprim`, проверяемый bind `/workspace/DriveSuprim`, Python 3.9.23 и закреплённые входы. Лаунчер проверяет чистую область и SHA на хосте и в контейнере, Git не меняет. Лимит охватывает проверки среды и контейнерную работу; GPU скрыт, случайности нет.

```bash
(
  set -euo pipefail
  read -r -p 'Полный синхронизированный SHA cross-traffic: ' rev
  [[ $rev =~ ^[0-9a-f]{40}$ ]] || exit 2
  cd /auto/ws/drivesuprim_workspace/DriveSuprim
  bash scripts/drex_drive/run_cross_traffic_archive.sh "$rev" 120
)
```

Канонический выход новой закрытой папки `drex-cross-traffic-archive-report.*/report.json` вне checkout; stdout — агрегатная квитанция. Успех: выход `0`, `complete` и `pilot_ready: false`. На Astra остаются отчёт, `runtime.*`, `launcher.stderr`, `staging.txt` и приватная контейнерная копия инвентаря; автоматической выгрузки нет. При `incomplete` сохранить попытку и передать только код выхода и первую санитизированную причину (из отчёта либо помеченную строку `incomplete:` в `runtime.stderr`), без приватных путей или содержимого логов. Не повторять автоматически.

### Чекпойнт `archive-readiness-v0`

Локальная реализация: [`cross_traffic_archive.py`](cross_traffic_archive.py), [`test_cross_traffic_archive.py`](test_cross_traffic_archive.py), [`run_cross_traffic_archive.sh`](run_cross_traffic_archive.sh), этот runbook. Scoped preflight предоставлен родителем: выход `0`, ветка `codex/drex-drive`, индекс пуст, нет ожидающих публикации коммитов. Два ранее проверенных файла синтетического контракта не правились.

- Windows PowerShell, корень проекта: `python -B -m unittest scripts.drex_drive.test_cross_traffic scripts.drex_drive.test_cross_traffic_archive -v` — 13 синтетических тестов, выход `0` (0,013 с до изоляции site-пакетов, 0,010 с после).
- Windows, локальный Bash: `bash -n scripts/drex_drive/run_cross_traffic_archive.sh` — выход `0`, только синтаксис.
- Независимая приёмка и scoped commit — за родителем, не подтверждены здесь. Публикация, синхронизация, фактическое исполнение на Astra и проверка её Python не наблюдались. Реальные метаданные и данные, holdout, GPU, модель и скорер не открывались. Следующие ворота: независимая проверка и scoped commit, затем только ручные стадии выше. [Workflow, §§1–3, 6–9](../../docs/workflows/RESEARCH_WORKFLOW.md).

Независимое read-only ревью программной части и лаунчера — `PASS` (`ses_dc3f6894affeTdAUAFERvjUexv`, GPT-6.1 Terra / OpenAI; прежних рассуждений исполнителя не видел, точный аккаунт маршрута не проверялся). Проверены схема закреплённого архива, границы данных, закрытые ворота пилота и интерфейс запуска. Тестовые выходы принадлежат исполнителю, фактический запуск на Astra не подтверждён. После scoped diff и коммита — только ручная публикация, синхронизация и одна попытка CPU.

### Результат Astra `archive-readiness-v0`

Операторская квитанция `drex-cross-traffic-archive-report.QsKJGS/report.json` (`3ef701a55a2a0b91b58e076bcf9331118580debd`): `complete`, 651 сцена / 32 поездки, ровно 64 кандидата на сцену, 41 664 полных вектора сохранённых метрик, ноль отсутствующих/невалидных. 0,616 с wall и CPU при лимите 120 с. Это не новый скоринг и не допуск; `pilot_ready: false`. SHA архива, запроса, манифеста и исторического отчёта из квитанции закреплены в следующей проверке.

## `drexdrive-cross-traffic/binding-smoke-v0`: сверка одной сцены

[`cross_traffic_binding_smoke.py`](cross_traffic_binding_smoke.py) сверяет квитанцию QsKJGS и закреплённые JSON. Знаменатель этапа — **одна** сцена, выбранная из точного TRAIN-инвентаря по минимуму пары `(SHA256("drexdrive-cross-traffic/binding-smoke-v0:" + token), token)`. Выбор не зависит от оценок, типа сцены или прошлых отказов; резервной сцены нет. Это техническая проверка пути данных, а не отбор поперечных конфликтов. Содержание оценок не выводится, дельты не вычисляются.

1. После внешней проверки читателя скрипт сверяет деревья `archive_tools` и `navsim`. Доверенный `bound_context` получает один архивный селектор, `real_data.load_inputs` — только выбранную сцену. Штатный `baseline_local` должен совпасть с одним из 64 уникальных ID. Каждая строка должна указывать на допустимый индекс и конечные позы `40×3` в архивном `vocab`; в квитанцию идёт только общий SHA привязки ID, индексов, baseline и числовых поз. Это восстановленная связь с архивом, а не независимая историческая сверка побайтового хеша каждой позы.
2. По архивному шаблону и закреплённому [`transform_trajectory`](../../navsim/evaluate/pdm_score.py#L30) проверяется контракт: локальные SE(2) позы **относительно задней оси эго**, 40 будущих отсчётов 0,1–4,0 с, без `t=0`. Это **не** готовый вход прототипа с 41 позой центра габарита. Преобразование в формат карточки, оценка и модель не запускаются.
3. После сверки SHA разрешён ровно один кеш TRAIN. Из него читаются только ID/лог, времена кеша и эго и метки времени единственного `current_tracked_objects`‑кадра. Известная метка должна совпадать с `t=0`, отсутствие метки отмечается отдельно. При десериализации доверенного кеша код не обращается к его scorer-only полям: будущим трекам, записанным траекториям и оси. Метки у объектов могли быть проставлены по времени эго; совпадение не доказывает происхождение аннотаций или причинную доступность скорости. `pilot_ready: false` сохраняется даже при `complete`.

### Отдельная проверка внешнего читателя перед запуском

`rollout_replay.py` и `real_data.py` находятся в штатном контейнере Astra, а не в локальном checkout. Не передавать их содержимое, сырые данные или логи в чат. До передачи флага `archive-reader-contract-reviewed` владелец источника или назначенный проверяющий на Astra должен сверить тела `bound_context`, `config_core`, `load_inputs` **и вызываемые ими помощники**: один выбранный пакет сцены, только архивные метаданные, позы и ID baseline, без чтения изображений, будущих треков, holdout и запуска симулятора или скорера. Один кеш открывает сам smoke отдельно. Флаг — явное подтверждение этой проверки, не доказательство причинности разметки. Не ставить его, если путь чтения или происхождение адаптеров не удалось проверить. Без флага код останавливается после JSON-ворот и до импорта архивных адаптеров.

**Хост Astra, Bash — показать исходники на месте, без импорта адаптеров и чтения данных:**

```bash
docker exec -i egorov_drivesuprim \
  timeout 30s /opt/conda/envs/drivesuprim/bin/python -IBS - <<'PY'
import ast
from hashlib import sha256
import json
from pathlib import Path

root = Path("/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1/tools")
files = {}
for path in sorted(root.rglob("*")):
    rel = path.relative_to(root)
    if {".git", "__pycache__"}.intersection(rel.parts):
        continue
    if path.is_symlink():
        raise SystemExit("Unexpected link in reviewed tools tree")
    if path.is_file():
        with path.open("rb") as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        files[rel.as_posix()] = digest.hexdigest()
tree_hash = sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
if tree_hash != "8d11ef93019fae4e9ab199dd5fb28ba7952ad49539f5aee28783437367e72b45":
    raise SystemExit("Archive tools SHA mismatch; do not attest reader")
for name, required in (("rollout_replay.py", {"bound_context", "config_core"}), ("real_data.py", {"load_inputs"})):
    path = root / name
    if path.resolve(strict=True) != path or not path.is_file():
        raise SystemExit("Unexpected reviewed source path")
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=name)
    if not required <= {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}:
        raise SystemExit("Expected reader definitions not found")
    print(f"\n===== {name} =====\n{text}")
PY
```

Команда сверяет хеш дерева архивных инструментов и выводит два файла на терминал оператора, не импортируя их; она не заменяет проверку помощников и не вычисляет вердикт. Если контракт не подтверждён, следующий шаг — сообщить, какой вызов остался непроверенным, а не запускать smoke.

### Ручная доставка и одна сверка CPU

**Windows PowerShell — публикация только локального согласованного коммита.** Использовать полный SHA из квитанции владельца коммита.

```powershell
& {
    Set-Location -LiteralPath 'D:\DriveSuprim_mpailab' -ErrorAction Stop
    $rev = Read-Host 'Полный SHA проверенного binding-smoke коммита'
    if ($rev -cnotmatch '^[0-9a-f]{40}$') { throw 'Нужен полный SHA' }
    $branch = git branch --show-current
    if ($LASTEXITCODE -ne 0 -or $branch -cne 'codex/drex-drive') { throw 'Другая ветка' }
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -cne $rev) { throw 'Не совпадает HEAD' }
    $base = git rev-parse origin/codex/drex-drive
    if ($LASTEXITCODE -ne 0) { throw 'Не определена база' }
    $pending = @(git rev-list "$base..$rev")
    if ($LASTEXITCODE -ne 0 -or $pending.Count -ne 1 -or $pending[0] -cne $rev) { throw 'Неожиданный диапазон' }
    $pattern = '^(https://github\.com/|git@github\.com:|ssh://(git@)?(github\.com|ssh\.github\.com:443)/)egorovyg-lab/DriveSuprim_mpailab(\.git)?$'
    $fetch = @(git remote get-url --all origin)
    if ($LASTEXITCODE -ne 0 -or $fetch.Count -ne 1 -or $fetch[0] -cnotmatch $pattern) { throw 'Неожиданный fetch URL' }
    $push = @(git remote get-url --push --all origin)
    if ($LASTEXITCODE -ne 0 -or $push.Count -ne 1 -or $push[0] -cnotmatch $pattern) { throw 'Неожиданный push URL' }
    $remote = @(git ls-remote --exit-code origin refs/heads/codex/drex-drive)
    if ($LASTEXITCODE -ne 0 -or $remote.Count -ne 1 -or $remote[0] -cne "$base`trefs/heads/codex/drex-drive") { throw 'Ветка origin изменилась' }
    git push origin "${rev}:refs/heads/codex/drex-drive"
    if ($LASTEXITCODE -ne 0) { throw 'Push не выполнен; Astra не синхронизировать' }
}
```

**Хост Astra, Bash — синхронизация после подтверждённого push, без вычислений:**

```bash
(
  set -euo pipefail
  read -r -p 'Полный опубликованный SHA binding-smoke: ' rev
  [[ $rev =~ ^[0-9a-f]{40}$ ]] || exit 2
  cd /auto/ws/drivesuprim_workspace/DriveSuprim
  test "$(git branch --show-current)" = codex/drex-drive
  dirty=$(git status --porcelain --untracked-files=all -- scripts/drex_drive navsim)
  test -z "$dirty"
  origin=$(git remote get-url --all origin)
  [[ $origin =~ ^(https://github\.com/|git@github\.com:|ssh://(git@)?(github\.com|ssh\.github\.com:443)/)egorovyg-lab/DriveSuprim_mpailab(\.git)?$ ]]
  git fetch origin refs/heads/codex/drex-drive
  test "$(git rev-parse FETCH_HEAD)" = "$rev"
  git merge --ff-only "$rev"
  test "$(git rev-parse HEAD)" = "$rev"
)
```

**Хост Astra, Bash — одна попытка CPU, 120 с, только после синхронизации и подтверждения читателя:**

```bash
(
  set -euo pipefail
  read -r -p 'Полный синхронизированный SHA binding-smoke: ' rev
  [[ $rev =~ ^[0-9a-f]{40}$ ]] || exit 2
  read -r -p 'Подтверждён внешний контракт чтения на Astra? Введите yes: ' confirmed
  test "$confirmed" = yes
  cd /auto/ws/drivesuprim_workspace/DriveSuprim
  bash scripts/drex_drive/run_cross_traffic_binding_smoke.sh "$rev" archive-reader-contract-reviewed
)
```

Лаунчер проверяет чистый checkout, bind, штатный `egorov_drivesuprim` и Python 3.9.23, Git не меняет. Используются только два уже имеющихся JSON для закрытого стадирования (`inventory`, `QsKJGS/report.json`). Успех — выход `0`, `complete`, `linked_scenes: 1`, `linked_candidate_rows: 64`, `stock_baseline_linked: true`, `pilot_ready: false`. Отчёт вне Git: `drex-cross-traffic-binding-report.*/report.json`. Из него можно сообщить `status`, `linked_scenes`, `linked_candidate_rows`, `stock_baseline_linked`, `frame_time_contract`, `initial_timestamp_checks` и `open_gates`. При ошибке прислать только код выхода и `first_failure`; артефакты и логи не передавать, автоматически не повторять.

### Чекпойнт `binding-smoke-v0`

Согласованный scoped preflight — `0`, `codex/drex-drive`, пустой индекс, нет ожидающих публикации коммитов. Исполнитель `ses_dc31b8372ffeoGg1EP0d75VkJQ` передал три программных файла без тестовых запусков и остановился по лимиту шагов. Владелец приёмки дополнил runbook и в Windows PowerShell, из корня проекта, наблюдал `python -B -m unittest scripts.drex_drive.test_cross_traffic_binding_smoke scripts.drex_drive.test_cross_traffic_archive -v` — 12 синтетических тестов, выход `0` (0,026 с); `bash -n scripts/drex_drive/run_cross_traffic_binding_smoke.sh` — выход `0`. Старые проверки не менялись. Следующий локальный gate — независимое ревью и scoped commit. Отдельно остаются проверка внешнего читателя, ручная доставка и фактический запуск на Astra; кеши, изображения, модель и scorer не открывались. [Workflow, §§1–3, 6–9](../../docs/workflows/RESEARCH_WORKFLOW.md).

Независимое read-only ревью программного контракта — `PASS` (`ses_dc3141dedffe7OhfImEJ0ma4Jg`, GPT‑6.1 Terra / OpenAI; прежних рассуждений не видел, точный аккаунт маршрута не подтверждён). Ревью не закрыло проверку внешнего читателя и не засвидетельствовало Astra. Для шага чтения исходников в runbook добавлена сверка `archive_tools` с тем же закреплённым деревом до просмотра. Программные файлы после тестов не менялись. После scoped diff и коммита — ручная доставка; до единственной попытки обязательно подтвердить весь контракт чтения на месте.

## `drexdrive-cross-traffic/narrow-reader-v0`: прямая сверка ID

Отдельный, более узкий путь, не запуск `binding-smoke-v0`. Операторский schema-only лог Astra показал у выбранной записи `audit_request` поля `token:str`, `session_id:str`, `baseline_local:int`, а для той же сцены — одну запись манифеста `bundle/examples/<part>` с `size:int` и `sha256:str`. Суффикс скрыт. AST `inputs_from_arrays` читает `candidate_ids`, `ego_status`, `selected_local`, `selection_scores`; это не доказательство формата, формы массивов, vocab, поз, frame/time или происхождения `t0`.

- Вопрос проверки: совпадут ли один штатный локальный ID и все 64 ссылки на кандидатов с тем же архивным запросом? Фиксированный архивный TRAIN, 651 сцена / 32 поездки, с байтовыми SHA инвентаря, identity, запроса и package manifest из QsKJGS/прежних команд. Проверяются обе ссылки цепочки SHA и точное соответствие `token → session_id`. Из уникального закреплённого множества выбирается та же одна сцена по минимуму `(SHA256("drexdrive-cross-traffic/binding-smoke-v0:" + token), token)`, без seed, оценок, прежних меток, альтернативного отбора или повторов. QsKJGS используется как источник пинов, не как вход исполнения; исторический отчёт не нужен.
- [`cross_traffic_narrow_reader.py`](cross_traffic_narrow_reader.py) ожидает индекс `files` вида `путь → метаданные`. Допускается ровно один прямой дочерний путь `bundle/examples/`: его безопасное имя должно содержать выбранный `token` ровно один раз. Префикс, суффикс и формат не предполагаются. Открывается один обычный файл через дескрипторы директорий без symlink; размер до 16 МиБ и SHA проверяются на тех же сжатых байтах, которые затем декодируются. Если реальный контракт этому не соответствует, попытка останавливается; расширение контракта требует отдельной проверки.
- ZIP проверяется по сигнатуре. Из каталога членов открываются только единственные `candidate_ids.npy` и `selected_local.npy` (stored/deflate, без распаковки на диск). Только NPY v1/v2 с ограниченными заголовком и payload, простые signed/unsigned целые: shape `(64,)` и соответственно скаляр `()` или `(1,)`. `selected_local` должен совпасть с закреплённым `baseline_local` и лежать в `0..63`. Для ровно 64 уникальных `candidate_local = 0..63` каждый `candidate_ids[i]` должен точно совпасть с `candidate_vocab` строки `i`. Повтор vocab ID даже в закреплённых строках, чужой ID или перестановка — отказ; существование ID внутри самого vocab не проверяется. `ego_status`, `selection_scores` и другие члены не декодируются. Нет внешних адаптеров, кешей, изображений, raw data, vocab, модели, scorer, будущих треков или holdout; код не передаёт архивные поля в inference.
- Успех — только проверка пары ID: `complete`, `linked_scenes: 1`, `linked_candidate_rows: 64`, `stock_baseline_linked: true`. При несовпадении — `incomplete`, первая фиксированная причина, без запасной сцены и частичных счётчиков успеха. `pilot_ready: false` в обоих случаях. Точные байты оценённых поз, привязка vocab к системе координат/времени, причинное происхождение и время `t0`, а также заморозка отбора поперечных конфликтов до просмотра дельт остаются открыты. Нет сравнения политик, метрик эффективности или оценки неопределённости.

### Условный ручной запуск

Доставка не подтверждена. Состав ручной публикации не согласован: локальный `06f6ee1` с прежним binding smoke не считается опубликованным и **не является зависимостью** нового читателя. Не применять к этой стадии старые команды публикации выше и не предполагать разрешение на отправку обоих коммитов. После независимой приёмки родитель должен согласовать точный состав доставки; оператор вручную подтверждает опубликованный SHA и синхронизирует назначенный checkout. До этого команда ниже не выполняется.

**Хост Astra, Bash — после подтверждения доставки и отдельного разрешения одной CPU-попытки, wall cap 60 с:**

```bash
(
  set -euo pipefail
  read -r -p 'Полный опубликованный и синхронизированный SHA narrow-reader: ' rev
  [[ $rev =~ ^[0-9a-f]{40}$ ]] || exit 2
  cd /auto/ws/drivesuprim_workspace/DriveSuprim
  bash scripts/drex_drive/run_cross_traffic_narrow_reader.sh "$rev"
)
```

Лаунчер проверяет тот же SHA, чистую область `scripts/drex_drive navsim` и ветку `codex/drex-drive` на хосте и в `egorov_drivesuprim`, проверяет bind `/workspace/DriveSuprim` и запускает `/opt/conda/envs/drivesuprim/bin/python` 3.9.23 без GPU, сторонних пакетов и внешнего читателя. Один `docker exec -i` передаёт фиксированный host `inventory.json` через stdin в приватную папку контейнера; содержимое проверяется по закреплённому SHA. Контейнерный GNU `timeout` охватывает проверку checkout, создание и заполнение папки и Python в одной группе процессов; его остаток вычисляется из того же хостового дедлайна с запасом 2 с. При исчерпанном остатке контейнер не начинает эти операции. Ревизия, пины и фактическое время Python указаны в полной квитанции (`runtime_wall_s` не включает подготовку лаунчера). Новый приватный `drex-cross-traffic-narrow-report.*/report.json` вне checkout; stdout — лишь агрегатная квитанция. Нет sync, экспорта и автоматических повторов. При отказе сохранить попытку; сообщить только код выхода и `first_failure`, без артефактов и логов.

### Чекпойнт `narrow-reader-v0`

Родитель подтвердил scoped preflight: выход `0`, `codex/drex-drive`, пустой индекс. Изменены новый читатель, [`test_cross_traffic_narrow_reader.py`](test_cross_traffic_narrow_reader.py), [`run_cross_traffic_narrow_reader.sh`](run_cross_traffic_narrow_reader.sh) и этот раздел; старые три стадии не менялись. Первая локальная синтетическая проверка обнаружила ошибку только в mock: имитация отказа symlink срабатывала при открытии родительского каталога на один вызов раньше. Исправлен счётчик дескрипторов в тесте; код читателя не ослаблялся.

- Локальный Windows PowerShell, корень проекта: `python -B -m unittest scripts.drex_drive.test_cross_traffic_narrow_reader scripts.drex_drive.test_cross_traffic_archive -v` — сначала выход `1` (13 тестов, 1 отказ mock), после исправления выход `0` (13 тестов, 0,028 с). Тесты работают на синтетических байтах, symlink-отказ имитируется.
- Локальный Bash на Windows, корень проекта: `bash -n scripts/drex_drive/run_cross_traffic_narrow_reader.sh` — выход `0`, только синтаксис.
- Стадия: локальные файлы и разрешённые чеки готовы; независимая приёмка и scoped diff за родителем. Git не выполнялся исполнителем. Astra, её Python 3.9.23, Linux filesystem guard на настоящих файлах, действительный формат архива, публикация и синхронизация не проверялись. Читатель не открывал реальные данные. Следующий шаг — независимая read-only приёмка; запуск остаётся условным. [Workflow, §§1–3, 6–9](../../docs/workflows/RESEARCH_WORKFLOW.md).

Владелец приёмки после передачи от `ses_dc2ffbaedffe9v9yHq2KH8J4X1` убрал неподтверждённое требование к позиции токена в имени. На последней программной версии те же команды дали 13 синтетических тестов, 0,030 с, выход `0`, и `bash -n`, выход `0`. Локальные SHA‑256 (первые 12 символов): читатель `6e8ffda9a4a1`, тесты `3896ca7dbacd`, лаунчер `e8d1657e37a1`. При возобновлении scoped preflight — выход `0`, та же ветка, пустой индекс, впереди только `06f6ee1`. Следующий gate — независимое ревью; scoped commit только после `PASS`. Состав публикации остаётся открытым.

Независимое read-only ревью (`ses_dc2f86f99ffeMavgIZarD5G0uV`, модель/провайдер не подтверждены) — `FAIL`: хостовый тайм-аут клиента Docker не ограничивал контейнерный preflight и подготовку. Проверки идентичности и границ чтения по коду возражений не вызвали. Владелец приёмки исправил только лаунчер, его тест и этот runbook: один контейнерный дедлайн на всю полезную работу, без `docker cp`. Повторены ровно разрешённые локальные команды выше: 14 тестов, 12,746 с, выход `0`; `bash -n`, выход `0`. Новый тест с подменой Docker на локальную оболочку проверил, что истёкший дедлайн не начинает preflight, а зависший preflight не доходит до контрольной записи после убийства; это не наблюдение Astra. Сам Python-ридер не менялся. Следующий gate — узкое независимое повторное ревью исправления; staging и commit ещё не выполнены.

Повторное узкое ревью исправления в той же read-only сессии — `PASS`; ревьюер видел собственный предыдущий `FAIL`. Локальные SHA‑256 (первые 12 символов): тесты `4be9f55cbb18`, лаунчер `5494594c65a7`; читатель `6e8ffda9a4a1` без изменений. Наличие GNU `timeout` и поведение при реальном обрыве Docker на Astra не наблюдались. Следующий разрешённый шаг — проверка staged diff и локальный коммит четырёх файлов; ручная публикация остаётся отдельным решением.
