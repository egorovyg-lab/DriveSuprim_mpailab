# Ось по статической карте: `drex-train651-map-axis-coverage-v1`

**Задача:** измерить, на скольких из 651 архивной TRAIN-сцены / 32 поездок получается построить геометрически пригодную ось из статической карты и начального состояния. Это CPU-аудит покрытия, не модельный inference, не raw PDM и не подтверждение на новых поездках. [Прошлый аудит](CURVE_COVERAGE.md) дал 22 кандидата при проверке **кешевой** оси; эти 22 не отбирают сцены для нового аудита. Старый [криволинейный A/C](ROUTE_AC.md) и его `admit` остаются неизменными.

**Решение по происхождению.** В проекте [loader](../../navsim/common/dataclasses.py#L520) читает готовый `roadblock_ids`, а [cache producer](../../navsim/planning/metric_caching/metric_cache_processor.py#L347) сохраняет ось PDM. Связь с историческим кадром не говорит, как исходные ID были получены. Подтверждения для данного архива нет. Новая ось не читает ни `roadblock_ids`, ни `cache.centerline`, ни `route_lane_ids`, ни будущие позы/треки, ни оценки. Astra сверяет архивный membership и SHA каждого кеша и берёт только начальную позу задней оси, скорость, габариты и привязку к карте.

**Фиксированная проверка.** Скорость 0,5–10 м/с, единственная содержащая начальную заднюю ось полоса, отклонение от её оси ≤0,8 м, ошибка курса ≤5°. Нужна однозначная проекция вдали от концов оси. Для необходимой длины допускается только единственное взаимно связанное продолжение в каждом требуемом направлении; развилка, цикл, коннектор, отсутствующий сегмент или стык с разрывом >0,15 м либо изменением курса >15° дают явный отказ. Горизонт — прежние 4 с до 10 м/с при 2 м/с²; отрезок дополнен длиной выступов машины и запасом для построения оси. Проверяются полные полигоны габаритов на сетке ≤0,1 м в полосе и проезжей области, а также пересечения со статическими перекрёстками и коннекторами. Ось не задаёт навигационного намерения. `geometry_candidate` **не** означает непрерывную проезжаемость, допустимость проекций акторов, наличие A/C-пары или безопасность.

Результат — `outcomes` (сцены и число уникальных поездок по каждому исходу), полный знаменатель 651/32, версии, хеши и время. Поездки между причинами могут пересекаться. Не пересматривать допуски после просмотра ради большего числа сцен. Ошибка источника, карты, кеша, среды или бюджета — `incomplete`, не частичное покрытие. Отсутствие кандидатов при полном аудите — допустимый результат.

## Что подтвердить на Astra

`NUPLAN_MAPS_ROOT` — имя переменной в [локальном кэширующем коде](../../navsim/planning/metric_caching/caching.py#L54); там по умолчанию указана `nuplan-maps-v1.0`. Это **не подтверждение** среды фактического архива. Сначала можно получить подсказку, не открывая кеши, карту или полный env.

На **хосте Astra**, Bash:

```bash
docker exec "${DREX_ASTRA_CONTAINER:-egorov_drivesuprim}" \
  bash -c 'if [[ -n ${NUPLAN_MAPS_ROOT:-} ]]; then printf "NUPLAN_MAPS_ROOT=%s\n" "$NUPLAN_MAPS_ROOT"; else echo "NUPLAN_MAPS_ROOT=NOT_SET"; fi'
```

Перед coverage оператор подтверждает **отдельный фактический корень карты в контейнере**, версию, имена карт, корень доверенного TRAIN-кеша и способ получения отпечатков. Карта должна быть уже доступна **только для чтения**; wrapper не создаёт mounts и не меняет режим доступа. Нужен доверенный JSON-манифест и его байтовый SHA-256 из независимой записи:

| Поле | Значение |
|---|---|
| `schema` | `drex-train651-map-axis-coverage-v1` |
| `map_root` | Канонический абсолютный путь в контейнере к отдельному read-only дереву статических карт. |
| `map_version`, `map_names` | Подтверждённая версия, отсортированный список уникальных имён карт архива. |
| `cache_producer_root` | Точный исторический `map_root`, сохранённый producer в метаданных кешей; не обязательно тот же путь, что `map_root` сейчас. |
| `files` | Карта `относительный путь → SHA-256 байтов` для всех обычных файлов выделенного дерева. Никаких symlink, записываемых или посторонних вложений. |
| `runtime_trees` | `archive_tools`, `navsim`, `nuplan`: SHA-256 канонического JSON `относительный путь → SHA-256 байтов`, ключи отсортированы, разделители `,` и `:`, без `.git` и `__pycache__`. Алгоритм в `map_axis_coverage.tree_sha`. |

Нельзя принять непроверенный манифест, просто посчитав хеш файла у его отправителя. Если корень/версия не известны, не придумывать их; если существующий корень writable, не пытаться пройти gate правками контейнера. Попросить владельца о проверенном read-only размещении и подтверждённом индексе. Ни манифест, ни инвентарь, ни кеши не входят в Git.

## Публикация и ручные стадии

**Windows PowerShell, корень проекта.** Проверить фактические `git remote get-url --all origin` и `git remote get-url --push --all origin`: только предусмотренный GitHub `egorovyg-lab/DriveSuprim_mpailab`. Перед коммитом просмотреть diff.

```powershell
& {
    if ((git branch --show-current) -ne 'codex/drex-drive') { throw 'Не та ветка' }
    if (git diff --cached --name-only) { throw 'Индекс не пуст' }
    git add -- scripts/drex_drive/map_axis.py scripts/drex_drive/map_axis_coverage.py scripts/drex_drive/run_map_axis_coverage.sh scripts/drex_drive/test_map_axis.py scripts/drex_drive/MAP_AXIS_COVERAGE.md
    if ($LASTEXITCODE -ne 0) { throw 'Ошибка git add' }
    git diff --cached --check
    if ($LASTEXITCODE -ne 0) { throw 'Исправьте staged diff' }
    git diff --cached
}
```

Если в индексе только пять указанных новых файлов:

```powershell
git commit -m "Add Drex map-only TRAIN axis coverage audit"
if ($LASTEXITCODE -ne 0) { throw 'Ошибка коммита' }
git log --oneline origin/codex/drex-drive..HEAD
git rev-parse HEAD
```

Только после проверки всего диапазона пользователь вручную выполняет `git push origin HEAD:refs/heads/codex/drex-drive`. Затем синхронизировать штатный checkout Astra fast-forward, проверить опубликованный SHA. Не переключать checkout скорера на произвольную ветку.

**Astra, хост, Bash.** После доставки ревизии и проверки входов следующий блок запускает **одну** выбранную стадию; ничто не отправляется автоматически. `map-preflight` проверяет только манифест и доступность read-only дерева (не содержимое файлов), возвращает `status: metadata_only`. Вывод preflight не передаёт разрешение на coverage. Для `coverage` дополнительно нужны утверждённый корень кешей и байтово совпадающий `inventory.json`, доступный внутри контейнера. Копия на хосте ранее сохранена в `drex-route-ac-inventory`, но соседние папки не обязательно смонтированы: используйте подтверждённый путь в контейнере. Первичный временный экземпляр был `/tmp/attempt-651/inventory.json`, его наличие не гарантировано.

```bash
(
  set -euo pipefail
  c="${DREX_ASTRA_CONTAINER:-egorov_drivesuprim}"
  read -r -p 'Режим (map-preflight или coverage): ' mode
  [[ "$mode" == map-preflight || "$mode" == coverage ]] || exit 2
  read -r -p 'Утверждённый лимит в секундах: ' budget
  read -r -p 'Канонический корень read-only карты в контейнере: ' root
  read -r -p 'Подтверждённая версия карты: ' version
  read -r -p 'Абсолютный путь к доверенному манифесту карты в контейнере: ' manifest
  read -r -p 'SHA-256 этого манифеста из независимой записи: ' pin
  extra=()
  if [[ "$mode" == coverage ]]; then
    read -r -p 'Путь к закреплённому inventory.json в контейнере: ' inventory
    read -r -p 'Подтверждённый корень TRAIN-кешей в контейнере: ' cache_root
    read -r -p 'Полный SHA опубликованного коммита: ' revision
    docker exec -w /workspace/DriveSuprim "$c" bash -c \
      'test "$(git rev-parse HEAD)" = "$1" &&
       test -z "$(git status --porcelain -- scripts/drex_drive navsim)"' _ "$revision"
    extra=(--inventory "$inventory" --cache-root "$cache_root" --revision "$revision")
  fi
  docker exec -w /workspace/DriveSuprim "$c" bash scripts/drex_drive/run_map_axis_coverage.sh \
    "$mode" "$budget" --map-root "$root" --map-version "$version" \
    --map-manifest "$manifest" --map-manifest-sha256 "$pin" "${extra[@]}"
)
```

При `coverage: complete` сохранить в разрешённом хранилище только итоговый JSON. При `incomplete` или истечении лимита сохранить первую ошибку и не выдавать неполную выборку за покрытие. МГУ270, scorer, обучение, holdout и перенос данных не входят в этот этап.

## Диагностика на текущем снимке карты Astra

Отдельный ID `drex-train651-map-axis-astra-snapshot-v1`, режим `snapshot-coverage`. В подтверждённых оператором метаданных 651 архивная сцена ссылается на `/workspace/dataset/maps`, `nuplan-maps-v1.0`. Индекс перечисляет четыре ожидаемые карты; версии совпадают с каталогами `map.gpkg`, контрольных сумм в индексе нет. `map-preflight` выдал `metadata_only` для семи файлов. Происхождение исторической поставки не установлено. Для одобренной локальной диагностики заморожены байты **текущего** снимка по манифесту `7aac89d1daefa47db7ed5c6dbf1f5fc567ce2267b352eee01f2ebc81373eea16`.

Режим принимает только этот SHA‑256. Он сохраняет прежние проверки байтов карты, состава архива 651/32, исходного инвентаря, среды и SHA каждого доверенного TRAIN-кеша. В квитанции `historical_map_bytes_verified: false` и `route_admission_artifact: false`; `map_bytes_verified: true` означает только совпадение с зафиксированным снимком. Обычный `coverage` и ворота допуска к модельному инференсу не переопределены. Оцениваем геометрическое покрытие и причины отказов, не PDM, безопасность или перенос.

### Запуск снимка

**Bash на хосте Astra, после публикации и fast-forward штатного checkout.** Полный SHA опубликованного коммита берётся из локальной квитанции Git. Лимит примера — 1800 секунд wall time для одного CPU-процесса; подтвердить перед запуском. Только два уже сохранённых JSON копируются во временную папку существующего контейнера; исходные карты, кеши и манифесты остаются на месте. Итоговый JSON сохраняется в новой закрытой папке хоста, вне checkout.

```bash
(
  set -euo pipefail
  umask 077
  read -r -p 'Полный SHA опубликованного коммита: ' rev
  [[ "$rev" =~ ^[0-9a-f]{40}$ ]] || exit 2
  c="${DREX_ASTRA_CONTAINER:-egorov_drivesuprim}"
  ws=/auto/ws/drivesuprim_workspace
  manifest="$ws/drex-map-manifest.p4nrQ9/map-manifest.draft.json"
  inventory="$ws/drex-route-ac-inventory/inventory.json"
  pin=7aac89d1daefa47db7ed5c6dbf1f5fc567ce2267b352eee01f2ebc81373eea16

  printf '%s  %s\n' "$pin" "$manifest" \
    1270ed1dcf088128f4d647cc9ebf5e23af868e2f3365b7a0f6a349dcba37a8c0 "$inventory" | sha256sum -c -
  docker exec -w /workspace/DriveSuprim "$c" bash -ec '
    [[ "$(git rev-parse HEAD)" == "$1" && -z "$(git status --porcelain -- scripts/drex_drive navsim)" ]] ||
      { echo "STOP: checkout Astra не совпадает с опубликованной ревизией"; exit 2; }
  ' _ "$rev"

  tmp=$(docker exec "$c" mktemp -d /tmp/drex-map-snapshot.XXXXXX)
  docker cp "$manifest" "$c:$tmp/map-manifest.json"
  docker cp "$inventory" "$c:$tmp/inventory.json"
  out=$(mktemp -d "$ws/drex-map-snapshot-report.XXXXXX")
  printf 'Каталог результата: %s\n' "$out"
  docker exec -w /workspace/DriveSuprim "$c" bash scripts/drex_drive/run_map_axis_coverage.sh \
    snapshot-coverage 1800 --map-root /workspace/dataset/maps --map-version nuplan-maps-v1.0 \
    --map-manifest "$tmp/map-manifest.json" --map-manifest-sha256 "$pin" \
    --inventory "$tmp/inventory.json" --cache-root /workspace/exp_v2/drivemem_memory \
    --revision "$rev" | tee "$out/report.json"
)
```

Для завершённого аудита нужны `audit_id: drex-train651-map-axis-astra-snapshot-v1`, `status: complete`, `scenes: 651`, `drives: 32` и `outcomes`. При ошибке прислать первую строку `incomplete:` или код выхода; пустой/частичный отчёт не считать результатом. МГУ270 не нужен.

## Техническая проверка кандидатов на Astra

Отдельный этап `drex-train651-map-axis-astra-snapshot-v1/admission`, архивный TRAIN, только диагностика. Вход — завершённый отчёт `drex-map-snapshot-report.vFdwwI/report.json`, ревизия `cb6b9e81dcf30f7f0d76f174bccfa8f4e827fe89`: 651 сцена из 32 поездок, 36 геометрических кандидатов из 22 поездок, семь файлов карты совпали с манифестом текущего снимка. Оператор сообщил 160,006 с wall и 158,81 с CPU; исторические байты карты не подтверждены.

Runner один раз воспроизводит отбор и сверяет все агрегаты и окружение с этим отчётом. SHA отчёта, вычисленный на хосте, проверяет целостность копии, но не удостоверяет происхождение отчёта. Совпадение агрегатов не доказывает совпадение токенов: прежний отчёт был только сводкой. Это первая точная фиксация новой когорты. После фиксации считаются пересечения с прежними 23 прямыми и 22 кандидатами по оси из кеша, по сценам и поездкам. Прежние метки не участвуют в отборе. Техническая проверка использует неизменённую ось, начальное состояние эго и `current_tracked_objects`; проверяет поддержку прогнозного горизонта 5,5 с и проекцию объектов. Ось не достраивается, будущие записи не используются.

**Локальный Windows PowerShell, из корня `D:\DriveSuprim_mpailab`.** Оператор публикует только точный SHA проверенного коммита этой задачи. При несовпадении целевой ветки или отказе push остановитесь; не используйте `--force`.

```powershell
& {
    Set-Location -LiteralPath 'D:\DriveSuprim_mpailab' -ErrorAction Stop
    $rev = Read-Host 'Полный SHA локального коммита аудита допуска'
    if ($rev -cnotmatch '^[0-9a-f]{40}$') { throw 'Нужен полный SHA' }
    $branch = git branch --show-current
    if ($LASTEXITCODE -ne 0 -or $branch -cne 'codex/drex-drive') { throw 'Другая ветка' }
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -cne $rev) { throw 'HEAD не совпадает с SHA аудита' }
    $pending = @(git rev-list "origin/codex/drex-drive..$rev")
    if ($LASTEXITCODE -ne 0 -or $pending.Count -ne 1 -or $pending[0] -cne $rev) { throw 'Неожиданный диапазон публикации' }
    $urls = @(git remote get-url --push --all origin)
    if ($LASTEXITCODE -ne 0 -or $urls.Count -ne 1 -or $urls[0] -cnotmatch '^(https://github\.com/|git@github\.com:|ssh://(git@)?(github\.com|ssh\.github\.com:443)/)egorovyg-lab/DriveSuprim_mpailab(\.git)?$') {
        throw 'Неожиданный URL origin'
    }
    git push origin "${rev}:refs/heads/codex/drex-drive"
    if ($LASTEXITCODE -ne 0) { throw 'Push не выполнен; Astra не запускать' }
}
```

**Хост Astra, Bash.** После успешного push введите полный опубликованный SHA и одобренный лимит одного CPU-прогона (не более 1800 с). Блок синхронизирует checkout только до точного SHA. Runner проверяет тот же SHA в контейнере `egorov_drivesuprim`, использует `/workspace/DriveSuprim` и Python 3.9.23, проверяет входы и создаёт отдельную закрытую папку попытки вне Git.

```bash
(
  set -euo pipefail
  read -r -p 'Полный SHA опубликованного коммита аудита: ' rev
  read -r -p 'Одобренный лимит CPU-прогона в секундах (до 1800): ' budget
  [[ $rev =~ ^[0-9a-f]{40}$ && $budget =~ ^[1-9][0-9]{0,3}$ ]] || exit 2
  (( budget <= 1800 )) || exit 2
  cd /auto/ws/drivesuprim_workspace/DriveSuprim
  test "$(git branch --show-current)" = codex/drex-drive
  dirty=$(git status --porcelain --untracked-files=all -- scripts/drex_drive navsim)
  test -z "$dirty"
  git fetch origin refs/heads/codex/drex-drive
  test "$(git rev-parse FETCH_HEAD)" = "$rev"
  git merge --ff-only "$rev"
  bash scripts/drex_drive/run_map_axis_admission.sh "$rev" "$budget"
)
```

Успех — выход `0` и `status: complete` в `report.json`. Из вывода можно сообщить `status`, `geometry`, `eligible`, `rejected`, `rejection_reasons`, `geometry_overlaps`, `eligible_overlaps`; **`cohort.json`, `eligibility.json` и локальные логи остаются на Astra**. При `incomplete` сохраните попытку, пришлите первую строку `incomplete:` или код выхода, не перезапускайте автоматически. Ноль технически пригодных сцен — допустимый результат, не сбой. Даже ненулевой результат не разрешает инференс; до одного матчингового smoke A/C нужны отдельно утверждённые модель, контроль на прямых, скорер и ресурсы, а также отдельное разрешение на запуск. Старая процедура [`drex-train651-route-ac-v1`](ROUTE_AC.md) не принимает эту когорту. МГУ270, GPU, PDM и свежие поездки не входят в этот этап.

## Чекпойнт

30 ноября 2026 г., локальный патч, не опубликован. `python -B -m unittest scripts.drex_drive.test_map_axis -v` — пять синтетических тестов после исправления проверки двух содержащих полос, выход `0`; Bash `-n` и `--help` — `0`. Синтаксис двух Bash-блоков и трёх модулей по грамматике Python 3.9 проверен (`0`). Тесты используют подставную карту и не проверяют API NuPlan или Shapely; Shapely отсутствует в проверенном локальном Python. На Astra карта, манифест и запуск не подтверждены. Следующий шаг — определить фактические пути/версию карты и подтвердить доверенный манифест до CPU-покрытия.

2 декабря 2026 г., `snapshot-coverage`: шесть синтетических тестов (`python -B -m unittest scripts.drex_drive.test_map_axis -v`), `bash -n` для wrapper и Bash-блока снимка — выход `0`. На Astra ранее пройден только `map-preflight` обычного режима; фактическое покрытие и запуск нового режима не наблюдались. Следующий шаг оператора после публикации точного коммита — диагностический запуск описанного выше снимка.

Попытка оператора на Astra `drex-map-snapshot-report.iAmiX9` (ревизия `a489102`) завершилась `incomplete: runtime identity: TypeError`, проверено `0/651`. Диагностика остановилась в `inspect.getfile()` на `_lru_cache_wrapper` вокруг `get_maps_api`. Локальная поправка разворачивает декоратор перед определением файла; точное сравнение пути, SHA кода, карты и кешей не ослаблены. Семь синтетических тестов (`python -B -m unittest scripts.drex_drive.test_map_axis -v`, включая недекорированный и кешированный вызов проверки) прошли с кодом `0`. Следующий шаг — после публикации исправления один ручной повтор `snapshot-coverage` в новой папке; реальный результат пока не получен.

`drex-train651-map-axis-astra-snapshot-v1/admission`: реализация `map_axis_admission.py`, callback в `map_axis_coverage.py`, launcher `run_map_axis_admission.sh` и синтетические проверки `test_map_axis_admission.py` получены от исполнителя (`ses_dc942df19ffeWrW40YcJBf02pH`), команды выше добавлены владельцем приёмки. Утверждённый scoped Git-preflight: выход `0`, ветка `codex/drex-drive`, индекс пуст. Владелец приёмки подтвердил на Windows: `python -B -m unittest scripts.drex_drive.test_map_axis scripts.drex_drive.test_map_axis_admission -v` — 11 тестов, выход `0`; `bash -n scripts/drex_drive/run_map_axis_admission.sh` — выход `0`. Независимое read-only ревью программной части: `PASS` (`ses_dc93cb9cbffeTEcErdbLx2YdjH`, GPT-6.1 Terra / OpenAI; видел задачу и сообщённые результаты, не прежние рассуждения, не межпровайдерное). Новый этап в штатном контейнере Astra/Python 3.9.23 не испытан. После scoped commit следующий gate — ручной push точной ревизии; затем один CPU-прогон по инструкции выше. Порядок приёмки и доставки: [`RESEARCH_WORKFLOW.md`, §§1–9](../../docs/workflows/RESEARCH_WORKFLOW.md).
