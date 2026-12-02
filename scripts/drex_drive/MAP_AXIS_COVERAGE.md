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

## Вариант оси для прогноза 5,5 с

`drex-train651-map-axis-astra-snapshot-v2-forecast55` — отдельный построитель `map_axis_forecast.derive_forecast_axis(ego, patch)`. Старые `map_axis.py`, `snapshot-coverage` и `admission` сохраняют построитель, радиус 60 м, идентификаторы и поведение; в новом отчёте фиксируются новые байты общего модуля покрытия.

Длина новой оси соответствует максимуму продольного профиля A/C (`proceed`, интегратор `Vehicle.advance`, 55 шагов по 0,1 с, прежний лимит 10 м/с). Это покрывает последнее решение в 3,5 с и его двухсекундный прогноз; выход A/C не меняется: 40 поз и 8 решений за 4 с. Аргументы построителя — только начальное состояние эго и локальная статическая карта. Прежние допуски начальной позы, однозначные взаимные связи полос и проверки габарита/дорожного контура сохранены; проверка габаритов продлена до достижимой станции в 5,5 с. За пределы подтверждённой цепочки не экстраполируем. Дискретная проверка не доказывает непрерывную проезжаемость; проекции акторов и совместимость со скорером не являются свойствами построителя.

Локальная проверка, Windows PowerShell из корня проекта:

```powershell
python -B -m unittest scripts.drex_drive.test_map_axis_forecast scripts.drex_drive.test_map_axis scripts.drex_drive.test_map_axis_admission scripts.drex_drive.test_route_ac -v
```

### CPU-аудит `forecast55` на Astra

Гипотеза: ось с поддержкой прогноза 5,5 с даст хотя бы одну технически пригодную сцену на том же архивном TRAIN 651/32. Это полный описательный пересчёт фиксированного архива, без доверительных интервалов и без вывода о новых поездках. Архивный v1: 36 сцен / 22 поездки по геометрии, 0 пригодных, все 36 — `insufficient_forecast_route`. V1 не воспроизводится в этом запуске: его отчёт `drex-map-snapshot-report.vFdwwI/report.json` со SHA‑256 `5d33796fd14d6a44cc280ae4f84e5b11c1c89231956985d351b80b4b066f0157` (из завершённой квитанции оператора по допуску) фиксирует ожидаемую среду и происхождение входов. Хеш подтверждает совпадение байтов, не является независимым доказательством исторического происхождения карты. Сопоставляются знаменатели и происхождение входов, а не число или состав кандидатов v1.

В `forecast55` запрос к статическому API расширен до **70 м**: 55 м предельной станции + 8 м максимального переднего выступа + 1 м запаса оси + ≤0,8 м смещения при проекции <65 м; боковая добавка к габариту меньше этого предела (`55 + hypot(8, 2) + 0,8 < 65`). Это консервативный радиус запроса, не доказательство покрытия API NuPlan. Не достраивать ось через развилки, неоднозначность, коннекторы или за пределы статической поддержки. При отборе не используются кешевые оси, ID маршрутов, старые метки, будущие состояния или оценки; пересечения со старыми группами здесь не считаются.

Runner один раз проверяет весь архив и фиксирует точный список кандидатов с привязкой к кешам и SHA неизменённых узлов/геометрии в `cohort.json`, прежде чем читать начальные наблюдения акторов. Затем тот же `map_axis_admission.evaluate` с теми же узлами и `route_ac.Scene` проверяет прогноз до тика 55; ожидаемые отказы учитываются по причинам. Ноль кандидатов или ноль пригодных — `complete` при полном знаменателе. Несовпадение отпечатков, неожиданная ошибка, I/O или исчерпание бюджета — `incomplete`. Ни геометрия, ни техническая пригодность не разрешают инференс или развёртывание; в запуске нет модели, скорера, PDM, GPU и holdout.

**Локальный Windows PowerShell, публикация оператором.** После независимой проверки и scoped commit вводится полный подтверждённый SHA одного коммита этой интеграции, включая два ранее проверенных файла построителя и его теста. Git и публикация — не часть локального CPU-smoke. При несоответствии диапазона, состава, URL или ветки остановиться.

```powershell
& {
    Set-Location -LiteralPath 'D:\DriveSuprim_mpailab' -ErrorAction Stop
    $rev = Read-Host 'Полный SHA проверенного коммита forecast55'
    if ($rev -cnotmatch '^[0-9a-f]{40}$') { throw 'Нужен полный SHA' }
    $branch = git branch --show-current
    if ($LASTEXITCODE -ne 0 -or $branch -cne 'codex/drex-drive') { throw 'Другая ветка' }
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -cne $rev) { throw 'HEAD не совпадает с SHA forecast55' }
    $pending = @(git rev-list "origin/codex/drex-drive..$rev")
    if ($LASTEXITCODE -ne 0 -or $pending.Count -ne 1 -or $pending[0] -cne $rev) { throw 'Неожиданный диапазон' }
    $paths = @(git diff-tree --no-commit-id --name-only -r $rev)
    if ($LASTEXITCODE -ne 0) { throw 'Не получен список файлов' }
    $expected = @('map_axis_coverage.py', 'map_axis_forecast.py', 'test_map_axis_forecast.py',
                  'map_axis_forecast_audit.py', 'test_map_axis_forecast_audit.py',
                  'run_map_axis_forecast_audit.sh', 'MAP_AXIS_COVERAGE.md') | ForEach-Object { "scripts/drex_drive/$_" }
    if ($paths.Count -ne $expected.Count -or (Compare-Object $expected $paths -CaseSensitive)) { throw 'Неожиданный состав' }
    $urlPattern = '^(https://github\.com/|git@github\.com:|ssh://(git@)?(github\.com|ssh\.github\.com:443)/)egorovyg-lab/DriveSuprim_mpailab(\.git)?$'
    $fetch = @(git remote get-url --all origin)
    if ($LASTEXITCODE -ne 0 -or $fetch.Count -ne 1 -or $fetch[0] -cnotmatch $urlPattern) { throw 'Неожиданный fetch URL' }
    $push = @(git remote get-url --push --all origin)
    if ($LASTEXITCODE -ne 0 -or $push.Count -ne 1 -or $push[0] -cnotmatch $urlPattern) { throw 'Неожиданный push URL' }
    $base = git rev-parse "origin/codex/drex-drive"
    if ($LASTEXITCODE -ne 0) { throw 'Не определён SHA базы публикации' }
    $remote = @(git ls-remote --exit-code origin refs/heads/codex/drex-drive)
    if ($LASTEXITCODE -ne 0 -or $remote.Count -ne 1 -or $remote[0] -cne "$base`trefs/heads/codex/drex-drive") {
        throw 'Ветка origin не совпадает с проверенной базой'
    }
    git push origin "${rev}:refs/heads/codex/drex-drive"
    if ($LASTEXITCODE -ne 0) { throw 'Push не выполнен; Astra не синхронизировать' }
}
```

**Хост Astra, Bash: синхронизация оператором после подтверждённой публикации.** Этот блок только получает и синхронизирует точную ревизию, без запуска. При несовпадении не менять mount, контейнер или checkout.

```bash
(
  set -euo pipefail
  read -r -p 'Полный опубликованный SHA forecast55: ' rev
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

**Хост Astra, Bash: один ручной CPU-запуск после синхронизации и подтверждения ресурсов/лимита.** Доступны подтверждённые корни `/workspace/dataset/maps` (read-only, `nuplan-maps-v1.0`) и `/workspace/exp_v2/drivemem_memory` в `egorov_drivesuprim`. Лаунчер проверяет bind mount и чистый scoped checkout на хосте и в `/workspace/DriveSuprim`, Python 3.9.23 и три входных JSON; не делает fetch/merge. Лимит процесса — 1800 с wall (стейджинг и сверка копий вне лимита); GPU скрыт, потоки численных библиотек ограничены. Проверки входов и хеширование карты входят в лимит.

```bash
(
  set -euo pipefail
  read -r -p 'Полный синхронизированный SHA forecast55: ' rev
  [[ $rev =~ ^[0-9a-f]{40}$ ]] || exit 2
  cd /auto/ws/drivesuprim_workspace/DriveSuprim
  bash scripts/drex_drive/run_map_axis_forecast_audit.sh "$rev" 1800
)
```

Успех — выход `0`, `audit_id: drex-train651-map-axis-astra-snapshot-v2-forecast55`, `status: complete`, `scenes: 651`, `drives: 32`. В stdout только агрегат `report.json`: `outcomes`, `geometry`, `eligible`, `rejected`, `rejection_reasons`, профиль/радиус, отпечатки кода, входов, архива, карты и среды, запрошенный лимит и измеренные wall/CPU. Числа поездок по причинам могут пересекаться. Результат в новой закрытой папке хоста `drex-map-forecast55-report.*`; контейнерная папка `/tmp/drex-map-forecast55.*` сохраняется. Копии `report.json`, `cohort.json`, `eligibility.json` сверяются по SHA‑256 с контейнером, а отчёт содержит хеши связанных квитанций. `cohort.json`, `eligibility.json` и логи (`runtime.*`, в том числе контейнерный `result/runtime.log`) остаются на Astra. При ненулевом выходе/лимите сохраняются имеющиеся частичные файлы и, если запуск дошёл до контейнерного процесса, `runtime.exit`; передавать только код выхода и первую санитизированную строку `incomplete:` или фазу, не содержимое логов. Не перезапускать автоматически.

### Диагностика первых отказов проекции `forecast55`

Источник — завершённая оператором попытка `drex-map-forecast55-report.Ll1Oev` (`c718efdcab65d4b61f83317c2cab5071320a6b0f`): 651 сцена / 32 поездки, 20 геометрических кандидатов / 13 поездок, 0 пригодных. Недостаточная длина оси среди кандидатов больше не зарегистрирована; первые отказы — `outside_projection_tube` (15 сцен / 11 поездок), `endpoint_projection` (5 сцен / 5 поездок). 163,979 с wall / 163,953 с CPU. Стадия была диагностикой архивного TRAIN, без модели или PDM.

Новый ID `drex-train651-map-axis-astra-snapshot-v2-forecast55/projection-first-failure`. Проверяем **только 20 замороженных сцен**, без повторения отбора 651. Лаунчер сверяет записанные SHA‑256 `cohort.json` и `eligibility.json`, Python проверяет связь с исходной сводкой и инвентарём. SHA исходной сводки вычисляется на хосте для проверки копии; это не независимая аутентификация. Аудит сверяет карту, runtime, код прошлого прогона и все 20 привязок перед открытием кешей. Разрешено прочитать метаданные исходного архива для подтверждения членства; геометрия и начальные наблюдения извлекаются из кешей только этой когорты. Перестроенные узлы и причинный вход должны совпасть с прежними SHA. Пороги, профиль 70 м, порядок проверок и проекция не меняются.

Делегируется оригинальный `route_ac.Scene`: отмечается первый отказ **в порядке обхода**, не обязательно самый ранний по времени среди всех объектов сцены. Диагностика различает `ego`/`object`, `center`/`corner`, тик (× 0,1 с), `initial`/`max_reach` для эго и `ordinary`/`braking` для объекта. `max_reach` — проверка габарита эго на предельной станции тика 55. Успех требует точного воспроизведения исходной причины на всех 20 сценах, иначе `incomplete`. Сводка не доказывает, что точка вне дороги или что произошло столкновение. Модель, scorer, GPU, свежие данные и изменение допуска не входят в этот этап.

**Локальный Windows PowerShell, публикация оператором после scoped commit.** Введите точный полный SHA из локальной квитанции коммита задачи.

```powershell
& {
    Set-Location -LiteralPath 'D:\DriveSuprim_mpailab' -ErrorAction Stop
    $rev = Read-Host 'Полный SHA проверенного коммита диагностики проекций'
    if ($rev -cnotmatch '^[0-9a-f]{40}$') { throw 'Нужен полный SHA' }
    $branch = git branch --show-current
    if ($LASTEXITCODE -ne 0 -or $branch -cne 'codex/drex-drive') { throw 'Другая ветка' }
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -cne $rev) { throw 'HEAD не совпадает с коммитом диагностики' }
    $pending = @(git rev-list "origin/codex/drex-drive..$rev")
    if ($LASTEXITCODE -ne 0 -or $pending.Count -ne 1 -or $pending[0] -cne $rev) { throw 'Неожиданный диапазон' }
    $pattern = '^(https://github\.com/|git@github\.com:|ssh://(git@)?(github\.com|ssh\.github\.com:443)/)egorovyg-lab/DriveSuprim_mpailab(\.git)?$'
    $fetch = @(git remote get-url --all origin)
    if ($LASTEXITCODE -ne 0 -or $fetch.Count -ne 1 -or $fetch[0] -cnotmatch $pattern) { throw 'Неожиданный fetch URL' }
    $push = @(git remote get-url --push --all origin)
    if ($LASTEXITCODE -ne 0 -or $push.Count -ne 1 -or $push[0] -cnotmatch $pattern) { throw 'Неожиданный push URL' }
    $base = git rev-parse origin/codex/drex-drive
    if ($LASTEXITCODE -ne 0) { throw 'Не определена база публикации' }
    $remote = @(git ls-remote --exit-code origin refs/heads/codex/drex-drive)
    if ($LASTEXITCODE -ne 0 -or $remote.Count -ne 1 -or $remote[0] -cne "$base`trefs/heads/codex/drex-drive") { throw 'Ветка origin изменилась' }
    git push origin "${rev}:refs/heads/codex/drex-drive"
    if ($LASTEXITCODE -ne 0) { throw 'Push не выполнен; Astra не синхронизировать' }
}
```

**Хост Astra, Bash: синхронизация после подтверждённого push, без вычислений.**

```bash
(
  set -euo pipefail
  read -r -p 'Полный опубликованный SHA диагностики: ' rev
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

**Хост Astra, Bash: один CPU-запуск после синхронизации, лимит 600 с.** Лаунчер сам проверяет mount и checkout в `egorov_drivesuprim`, Python 3.9.23 и входы; Git он не меняет.

```bash
(
  set -euo pipefail
  read -r -p 'Полный синхронизированный SHA диагностики: ' rev
  [[ $rev =~ ^[0-9a-f]{40}$ ]] || exit 2
  cd /auto/ws/drivesuprim_workspace/DriveSuprim
  bash scripts/drex_drive/run_map_axis_projection_diagnostic.sh "$rev" 600
)
```

Успех — выход `0`, `status: complete`, `diagnosed: {scenes: 20, drives: 13}` и суммы `first_failures` 15/5 по исходным причинам. Отчёт вне Git: `drex-map-projection-report.*/report.json`. Из него оператор передаёт `status`, `diagnosed`, `first_failures`; в отчёте нет токенов, путей кешей, координат или ID объектов. Закрытые входные квитанции, сырые кеши и локальные логи остаются на Astra. При ошибке сохранить попытку, передать код выхода и первую санитизированную строку `incomplete:` или фазу из неполной квитанции, не перезапускать автоматически.

## Чекпойнт

30 ноября 2026 г., локальный патч, не опубликован. `python -B -m unittest scripts.drex_drive.test_map_axis -v` — пять синтетических тестов после исправления проверки двух содержащих полос, выход `0`; Bash `-n` и `--help` — `0`. Синтаксис двух Bash-блоков и трёх модулей по грамматике Python 3.9 проверен (`0`). Тесты используют подставную карту и не проверяют API NuPlan или Shapely; Shapely отсутствует в проверенном локальном Python. На Astra карта, манифест и запуск не подтверждены. Следующий шаг — определить фактические пути/версию карты и подтвердить доверенный манифест до CPU-покрытия.

2 декабря 2026 г., `snapshot-coverage`: шесть синтетических тестов (`python -B -m unittest scripts.drex_drive.test_map_axis -v`), `bash -n` для wrapper и Bash-блока снимка — выход `0`. На Astra ранее пройден только `map-preflight` обычного режима; фактическое покрытие и запуск нового режима не наблюдались. Следующий шаг оператора после публикации точного коммита — диагностический запуск описанного выше снимка.

Попытка оператора на Astra `drex-map-snapshot-report.iAmiX9` (ревизия `a489102`) завершилась `incomplete: runtime identity: TypeError`, проверено `0/651`. Диагностика остановилась в `inspect.getfile()` на `_lru_cache_wrapper` вокруг `get_maps_api`. Локальная поправка разворачивает декоратор перед определением файла; точное сравнение пути, SHA кода, карты и кешей не ослаблены. Семь синтетических тестов (`python -B -m unittest scripts.drex_drive.test_map_axis -v`, включая недекорированный и кешированный вызов проверки) прошли с кодом `0`. Следующий шаг — после публикации исправления один ручной повтор `snapshot-coverage` в новой папке; реальный результат пока не получен.

`drex-train651-map-axis-astra-snapshot-v1/admission`: реализация `map_axis_admission.py`, callback в `map_axis_coverage.py`, launcher `run_map_axis_admission.sh` и синтетические проверки `test_map_axis_admission.py` получены от исполнителя (`ses_dc942df19ffeWrW40YcJBf02pH`), команды выше добавлены владельцем приёмки. Утверждённый scoped Git-preflight: выход `0`, ветка `codex/drex-drive`, индекс пуст. Владелец приёмки подтвердил на Windows: `python -B -m unittest scripts.drex_drive.test_map_axis scripts.drex_drive.test_map_axis_admission -v` — 11 тестов, выход `0`; `bash -n scripts/drex_drive/run_map_axis_admission.sh` — выход `0`. Независимое read-only ревью программной части: `PASS` (`ses_dc93cb9cbffeTEcErdbLx2YdjH`, GPT-6.1 Terra / OpenAI; видел задачу и сообщённые результаты, не прежние рассуждения, не межпровайдерное). Новый этап в штатном контейнере Astra/Python 3.9.23 не испытан. После scoped commit следующий gate — ручной push точной ревизии; затем один CPU-прогон по инструкции выше. Порядок приёмки и доставки: [`RESEARCH_WORKFLOW.md`, §§1–9](../../docs/workflows/RESEARCH_WORKFLOW.md).

Оператор Astra завершил `v1/admission`: `drex-map-admission-report.XQPqOY/report.json`, ревизия `ecf8c4c01029d736a58a42340134f0bf60349c21`, `status: complete`, 169,253 с wall / 169,211 с CPU. Исходные агрегаты 651/32 воспроизведены. Геометрия 36/22 (сцены/поездки), пригодность 0/0: все 36 отказов `insufficient_forecast_route`. Пересечения по сценам/поездкам: с прежней прямой группой 20/14, со старой группой по оси из кеша 12/10. Когорта и оценки отдельных кандидатов остаются на Astra. Инференс, PDM и свежая выборка не проверялись.

`v2-forecast55`: владелец локальной реализации и приёмки — основной агент. Preflight согласованного scoped Git-пакета — выход `0`, индекс пуст. На Windows первый запуск команды выше — выход `1`: смещённая начальная точка кривого фикстурного примера дала неоднозначную проекцию около вершины дискретной оси. Исправлен только фикстурный пример (проекция внутри сегмента), геометрический отказ не ослаблен. Повтор: 21 синтетический тест, выход `0`. Далее — независимое ревью локальной реализации по [`RESEARCH_WORKFLOW.md`, §§1–3, 8–9](../../docs/workflows/RESEARCH_WORKFLOW.md), без публикации или прогона на Astra.

Первое независимое ревью: `FAIL` (`ses_dc85a5715ffelP2k0h2nyCOeos`, GPT-6.1 Terra / OpenAI). Найдено несовпадение контракта `StaticPatch.check_envelope`: смещённая ось передавалась как `Pose`, а адаптеру нужны пары координат. Правка преобразует каждую точку в `(x, y)`, как v1; тест проверяет форму и конечность координат. После правки команда выше на Windows: 21 синтетический тест, выход `0`; точечная перепроверка того же проверяющего, видевшего собственный `FAIL`, — `PASS`. SHA‑256 локальных файлов: `map_axis_forecast.py` — `eeb3019c84cad37a5b53a5b9a1ff89eaa6794b1c8c55cb6d2728c639d76f48e8`; `test_map_axis_forecast.py` — `d2f643b343514e5bf3172101ae2cbb614f9627d967ccb2a9cbb9a3289fffe9b3`. Локальная приёмка завершена; staging, коммит, публикация и запуск не выполнялись. Следующий этап требует отдельного задания на CPU-режим Astra и проверку охвата карты.

`drex-train651-map-axis-astra-snapshot-v2-forecast55/astra-cpu`, 2 декабря 2026 г.: локальная интеграция в пяти назначенных файлах, родительский scoped Git-preflight — `0`, ветка `codex/drex-drive`, индекс пуст. Из корня проекта в Windows PowerShell: `python -B -m unittest scripts.drex_drive.test_map_axis_forecast_audit scripts.drex_drive.test_map_axis_forecast scripts.drex_drive.test_map_axis scripts.drex_drive.test_map_axis_admission -v` — 22 синтетических теста, `0` (3,405 с); `bash -n scripts/drex_drive/run_map_axis_forecast_audit.sh` — `0`. Настоящий API карты, bind mount и Python 3.9.23 на Astra локально не проверялись. Независимая приёмка интеграции, Git, публикация, синхронизация и CPU-аудит не выполнялись этой стадией. Следующие ворота — scoped diff и независимая приёмка владельцем; серверных результатов `forecast55` ещё нет.

Первое ревью интеграции — `FAIL` (`ses_dc84c13deffe7GDcY5S07HjZMX`, GPT-6.1 Terra / OpenAI): исключение `map_axis_coverage.py` из сравнения **текущих** байтов было принято за новую потерю ворота v1. Scoped status (выход `0`) показывает, что `map_axis_admission.py` не менялся. Из квитанций Astra: SHA этого общего модуля в снимке `cb6b9e8` начинается `5cbf3f3a`, а в завершённом `v1/admission` на `ecf8c4c` — `28ea160b`; сравнение текущего модуля с байтами того снимка несовместимо с уже действовавшим v1. SHA **входной квитанции** и остальные исходные сравнения остаются обязательными; совпадение агрегатов не доказывает старый состав по токенам. Открытый gate — точечная независимая перепроверка на фактической базе v1, без изменения программы до её вердикта.

Точечная перепроверка того же проверяющего, видевшего собственный `FAIL`, — `PASS`: замечание отозвано, условие v1 не было ослаблено интеграцией. Основание для предыдущей версии — scoped diff и квитанции, сверенные владельцем, а не новый удалённый запуск рецензента. Программные артефакты после тестов не менялись. После scoped staging/diff и коммита следующий gate — ручная публикация точного SHA, проверка синхронизации, затем отдельно согласованный CPU-запуск по блокам выше. Ревью не подтверждает Astra; дальнейшая проверка гипотезы A/C не входила в задачу.

`forecast55/projection-first-failure`: scoped Git-preflight — `0`, индекс пуст, ветка `codex/drex-drive`, нет ожидающих публикации коммитов. Исполнитель `ses_dc83efd64ffeluVliJ5go4dZdd` вернул `partial` по лимиту шагов: подтвердил точки интеграции, файлов не менял, обязательные тесты не запускал. После его остановки основной агент реализовал четыре назначенных файла. Windows PowerShell, корень проекта: `python -B -m unittest scripts.drex_drive.test_map_axis_projection_diagnostic scripts.drex_drive.test_map_axis_forecast_audit -v` — 14 синтетических тестов, 2,335 с, выход `0`; `bash -n scripts/drex_drive/run_map_axis_projection_diagnostic.sh` — выход `0`. Следующий gate — независимая проверка стабильных файлов, затем scoped commit. Astra не запускалась. Ворота по [`RESEARCH_WORKFLOW.md`, §§1–3, 6–9](../../docs/workflows/RESEARCH_WORKFLOW.md).

Первое независимое ревью — `INCONCLUSIVE` (`ses_dc837bb61ffe4RuBT4F7S9CXIi`, GPT-6.1 Terra / OpenAI): программные ворота подтверждены, но рецензенту не хватало отпечатков из сводки оператора `Ll1Oev`. Владелец сверил `COHORT_SHA`, `ELIGIBILITY_SHA` и все пять `OBSERVED_CODE` со значениями в полученном `status: complete` для `c718efdcab65d4b61f83317c2cab5071320a6b0f`: совпадают. Хеши двух закрытых квитанций — `99d980a0e5ca00eafb4992d20a25fc3ef8d9e9b9608bef746e237fa8b42b6e43` и `55bccebc11785474589fc84765b976df91ecd6e882aa802133a2b7b29c60e4bf`; сами файлы не читались и не передавались. Программа не менялась. Открытый gate — точечная независимая сверка этих отпечатков с допустимым агрегатом.

Точечная перепроверка того же проверяющего, видевшего собственный `INCONCLUSIVE`, — `PASS`: отпечатки в коде и лаунчере совпали с предоставленной сводкой оператора. Это локальная приёмка, не подтверждение нового запуска на Astra и не аутентификация исторических байтов карты. После scoped diff и коммита следующая стадия — ручной push точной ревизии, синхронизация, один ограниченный диагностический запуск по блокам выше.
