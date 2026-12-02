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

## Чекпойнт

30 ноября 2026 г., локальный патч, не опубликован. `python -B -m unittest scripts.drex_drive.test_map_axis -v` — пять синтетических тестов после исправления проверки двух содержащих полос, выход `0`; Bash `-n` и `--help` — `0`. Синтаксис двух Bash-блоков и трёх модулей по грамматике Python 3.9 проверен (`0`). Тесты используют подставную карту и не проверяют API NuPlan или Shapely; Shapely отсутствует в проверенном локальном Python. На Astra карта, манифест и запуск не подтверждены. Следующий шаг — определить фактические пути/версию карты и подтвердить доверенный манифест до CPU-покрытия.
