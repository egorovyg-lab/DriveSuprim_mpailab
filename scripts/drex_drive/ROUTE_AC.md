# Архивный Drex вдоль оси: `drex-train651-route-ac-v1`

Это диагностический эксперимент на уже исследованном TRAIN. [Аудит покрытия](CURVE_COVERAGE.md) дал 22 геометрических кандидата из 339 отклонённых сцен, 14 поездок, из них 11 сверх исходного прямолинейного набора. Это не готовые пары A/C. [Свежий A/C](FRESH_CONDITIONAL.md) и прежний прямолинейный код не меняются.

## Что измеряем

`a_curve` и `c_curve` планируют по одной оси из одной и той же начальной позы. Разница — только присутствие прежнего поля `minimum_lead_gap_if_braking_m` в `c_curve` при выбранном лидере и неокруглённой скорости сближения строго больше нуля. Прогноз торможения 2 м/с², одна загрузка модели на Slurm-задание, argmax и сброс seed `20261124` перед каждым плечом на каждой сцене. Остальные прогнозы общие. Не сравниваем старые прямые позы с новыми кривыми как эффект C.

Ось интерполируется сплайном; плавное поперечное смещение сохраняет начальную позицию и касательную, без скачка. Интеграция идёт по физической длине смещённого пути. Для скорера сохраняются 40 локальных поз SE(2) с шагом 0,1 с и восемь решений. Продольный зазор определяется проекциями углов ориентированных габаритов, а не глобальной координатой `x`. Неоднозначная проекция, недостаток оси, начальное перекрытие или недопустимый контур дают явную причину отказа. Проверка отсекает пересечения хорд и не соседние по дуге хорды на расстоянии ≤0,1 м. Сетка 0,1/0,05 м не доказывает непрерывную проезжаемость. Движение объектов прогнозируется из начального положения и скорости, без будущих треков.

Перед исходами фиксируем все 22 кандидата, выбранные и исключённые строки с причинами. На Astra отдельно проверяются 23 прямые сцены: воспроизведение архивных решений/запросов/поз и raw-векторов A/DrSu (`atol=1e-8`, `rtol=1e-7`, NC/TTC точно). Затем — один инференс и один скоринг кривой smoke-пары. Полный прогон требует эту квитанцию и точное воспроизведение этой пары в другом задании.

Полный набор — только все допущенные до исходов пары. При отсутствии обязательной пары, сбое или несовпадении идентичностей — `incomplete`, без итоговой дельты. В полном наборе первичный показатель — средняя сценовая C−A по локальному нереактивному raw PDM, а **не** официальная метрика NAVSIM v1/v2. `diagnostic_pass` требует среднюю Δ PDM > 0 и отсутствие падений любой из семи защищённых компонент больше `1e-8`; иначе `rejected`. Прогресс, смещение вдоль пути в метрах, победы/поражения/ничьи, причины gate, оценки по поездкам, leave-one-drive-out и описательный парный bootstrap целыми поездками (20 000 реплик, seed `20261124`) не являются альтернативными воротами. При менее двух поездках или постоянной дельте по поездкам интервал для соответствующей метрики не строится. Это не проверка переноса или безопасности.

## Непройденные ворота до инференса

**Происхождение оси этого архива не подтверждено.** Владелец и независимый проверяющий должны связать фактические producer и карту с архивом и установить, что маршрут, ось, начальная ego-поза и трафик доступны на `t=0`. Недостаточно того, что `roadblock_ids` записан в начальном кадре: он мог быть рассчитан с использованием будущего. Runner **не берёт ось из metric cache для модели** и не создаёт утверждающую аттестацию. Кешевую ось можно использовать только для воспроизведения старого диагностического отбора на Astra.

Для `admit` нужны `inventory.json` (команда ниже), утверждённый причинный пакет, исходный шаблон скорера, исходный неизменяемый архив прямых `navsim-straight-night-v1` в разрешённом Astra-контейнеру каталоге и отдельная запись одобрения с SHA‑256 из доверенного источника. **Наличие такого прямого архива в контейнере не подтверждено**; не угадывать путь и не копировать его несанкционированно. Исходных кешей, будущих треков, scorer labels и путей до кешей внутри пакета быть не должно. До утверждения можно готовить только метаданные закрытого TRAIN-инвентаря внутри Astra, без переноса. Полный скрипт извлечения причинной оси зависит от подтверждённого источника, его в проекте пока нет.

### Контракты для владельца данных

Все четыре JSON имеют `experiment: "drex-train651-route-ac-v1"`, `split: "archived TRAIN; diagnostic"`, `source_sha256` из [аудита](CURVE_COVERAGE.md). Массивы `records` упорядочены по `token`.

| Файл | Остальные поля |
|---|---|
| `inventory.json` | `records`: 651 строка `{token,session_id,cache_sha256,straight,curve}`. Генерирует отдельная CPU-стадия. |
| Причинный пакет | `records`: ровно 22 `{token,payload}`. `payload`: `origin:[x,y,yaw]` (мировая задняя ось), `axis:[[x,y], ...]` (минимум четыре узла, включая участок до и после начальной позы), `speed_mps`, `ego:[rear_m,front_m,width_m]`, `actors:[{id,type,pose:[x,y,yaw],size:[length,width],velocity:[vx,vy]}]` — список всех начальных акторов, ID уникальны и отсортированы. |
| Доказательство происхождения | `source_kind:"initial_map_route"`, `extractor_sha256`, `review_ref`, `records`: `{token,cache_sha256,map_id,map_sha256,initial_route_sha256,payload_sha256}`. Последнее — канонический digest объекта по `navsim_straight.digest`. Реальный внешний record `review_ref` связывает происхождение маршрута и хеши; строка в JSON сама его не доказывает. |
| Одобрение | `reviewer`, `steward` (разные лица), `review_ref`, байтовые `inventory_sha256`, `pack_sha256`, `provenance_sha256`, `template_sha256`; `runtime:{identity,gpu,gpu_capability,seed_per_arm}`, `scorer:{config_sha256,navsim_sha256,tools_sha256,python,versions}`, `code:{revision,scoped_diff_sha256,files}`, `budgets_s:{admit,smoke_predict,smoke_score,full_predict,full_score}` (положительные целые). `files` — байтовые SHA‑256 всех путей основания `route_ac_worker.FILES`. Runtime/scorer — проверенные закреплённые отпечатки, не автоматически принимаемые произвольные декларации. |

## Публикация и запуск

**Локальный PowerShell, корень проекта.** Сначала проверить `git branch --show-current`, фактические адреса `origin` (`git remote get-url --all origin` и `git remote get-url --push --all origin`) и пустой индекс `git diff --cached --name-only`. Ожидается ветка `codex/drex-drive`, согласованный GitHub `egorovyg-lab/DriveSuprim_mpailab`. Если в индексе уже есть правки или адрес другой, остановиться.

```powershell
git add -- scripts/drex_drive/route_geometry.py scripts/drex_drive/route_ac.py scripts/drex_drive/route_ac_worker.py scripts/drex_drive/run_route_ac.sh scripts/drex_drive/test_route_geometry.py scripts/drex_drive/test_route_ac.py scripts/drex_drive/ROUTE_AC.md scripts/drex_drive/CURVE_COVERAGE.md
if ($LASTEXITCODE -ne 0) { throw 'git add failed' }
git diff --cached --name-status
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'staged diff check failed' }
git diff --cached
```

Только если в diff восемь ожидаемых файлов (семь новых и одно обновление `CURVE_COVERAGE.md`), выполнить:

```powershell
git commit -m "Add archived Drex route-following A/C runner"
if ($LASTEXITCODE -ne 0) { throw 'git commit failed' }
git log --oneline origin/codex/drex-drive..HEAD
git rev-parse HEAD
```

Только если весь диапазон согласован, **пользователь вручную** выполняет `git push origin HEAD:refs/heads/codex/drex-drive`. На обоих серверных checkout получить опубликованную ревизию отдельно, fast-forward, и проверить полный SHA и дерево `scripts/drex_drive`. Не переключать рабочую копию скорера вслепую. Не включать текущие несвязанные правки README и журнала, данные, логи или артефакты. [Постоянный workflow](../../docs/workflows/RESEARCH_WORKFLOW.md).

### 1. Astra: CPU-инвентарь (маршрут для инференса не извлекает)

На **хосте Astra**, после синхронизации `/workspace/DriveSuprim`. Обе переменные вводятся внутри блока. `--out` — новый абсолютный `attempt-NNN` под уже существующим разрешённым родителем *внутри контейнера*, не внутри checkout, пакета или tools. Бюджет CPU-скана согласуется до запуска; 1800 с был лимитом предыдущего аудита, не разрешением для этой стадии.

```bash
(
  set -euo pipefail
  read -r -p 'Новая директория inventory (абсолютный путь в контейнере): ' out
  read -r -p 'Согласованный CPU-лимит в секундах: ' budget
  c="${DREX_ASTRA_CONTAINER:-egorov_drivesuprim}"
  docker exec -w /workspace/DriveSuprim \
    -e DREX_PYTHON=/opt/conda/envs/drivesuprim/bin/python \
    -e PYTHONPATH=/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1/tools:/workspace/DriveSuprim \
    "$c" bash scripts/drex_drive/run_route_ac.sh inventory --budget-seconds "$budget" \
      --package /workspace/exp_v2/drex_transfer/navsim_train_v1 \
      --source /workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1 \
      --repo /workspace/DriveSuprim --out "$out"
)
```

Нужны `inventory.json` и код `0`. Хранить на Astra; в чат достаточно статуса и SHA‑256, без токенов. Если provenance не установлен, **на этом остановиться**.

### 2. Astra: допуск и исторические проверки

Команда для **Bash внутри штатного контейнера Astra** после закрытия ворот происхождения. `STEWARDED` — утверждённый абсолютный каталог, куда оператор разрешённо установил `approval.json`, `inventory.json`, `pack.json`, `provenance.json` и идентичный архивному `template.json`. Новая `ADMIT_OUT` должна быть вне входных путей и checkout. Скрипт ничего не копирует. SHA одобрения берём из независимой записи.

```bash
(
  set -euo pipefail
  cd /workspace/DriveSuprim
  test -z "$(git status --porcelain -- scripts/drex_drive)"
  read -r -p 'Утверждённый каталог входов (в контейнере): ' inputs
  read -r -p 'Подтверждённый абсолютный путь к прямому архиву: ' archive
  read -r -p 'SHA-256 approval.json из записи допуска: ' approval_sha
  read -r -p 'ID независимого проверяющего: ' reviewer
  read -r -p 'Новый выход admission (абсолютный attempt-NNN): ' out
  src=/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1
  export DREX_PYTHON=/opt/conda/envs/drivesuprim/bin/python PYTHONPATH="$src/tools:$PWD"
  bash scripts/drex_drive/run_route_ac.sh admit --out "$out" \
    --revision "$(git rev-parse HEAD)" --diff-sha256 "$(git diff --no-ext-diff HEAD -- scripts/drex_drive | sha256sum | cut -d' ' -f1)" \
    --package /workspace/exp_v2/drex_transfer/navsim_train_v1 --source "$src" --repo "$PWD" \
    --template "$inputs/template.json" --straight-archive "$archive" \
    --inventory "$inputs/inventory.json" --pack "$inputs/pack.json" --provenance "$inputs/provenance.json" \
    --approval "$inputs/approval.json" --approval-sha256 "$approval_sha" --reviewer "$reviewer"
  sha256sum "$out/manifest.json"
)
```

Нужны `status: admitted`, число отобранных и причин отказа, байтовый pin манифеста, закреплённый до исходов. Манифест содержит допустимые начальные данные и переносится **только вручную по отдельно утверждённому маршруту Astra → МГУ270**.

### 3. МГУ270: парный инференс

Выполнять в **заранее утверждённой GPU-аллокации МГУ270** из корня проверенного checkout. Ресурсы проверяет оператор до выделения: одна GPU native BF16, runtime и GPU-модель по утверждённым отпечаткам; wall budget в манифесте, отдельные аллокации smoke/full. Скрипт не отправляет `sbatch`. Режим `full` допустим лишь после `smoke_verified`; требует байтовый pin этой отдельной квитанции. Все выходы стадий с одним basename `attempt-NNN`, но под разными родителями. `srun` запустит один процесс.

```bash
(
  set -euo pipefail
  cd "$HOME/drivesuprim"
  test -n "${SLURM_JOB_ID:-}"
  test -z "$(git status --porcelain -- scripts/drex_drive)"
  read -r -p 'Режим (smoke/full): ' mode
  read -r -p 'Абсолютный путь к допущенному manifest.json: ' manifest
  read -r -p 'Утверждённый SHA-256 манифеста: ' manifest_sha
  read -r -p 'Новый абсолютный выход инференса: ' out
  extra=()
  if [[ "$mode" == full ]]; then
    read -r -p 'Абсолютный путь к оценённому smoke score.json: ' smoke
    read -r -p 'SHA-256 оценённого smoke: ' smoke_sha
    extra=(--smoke-score "$smoke" --smoke-score-sha256 "$smoke_sha")
  fi
  rt=/scratch/pr0201/drex_runtime
  export DREX_PYTHON="$rt/venv/bin/python" PYTHONPATH="$rt/upstream"
  srun --ntasks=1 bash scripts/drex_drive/run_route_ac.sh predict --mode "$mode" \
    --manifest "$manifest" --manifest-sha256 "$manifest_sha" --out "$out" \
    --weights "$rt/models/drex-max-v1" --upstream "$rt/upstream" \
    --revision "$(git rev-parse HEAD)" --diff-sha256 "$(git diff --no-ext-diff HEAD -- scripts/drex_drive | sha256sum | cut -d' ' -f1)" \
    "${extra[@]}"
  sha256sum "$out/predictions.json"
)
```

Нужны Slurm `COMPLETED 0:0`, `predictions.json` и точный набор файлов `pairs/` вместе с его pin. Переносить их на Astra оператор может лишь по согласованному маршруту. При сбое сохранить частичные артефакты, не переотправлять job автоматически.

### 4. Astra: парный CPU-скоринг

В **штатном Astra-контейнере** после установки прореженной поставки (только манифест, квитанция и связанные парные прогнозы). Режим должен совпадать с прогнозом. CPU использует тот же исходный разрешённый template, package и tools. Корень выходов должен существовать; сам `attempt-NNN` — нет.

```bash
(
  set -euo pipefail
  cd /workspace/DriveSuprim
  test -z "$(git status --porcelain -- scripts/drex_drive)"
  read -r -p 'Режим (smoke/full): ' mode
  read -r -p 'Абсолютный манифест: ' manifest
  read -r -p 'Утверждённый SHA-256 манифеста: ' manifest_sha
  read -r -p 'Абсолютный predictions.json (с соседним pairs/): ' prediction
  read -r -p 'Утверждённый SHA-256 predictions.json: ' pred_sha
  read -r -p 'Абсолютный путь к исходному шаблону: ' template
  read -r -p 'Новый абсолютный выход скоринга: ' out
  extra=()
  if [[ "$mode" == full ]]; then
    read -r -p 'Абсолютный путь к оценённому smoke score.json: ' smoke
    read -r -p 'SHA-256 оценённого smoke: ' smoke_sha
    extra=(--smoke-score "$smoke" --smoke-score-sha256 "$smoke_sha")
  fi
  src=/workspace/exp_v2/drex_rollout_audit/rollout_audit_pool64_v1
  export DREX_PYTHON=/opt/conda/envs/drivesuprim/bin/python PYTHONPATH="$src/tools:$PWD"
  rc=0
  bash scripts/drex_drive/run_route_ac.sh score --mode "$mode" \
    --manifest "$manifest" --manifest-sha256 "$manifest_sha" --out "$out" \
    --prediction "$prediction" --prediction-sha256 "$pred_sha" \
    --package /workspace/exp_v2/drex_transfer/navsim_train_v1 --source "$src" --repo "$PWD" --template "$template" \
    --revision "$(git rev-parse HEAD)" --diff-sha256 "$(git diff --no-ext-diff HEAD -- scripts/drex_drive | sha256sum | cut -d' ' -f1)" \
    "${extra[@]}" || rc=$?
  if [[ "$rc" == 0 || "$rc" == 3 ]]; then sha256sum "$out/score.json"; fi
  exit "$rc"
)
```

`0` — стадия завершена (`smoke_verified` или `diagnostic_pass`); `3` — полный диагностический `rejected`; `2` — `incomplete`/ошибка входов. Сохранять `score.json`, парные метрики и логи в разрешённой зоне; в чат достаточно агрегатов и хешей без токенов. Стадия не запускает свежие данные.

Локальный тест: `python -B -m unittest scripts.drex_drive.test_route_geometry scripts.drex_drive.test_route_ac -v`. Проверка синтаксиса: `bash -n scripts/drex_drive/run_route_ac.sh`. Реальные кеши, обучение, GPU и Astra этим тестом не проверяются.

## Чекпойнт реализации

29 ноября 2026 г., локальный патч, не опубликован. Финальный синтетический набор `test_route_geometry` + `test_route_ac`: 9 тестов за 23,700 с, выход `0`. `bash -n` для runner и четырёх Bash-блоков выше, CLI `--help`, разбор трёх модулей по грамматике Python 3.9 — выход `0`; реального запуска под Python 3.9 не было. Повторная статическая сверка подтвердила исправление расчёта bootstrap по каждой метрике и дискретной проверки близких хорд; фактические тесты выполнил текущий владелец приёмки. Серверный `inventory` не запускался. Следующее действие оператора: проверенная публикация, затем `inventory` на Astra с отдельным CPU-лимитом. `admit` и МГУ270 остаются закрыты до подтверждения причинного маршрута и доступности прямого архива на стороне скорера.
