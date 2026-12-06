# DriveSuprim R34: проверка воспроизведения NAVSIM v2

Цель — проверить **полный v2 EPDMS**, а не v1 PDMS или local PDM memory-пилота. Исторический результат — **83,0676746838 EPDMS** (шкала 0–100), ориентир после округления — 83,1. Нового серверного результата пока нет.

Используем существующие checkpoint, изображения, логи и metric cache. Не скачиваем данные, не переобучаем модель, не пересоздаём кэши и не переключаем старый серверный checkout на другую ветку. Команды ниже предназначены **для Bash на сервере с Docker**, а не для локального Windows PowerShell. Они предполагают исторический контейнер `egorov_drivesuprim` и пути из прежнего отчёта; доступность этих ресурсов должна подтвердиться проверкой.

## 1. Получить опубликованную ревизию в отдельный worktree

Выполнить на хосте, где работает контейнер. Требуется доступ контейнера к GitHub. Блок проверяет `origin`, получает только нужную ветку и создаёт отдельную рабочую копию внутри уже используемого пути репозитория. Существующую копию этой ревизии не перезаписывает.

```bash
docker exec -i -w /workspace/DriveSuprim egorov_drivesuprim bash <<'BASH'
set -euo pipefail
repo=/workspace/DriveSuprim
url=https://github.com/egorovyg-lab/DriveSuprim_mpailab.git
test "$(git -C "$repo" remote get-url origin)" = "$url"
git -C "$repo" fetch origin \
  refs/heads/DriveMemDyn:refs/remotes/origin/DriveMemDyn
rev="$(git -C "$repo" rev-parse refs/remotes/origin/DriveMemDyn)"
root="$repo/.worktrees/DriveMemDyn-${rev:0:12}"
if [[ ! -e "$root" ]]; then
  mkdir -p "$repo/.worktrees"
  git -C "$repo" worktree add --detach "$root" "$rev"
fi
test "$(git -C "$root" rev-parse --show-toplevel)" = "$root"
test "$(git -C "$root" rev-parse HEAD)" = "$rev"
test -z "$(git -C "$root" status --porcelain)"
printf 'Code: %s\nRevision: %s\n' "$root" "$rev"
BASH
```

Это detached worktree **опубликованной ревизии DriveMemDyn**, а не откат или изменение `main`. Его путь останется доступен в контейнере при прежнем bind mount родительского каталога.

## 2. Предварительная проверка — без inference и scoring

```bash
docker exec -i egorov_drivesuprim bash <<'BASH'
set -euo pipefail
repo=/workspace/DriveSuprim
rev="$(git -C "$repo" rev-parse refs/remotes/origin/DriveMemDyn)"
export NAVSIM_DEVKIT_ROOT="$repo/.worktrees/DriveMemDyn-${rev:0:12}"
export NAVSIM_EXP_ROOT=/workspace/exp_v2
export OPENSCENE_DATA_ROOT=/workspace/dataset
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
cd "$NAVSIM_DEVKIT_ROOT"
test "$(git rev-parse HEAD)" = "$rev"
bash scripts/drivesuprim/evaluation/reproduce_navsim_v2.sh check model_ckpt drivesuprim_r34
BASH
```

Если путь, checkpoint/hash, CUDA или конфигурация не прошли проверку, полный запуск не начинать: сначала разобрать конкретную ошибку. Для существующего DDP entry point используются **две GPU**; этот набор команд не обещает однопроцессный режим на одной GPU.

## 3. Полный прогон — отдельное явное действие

Только после успешной предварительной проверки. Этот блок действительно запускает inference и scoring на `navtest`, поэтому потребует времени и GPU. Не выполнять параллельно с другим тяжёлым заданием на тех же устройствах.

```bash
docker exec -i egorov_drivesuprim bash <<'BASH'
set -euo pipefail
repo=/workspace/DriveSuprim
rev="$(git -C "$repo" rev-parse refs/remotes/origin/DriveMemDyn)"
export NAVSIM_DEVKIT_ROOT="$repo/.worktrees/DriveMemDyn-${rev:0:12}"
export NAVSIM_EXP_ROOT=/workspace/exp_v2
export OPENSCENE_DATA_ROOT=/workspace/dataset
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export GPUS_PER_NODE=2
export BATCH_SIZE=1
export THREADS_PER_NODE=4
cd "$NAVSIM_DEVKIT_ROOT"
test "$(git rev-parse HEAD)" = "$rev"
mkdir -p "$NAVSIM_EXP_ROOT/drivememdyn_reproduction"
log="$(mktemp "$NAVSIM_EXP_ROOT/drivememdyn_reproduction/run-XXXXXXXX.log")"
printf 'Run log: %s\n' "$log"
bash scripts/drivesuprim/evaluation/reproduce_navsim_v2.sh run model_ckpt drivesuprim_r34 \
  2>&1 | tee "$log"
BASH
```

Исполняется существующий v2 EPDMS-launcher: R34 teacher, refinement `1 / 3 / 256`, human penalty filter включён, веса progress/TTC/LK/HC/EC = `5/5/2/2/2`. Научные определения модели и scorer не меняются.

Для нового вывода сохраняйте полный лог, напечатанную ревизию и Hydra config вместе с CSV из указанного runner-каталога. Сравнение одного среднего — необходимый ориентир, но не сертификат идентичности всего протокола. Нужно проверить полноту 12146 сцен, отсутствие пропусков, дубликатов, невалидных строк и конечность оценок. `average_all_frames` не считать отдельной сценой; использовать столбец **`score`**, а не `pdm_score`/`old_pdms`.

## 4. Проверить CSV нового или уже сохранённого прогона

Блок выполняется на Docker-хосте в Bash и запрашивает **полный путь к CSV внутри контейнера**, напечатанный runner. Не подставляет «самый новый» файл автоматически и не смешивает разные запуски.

```bash
(
set -euo pipefail
read -r -p 'Полный путь к v2 CSV внутри контейнера: ' csv
test -n "$csv"
docker exec -i -e NAVSIM_CSV="$csv" egorov_drivesuprim bash <<'BASH'
set -euo pipefail
repo=/workspace/DriveSuprim
rev="$(git -C "$repo" rev-parse refs/remotes/origin/DriveMemDyn)"
root="$repo/.worktrees/DriveMemDyn-${rev:0:12}"
test "$(git -C "$root" rev-parse HEAD)" = "$rev"
python3 "$root/scripts/drivesuprim/evaluation/summarize_navsim_v2.py" "$NAVSIM_CSV"
BASH
)
```

Для текущего launcher ожидается CSV в `${NAVSIM_EXP_ROOT}/model_ckpt/test-drivesuprim_r34-epdms/<timestamp>/`. Summary проверяет точный набор `navtest`, ровно 12146 валидных сцен, одну согласованную итоговую строку и `score` в [0,1]; печатает EPDMS на шкале 0–100 и разницу с историческим значением. `PASS` означает корректность проверенных условий CSV, не автоматическое подтверждение научной воспроизводимости.

Если сохранился CSV прежнего прогона, можно начать с этого шага после получения кода — без повторного GPU-прогона. Это повторная проверка готового артефакта, а не новый запуск модели.

## Локальная приёмка файлов

Исправлена опечатка имени checkpoint в `eval_file_epdms.sh` (`$2z` → `$2`), без изменения модели и scorer. Bash-синтаксис проверен; два синтетических регрессионных теста покрыли диспетчеризацию `check/run`, значения ключевых параметров, отказ при неверных входах и проверки CSV. Отдельная попытка настоящего runner `--cfg job` в локальном Python завершилась до композиции: отсутствует `nuplan`; зависимости не устанавливались. Реальный состав зависимостей/CUDA/данных должен подтвердиться шагом 2 на сервере. Локальные stub-тесты не являются NAVSIM benchmark.
