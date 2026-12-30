# V1 Memory Veto: доступность опыта до выбора правила

`id_coverage.census()` — локальная заготовка для описательной переписи на **старых**
1180 центрах. Не меняет выбор, ничего не записывает, не вызывает модель и scorer.
Это не протокол вмешательства и не разрешение на запуск.

**Вопрос.** В скольких случаях первый донор Current вообще содержит исходный
Top-1 DriveSuprim и в скольких — ещё хотя бы одну альтернативу из Top-5?
Если понижать можно только кандидатов с известным ID и не повышать остальные,
то без покрытия Top-1 исходный выбор останется прежним. Совместное покрытие
нужно для **сравнения двух действий у одного донора**, не для любого вето.

## Контракт

- A9.7: `solution_space.py` задаёт SHA256 `verified.json` и `index.json`.
  Из 1180 закреплённых экспортов по их SHA256 нужны абсолютные ID и исходный
  порядок по `selection_scores` (убывание, равенство — порядок экспорта).
  Проверяются `selected_local`, `baseline_id`, `final_traj` и тождество
  последовательности 40×3 для каждого повторно встреченного ID. Это проверка
  наблюдаемой части словаря, не повторный расчёт SHA всех 8192 траекторий.
- H1.1 `367493`, `66a7ca3`, полный `current`, не `linear11`. SHA256 маркера
  по контракту `6eb41e7:scripts/drivememdyn/retrieval/r1.py` закреплён в
  `id_coverage.py`. Проверяются выполнение, центры, offsets, donors, scores
  сходства; ранг по (V+D)/2, точная ничья — меньший token. Ровно 638204
  направленные пары одной команды между разными prefix, без порога или добора.
- Индекс A9.7 и `centers.jsonl` **содержат и разметку**. Читатель разбирает
  смешанные метаданные; `project` не использует поля исходов. В `coverage`
  доступны только token, prefix, команда, пять ID, множество 256 ID и проверяемые
  ранги со сходством. `scores.json` и `episode.json` не открываются.
- Ошибка контрольной суммы, размера, привязки, геометрии, состава или порядка
  пула блокирует результат. Для известного ID наличие оценок опирается на
  полноту принятого банка; сами оценки здесь не перепроверяются.

## Как читать результат

`all_centers` и `by_prefix`: `current` — число центров, `uniform_expected` —
ожидаемое число при одном равномерном выборе из того же пула, включая первого.
Сначала доля внутри каждого центра, затем сумма, **не** доля по всем парам.
Для долей делить оба числа на `centers`. При пустом допустимом пуле
`without_donor` увеличивается, все индикаторы равны нулю для обоих вариантов.
Пропуск — неизвестность, а не свидетельство плохого или хорошего действия.

| Счётчик | Что именно совпало у одного донора |
|---|---|
| `rank1`…`rank5` | ID заданного ранга есть в 256 |
| `any5`, `all5` | Хотя бы один / все пять |
| `first_and_second`, `first_and_other` | Первый со вторым / первый с любым из 2–5 |
| `same_top1` | Донор сам выбрал тот же Top-1, это подмножество `rank1` |

Это конечная перепись условно на фиксированном банке, без случайных семян
и вывода о генеральной совокупности. Разбивка на 29 prefix показывает
концентрацию; кандидаты и пары не являются независимыми наблюдениями.
Если `rank1=0` у Current, такое вето не может менять Top-1. Если совпадения есть,
это ещё не аргумент менять решение. До оценки исходов нужно отдельно согласовать
правило предупреждения, сравнение со штатным выбором, контроль доступности ID,
бюджет вреда и оценку неопределённости целыми prefix.

Локальная проверка без реальных входов из корня репозитория:
`python -B -m unittest -v scripts.drivememdyn.veto.test_id_coverage`.

## МГУ270: предварительная проверка входов

Одна команда для пользователя, только при неизменных общих входах. Не требует
checkout на сервере. Проверяет SHA256 восьми файлов (два маркера, индекс A9.7,
пять файлов H1.1) и метаданные 1180 экспортов по закреплённому индексу.
Из строк индекса нужны только источник и путь экспорта. `centers.jsonl`
хешируется как байты. Не открывает экспорты: их SHA256 и форматы проверяет
`census()` при чтении, **если** отдельно согласован расчёт. Предварительная
проверка не резервирует ресурсы и не заменяет проверку входов при расчёте.

```bash
/usr/bin/python3 -IBS -c '
import hashlib, json, os, stat
from pathlib import Path
root = Path("/scratch/pr0201/drivememdyn")
a = root / "runtime/a9-consolidated-TyZ0T4q4"
h = root / "runtime/h1-rank-audit-367493.Kyh8bfro"
left = 64 << 20
def need(ok, what):
    if not ok:
        raise SystemExit("VETO STOP: " + what)
def checked(p, pin):
    global left
    tag = p.parent.name + "/" + p.name
    need(p.resolve() == p and p.is_file(), "missing or linked " + tag)
    n = p.stat().st_size
    need(0 < n <= left, "size or read limit " + tag)
    with p.open("rb") as f:
        raw = f.read(n + 1)
    need(len(raw) == n and hashlib.sha256(raw).hexdigest() == pin, "SHA256 " + tag)
    left -= n
    print("SHA256 OK", tag, n)
    return raw
def marker(d, pin):
    m = json.loads(checked(d / "verified.json", pin))
    need(m["status"] == "PASS" and m["query_authorized"] is False, d.name)
    return m["artifacts"]
am = marker(a, "f747a89ccd4377d276e5faa418144b5d6d77304c654e9195d8c507343bc5c662")
hm = marker(h, "40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b")
need(am["index.json"] == "70b141b4bbafea2e8d204316a4f140f1b4bd335b641692123945a7e5e67ec4cd", "index pin")
idx = json.loads(checked(a / "index.json", am["index.json"]))
need(idx["query_authorized"] is False and len(idx["rows"]) == 1180, "A9.7 scope")
for name in ("execution.json", "centers.jsonl", "full-current-offsets.npy", "full-current-donors.npy", "full-current-scores.npy"):
    checked(h / name, hm[name])
total = 0
for i, row in enumerate(idx["rows"]):
    key = "export" if row["origin"] == "a8" else "score/export.json"
    p = Path(row["files"][key]["path"])
    tag = "export row " + str(i)
    need(root in p.parents and ".." not in p.parts, tag)
    try:
        s = p.lstat()
    except OSError as e:
        raise SystemExit("VETO STOP: " + tag + " errno=" + str(e.errno)) from None
    need(stat.S_ISREG(s.st_mode) and s.st_size > 0 and os.access(p, os.R_OK), tag)
    total += s.st_size
print("VETO PREFLIGHT OK sha256=8 exports_metadata=1180 export_bytes=", total)
'
```

## Один CPU-запуск V1 на МГУ270

**Правило Veto для всех команд на МГУ270.** Для фильтров `ps -u`, `squeue -u`
и `lfs quota -u` брать числовой UID текущего сеанса (`id -u` / `os.geteuid()`),
не имя, `$USER` или число из имени. `pr0201` остаётся проверкой разрешённого
логина (`id -un`) и частью закреплённых путей. Реальный и эффективный UID должны
совпадать и быть ненулевыми. При ошибке любой пробы, диагностике в stderr или
отсутствии PID самого launcher в списке `ps` — стоп, не считать ресурсы свободными.
Регрессия: `python -B -m unittest -v scripts.drivememdyn.veto.test_launch_v1`.

**Другие задания могут оставаться в очереди и выполняться.** Для Veto не нужно
отдельное окно MainResearchMVP. Slurm распределяет ресурсы, но не защищает
файлы от конкурентной записи. Дубль с именем `veto-v1`, занятый каталог,
неясность с блокировками, записью или квотой — стоп. Не отменять чужие задания.

### 1. Поставить в очередь один раз

Только оператор после проверки публикации `614d9dc`. Старые команды `bf39678`
и `8013383` не повторять. Этот блок **заменяет** передачу через
`launch_v1.py --emit`, а не даёт вторую попытку. Если другой блок ещё ждёт ввода, запуск
уже подтверждали или статус неизвестен — стоп. Не удалять и не переименовывать
`once01` даже после ошибки.

Вставить целиком в интерактивный Bash `pr0201@slurm-master01`. До подтверждения
не создаёт файлов проекта. Из GitHub в память читаются четыре файла точной
ревизии `614d9dc` без токена, клонирования или изменения рабочих копий. Сначала
проверяется SHA256 `launch_v1.py`, затем по его таблице — `solution_space.py`,
`id_coverage.py` (оба неизменны с `80e4fa7`) и `cpu_v1.py`. Вызывается исходный
`launch`, а не локальный генератор `emit`. `VETO SOURCE OK` означает только
проверку исходников, не разрешение на запись или результат расчёта.

```bash
(
set -eu
ulimit -c 0
unset SSLKEYLOGFILE
[[ -t 0 && $(id -un)@$(hostname -s) == pr0201@slurm-master01 && -z ${SLURM_JOB_ID:-} ]] || { echo "VETO STOP: use login TTY"; exit 1; }
command -v sbatch >/dev/null || { echo "VETO STOP: sbatch unavailable"; exit 1; }
/usr/bin/python3 -IBS -c '
import base64, hashlib, http.client
rev="614d9dc9a2393953be7c54f809c7dd29bb7ac9e0"
d="scripts/drivememdyn/veto/"
h=http.client.HTTPSConnection("api.github.com",timeout=15)
def get(path,pin):
    url="/repos/egorovyg-lab/DriveSuprim_mpailab/contents/"+path+"?ref="+rev
    h.request("GET",url,headers={"Accept":"application/vnd.github.raw+json","User-Agent":"veto-v1"})
    r=h.getresponse()
    if r.status!=200: raise SystemExit(f"VETO STOP: GitHub HTTP {r.status}")
    b=r.read(16384)
    if hashlib.sha256(b).hexdigest()!=pin: raise SystemExit("VETO STOP: SHA256 "+path)
    return b
m={"__name__":"veto_v1"}
try:
    source=get(d+"launch_v1.py","3c92c844e09e811e2431e9922eac0702c7762292f57fee6b1dd8302d8fc14894")
    exec(source,m)
    data={}
    for name,pin in m["FILES"].items():
        b=get(d+name if name=="cpu_v1.py" else name,pin)
        data[name]=base64.b64encode(b).decode("ascii")
except (OSError,http.client.HTTPException) as e:
    raise SystemExit("VETO STOP: GitHub "+type(e).__name__) from None
finally:
    h.close()
print("VETO SOURCE OK",rev,"sha256=4",flush=True)
m["launch"](rev,data,source)
'
)
```

Перед подтверждением проверить список процессов login, записи вне Slurm и
резервы на всех узлах. Никто не должен менять входы, окружение Python или
каталог Veto до завершения, включая ожидание в очереди. Проверка `.lock` в
корне проекта и `runtime` — только снимок существующих блокировок. Совместное
чтение закреплённых входов допустимо. При сомнении нажать Enter.

Если конфликтов нет, ввести `VETO-ONCE` в течение 90 с. После повторных проверок
эксклюзивно создаётся `runtime/veto-v1-80e4fa7-once01`. Одна отправка через
`sbatch --parsable --no-requeue`: `batch`, 1 узел, 1 задача, 1 CPU, 2048 МиБ,
без GPU, до 10 минут **после выделения**. Дождаться `VETO_SBATCH_EXIT=0`,
`VETO_SUBMITTED=<ID>` и `VETO_LOG=…`. Сохранить ID и `VETO_LAUNCH_SHA256`.
Можно закрыть терминал. **Это подтверждает отправку, а не результат.**
При обрыве, неясном ID или ошибке не отправлять повторно.

Перед CPU на узле заново проверяются SHA256 launcher, манифеста, исходников,
маркеры, блокировки, место, inode и квота. План записи: 4 каталога с корнем,
11 файлов (4 исходника, пустой `__init__.py`, `launch.json`, `submitted.json`,
`veto-<ID>.log`, `started`, `result.json`, `completed.json`). Результат до
1 МиБ, резерв 64 МиБ и 64 inode, не гарантия размера лога или доступности
места после проверок. Экспорты не копируются.

### 2. Прочитать статус и проверить результат

Только после получения ID и `VETO_LOG`. На том же login выполнить отдельный
блок. Он читает квитанцию, один раз вызывает `sacct` по ID и ничего не ставит
в очередь. Не требует повторной загрузки с GitHub.

```bash
(
set -euo pipefail
ulimit -c 0
[[ $(id -un)@$(hostname -s) == pr0201@slurm-master01 && -z ${SLURM_JOB_ID:-} ]] || { echo "VETO STOP: use login"; exit 1; }
cd -- /scratch/pr0201/drivememdyn/runtime/veto-v1-80e4fa7-once01 || exit 1
[[ -f launch_v1.py && ! -L launch_v1.py ]] || { echo "VETO STOP: launcher file"; exit 1; }
echo "3c92c844e09e811e2431e9922eac0702c7762292f57fee6b1dd8302d8fc14894  launch_v1.py" | sha256sum --check --status - || { echo "VETO STOP: launcher pin"; exit 1; }
/usr/bin/python3 -IBS ./launch_v1.py --report
)
```

`VETO NOT FINISHED` — ожидание или исполнение, не ошибка и не повод для новой
отправки. Позже можно выполнить **только блок 2**. Нет однозначной записи
`sacct` — завершение не подтверждено. При ошибке сообщить этап, ID и причину
без приватных путей. Не пересылать весь лог, JSON или список процессов.

Для принятия нужны `VETO_SLURM=<ID>|veto-v1|COMPLETED|0:0|…` и совпадение ID
и `VETO_LAUNCH_SHA256` с отправкой. Прислать вывод блока 2: он сверяет с
результатом `VETO_JOB`, `VETO_TOTALS`, 29 строк `P` без имён prefix, SHA256
в `VETO_RESULT_SHA256` и `VETO COMPLETE`, а также `VETO_CPU_EXIT=0`.
