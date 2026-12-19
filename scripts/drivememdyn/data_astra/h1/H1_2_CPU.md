# H1.2 — CPU risk runner A–E

**Протокол до реального запуска.** Проверяем прогноз `y=1[R256_pp>20]` на
фиксированном банке, не коррекцию траектории и не причинный эффект памяти.
Query split, будущие tracks, scorer, raw/offline payload и GPU не используются.
Synthetic ниже — исключительно инженерные проверки.

## Зафиксированная схема

| Метод | Признаки | Размер |
|---|---|---:|
| A | существующий `history_features`: 11×512 pooled normalized patches, 11×4 ego, current command 4 | 5680 |
| B | первые 5 V, 5 D; mean/std/min/max V,D,total; gaps total 1–2/1–5; unique prefix, HHI; pool_n, selected_n, available | 29 |
| C | B + первые пять R (п.п.), mean/std/min/max R, число baseline≥95, число R>20 | 40 |
| D0…D4 | C, но **совместно** переставленные `(R256_pp,baseline_pp)` только разрешённых доноров, внутри map×current command | 40 |
| E | C по первым пяти **разным prefix**, тот же состав/размер признаков | 40 |

Первые пять или все доступные, если их меньше. Недостающие позиции — нули;
`selected_n/available` отличают отсутствие донора от нулевых значений. Пустая
выдача не удаляет центр: логистическая модель всё равно даёт прогноз по
нулевому retrieval-вектору. В отчёте отдельно prediction coverage и retrieval
coverage/full_top5. Это не жёсткое воздержание и не правило запрета вмешательства.

Без балансировки, квот, outcome-dependent отбора/порогов. Карта не вход модели
и не retrieval-фильтр: только для симметричного without_sg и перестановок.
Совместимость — одинаковая текущая команда, другой prefix. Только `linear11`;
обе заранее заданные смеси V/D 50/50 и 75/25, full и without_sg. Не выбираем
лучшую смесь по OOF. Total descending, token ascending при точном tie.

### Изоляция всех уровней

```text
outer:  held prefix  ──────────────────── только OOF/evaluation
        train prefixes
          inner: validation prefixes ──── только inner OOF для C-grid
                 fit prefixes
                   строка fit-prefix p:
                     donors = fit-prefixes \ {p}
                     scales = только eligible donor-train × donor-train
                     permutations = только эти donors
          standardizer/model fit = строки inner fit
          выбор C = pooled inner OOF AP
        final standardizer/model fit = outer train
        final train-строка p: donors/scales/permutations = outer train \ {p}
        outer test: donors/scales/permutations = outer train
```

Свой prefix обучающей строки исключается **даже из retrieval scales**. Это
строже минимального исключения из доноров. Scales σ²v,σ²a — отдельные медианы
linear11-взвешенных квадратов расстояний по допустимым неупорядоченным
train-train парам, без внешнего/валидационного/собственного prefix. Сходство
динамики — exp по каждому кадру, затем взвешенное время; не exp от среднего.
Нулевой/нечисловой масштаб или отсутствие train-train пар останавливает запуск.

Внутренние 3 folds: whole-prefix, без исходов; группы по убыванию числа строк,
ties лексикографически; очередная группа в самый маленький fold, ties по номеру.
Все методы используют те же folds и сетку `C = .001,.01,.1,1,10`.
`StandardScaler` fit только на соответствующих model-train строках; zero variance
scale=1. Логистическая L2, `lbfgs`, unpenalized intercept, `class_weight=None`,
без sample weights, `tol=1e-6,max_iter=2000`. В каждом методе/повторе независимо
выбирается максимальная pooled inner-OOF AP; при точном tie меньший C.
Один класс в любом model fit, nonconvergence или nonfinite — STOP, без fallback.
A обучается один раз для обеих смесей; его OOF прогнозы побитно одинаковы.

Перестановки D: 5 полных отдельных обучений/подборов, seed42. Стабильный
`random.Random(SHA256(JSON([42,"h12_joint_outcomes",population,
sorted_allowed_prefixes,repeat])))`; разделители JSON `(',',':')`. Индексы и
ячейки map×command сортируются. Исходы `(R,baseline)` двигаются одной парой,
собственные model targets остаются настоящими. Один allowed donor-context
имеет одну assignment на repeat, общую для его строк и обеих смесей.
Разные allowed-контексты имеют разные перестановки; глобальное сохранение
исходов между контекстами не заявляется. Размеры/constant cells, SHA таблицы
source indices и точные donor-prefixes сохраняются в `folds.jsonl`.

D оценивается по каждому fit отдельно; `D_mean_metrics` и основной контраст
C−D — **среднее метрик**, не метрики усреднённых вероятностей. Нет привилегированного
ensemble для D. У всех D тот же внутренний подбор, нормировка и модель.

## Проверки входа и паритет H1.1

Только штатный `gpu_stage.load_cache` и существующие
`cpu_pilot.authenticate_labels/join`; frozen 1180 центров, 9652 кадров,
319102 неупорядоченные пары, 29 prefix, когорты 1180/75/61/48/20/716.
Without_sg симметрично удаляет и центры, и доноров; 961/34/24/15/…/669, 26 prefix.

| Вход в `/scratch/pr0201/drivememdyn/runtime/` | pinned verified.json SHA256 |
|---|---|
| `h1-spatial-367173.GG2UKmlE` | `701b29223e3eb3951b05487c2f16324bb42bd0459cf86127a0e622385c629d31` |
| `a9-dependence-IUoXUFTu` | `9661739b838e8f4fb14bc6b5fecfe051b084ff079be52ad36d1f022b9d5c6b2f` |
| `h1-rank-audit-367493.Kyh8bfro` | `40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b` |

H1.1 проверяет свой принятый protocol, execution, provenance и его точную
связь с GPU/A9.9 payloads. Читаются только report/execution/provenance,
centers.jsonl и full/without_sg linear11 offsets/donors/scores NPY, без pickle.
**До обучения** заново считаются все обычные outer 50/50 ранги:
полное совпадение ID/порядка и V/D/total в tolerance `2e-12` abs/rel, не только Hit@5.
638204/448414 направленных пар; любое отличие — STOP.
H1.1 массивы **никогда не используются** как обучающие/inner признаки.
H1.1 current и per_query пилота не читаются. Старые исходы не пересчитываются.

Spatial maps проходят штатный hash/нормы loader и затем один pooled A-проход;
огромный `[centers,11,C,H,W]` не материализуется. На выходе stat всех исходных
файлов и повторный SHA реально использованных небольших payloads, label Reader
recheck, H1.1 NPY/JSON recheck, неизменность source identity. Maps второй раз
не хешируются. Модель/scorer imports и инициализация CUDA запрещены.

## Оценка и артефакты

Главное — OOF AP и полные PR-кривые, paired C−A/C−B/C−D/E−C. **Рабочая точка
не выбирается.** `0.5` — заранее зафиксированная диагностика, не рекомендация
для deployment. Все когорты: all, R>20, baseline<50, baseline=0, 0→100,
baseline≥95. Знаменатели пересчитываются без SG, не копируются 75/61/48/20.

* `oof.jsonl`: ровно один прогноз на центр/популяцию/метод/смесь, prefix, labels
  только для evaluation, retrieval selected_n; отсутствие доноров явно.
* `folds.jsonl`: внешние/внутренние группы, разрешённые donor-контексты, scales,
  permutation source SHA/cells; нормировочные SHA, inner AP по C-grid,
  выбранный C, final convergence/коэффициент SHA/intercept.
* `report.json`: AP/PR, для **каждого уникального score-порога** счётчики TP,
  alerts, good alerts, missed large regret и знаменатели по всем когортам;
  recall=TP/positives, precision=TP/alerts. Отдельно подробные метрики при 0.5,
  prediction/retrieval coverage, full_top5, доверительные интервалы и контрасты.
* `report.html`: автономный HTML/SVG, PR-кривые с осями, таблицы AP/CI,
  75/61/48/20, good alerts, missed R, paired Δ/CI; внешних JS/CDN нет.
* `summary.txt`: короткая сводка; `provenance.json` и `execution.json`:
  SHA входов/исходников, revision/dirty, команда, Python/package versions,
  host/job/allocation/workers/RSS/wall/exit_status.
* `verification.pending.json`, затем атомарный no-clobber `verified.json`
  **последним**, после fsync и SHA всех outputs. Ошибка: `failure.json`,
  ненулевой exit, нет принятого marker. Resume/overwrite не предусмотрены.

Missed regret — **сумма R центров с R>20 без тревоги**, в п.п., не изменение
PDM и не измеренный выигрыш от памяти. Good alerts — proxy-тревоги среди
baseline≥95, не фактические ухудшения траектории.

95% percentile bootstrap: **2000 resamples целых prefix**, seed42,
одни draw-counts для всех моделей/контрастов данной популяции; без refit.
AP считает ties совместно. Сохраняются estimate, CI, valid/empty draws,
включая отсутствие denominator precision/recall. Для D средние считаются
по отдельным repeat-метрикам и тем же bootstrap draws.
Интервалы условны на готовых OOF fits; не включают training uncertainty.
Prefix — кластер, не доказанная независимая физическая поездка.
Не выбирать победителя по нескольким срезам/смеси; PASS runner не означает H1 PASS.

## Вычисления и запуск после приёмки

Внутренние retrieval-признаки строятся **один раз на fit-контекст**, а не на
каждый C/метод/повтор. Pair distances, V и weighted distances общие.
Один проход одновременно строит обе смеси и D-повторы, final A общий.
Ранжирование O(Q·P_local log P_local) на контекст, масштабы O(P) на разрешённый
donor-set, без рекурсии LOPO внутри inner folds и без scorer. В памяти только
готовая A `[N,5680]`, малые признаки B–E и pair arrays; mmap пространственных
карт освобождается до обучения. На реальных данных время ещё не измерялось.

Launcher: 1 node/1 task, **8 CPU/64G/6h**, максимум 8 параллельных outer folds,
BLAS/OpenMP строго по одному потоку. Guard допускает 1…64 CPU (workers≤8),
без pin/affinity/GPU и без автоматического изменения окружения.
Общий с H1 CPU lock; никаких дополнительных процессов/GPU/scorer.
Зависимости уже в проекте: NumPy, SciPy, scikit-learn (`requirements.txt` 1.2.2).
Проверка imports до дорогостоящего чтения cache; **ничего не устанавливает**.

Только пользователь запускает из **принятого чистого** checkout; текущие
untracked изменения этот production guard намеренно не пропускает:

```bash
sbatch --parsable scripts/drivememdyn/data_astra/h1/run_h12.sbatch
```

Далее: sacct `COMPLETED 0:0`, `RUN_DIR`, строка `H1.2 H1.1 PARITY PASS`,
`H1.2 CPU PASS`, `VERIFIED_SHA256`, summary и локально report.html.
Не submit/push из синтетических тестов.

## Локальная приёмка

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -m unittest discover -s scripts/drivememdyn/data_astra/h1 -p 'test_cpu_h12.py' -v
python -B -m unittest discover -s scripts/drivememdyn/data_astra/h1 -p 'test_*.py' -v
bash -n scripts/drivememdyn/data_astra/h1/run_h12.sbatch
git diff --check
```

Изоляция проверяется adversarial изменением внешних/валидационных labels/ego/
history и собственных исходов обучающего prefix; B инвариантен ко всем исходам.
Проверяются joint permutations/cells/sources, разные prefix E, scales/parity,
нормировка train-only, градиент L2 у сходящегося logistic fit, nonconvergence,
ties/zero-weight bootstrap AP против явного resampling, undefined cohorts,
identical paired deltas (2000 draws), побитный serial/parallel parity outer folds,
marker-last/corruption, CPU guards и AST Python 3.9.

Полный synthetic `run()` использует **настоящий** pinned `gpu_stage.load_cache`,
A9.9 Reader/join и H1.1 NPY integrity/parity, затем настоящие модели/inner tuning/
OOF/отчёт/marker. Для маленького размера заменены только allocation/output/
frozen-count guards, A pooling на инженерную `[16,5680]` матрицу, сетка на два C,
inner folds на 2, D repeats на 2, bootstrap на 17. Пространственная A-форма/
pooling отдельно проверяются существующим `test_history_features`. Это не
проверка production данных, Python 3.9, окружения МГУ или реального H1.1 паритета.

### Наблюдавшиеся проверки 19.12.2026

| Проверка | Наблюдение |
|---|---|
| Win CPU Python 3.13.14, NumPy 2.2.3, SciPy 1.15.2, sklearn 1.6.1 | локальное окружение, не production 3.9/sklearn 1.2.2 |
| `python -B -m unittest discover -s scripts/drivememdyn/data_astra/h1 -p 'test_*.py' -v` | **58/58 PASS**, 42.286 s |
| Новый `test_cpu_h12.py` внутри suite | **13/13 PASS**, включая normal `run`, integrity/corruption и serial/parallel |
| AST `feature_version=(3,9)` | PASS для четырёх новых Python-файлов |
| `wsl --exec bash -n /mnt/c/Users/Colorful/.local/share/opencode/worktree/93edc9/data-astra/scripts/drivememdyn/data_astra/h1/run_h12.sbatch` | exit 0 |
| tracked `git diff --check`, index inspection | без замечаний, index пуст |
| Все 6 новых файлов, `git -c core.autocrlf=false diff --no-index --check -- /dev/null <file>` | нет whitespace diagnostics; no-index exit 1 из-за наличия добавлений |
| Ветка / базовый HEAD | `DriveMemDyn-DataAstra` / `c3dd15d`, шесть task-owned untracked файлов |

Полный локальный лог (не версия научных данных):
`C:\Users\Colorful\AppData\Local\Temp\opencode\h12-full-tests-20261219.log`.
Исходные принятые файлы не изменены; без stage/commit/push/submit и без STATE.
Реальный H1.1 parity, production зависимости/время/RAM и научные результаты
**не проверены**. Допуск к обучению на реальном запуске всё равно fail-closed.
