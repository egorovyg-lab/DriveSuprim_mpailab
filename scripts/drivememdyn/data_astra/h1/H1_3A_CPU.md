# H1.3a — компактная история и относительные взаимодействия

**Протокол до запуска.** Это две проверки фиксированного bank-only прогноза
`y=1[R256_pp>20]`, не коррекция траектории и не причинная польза памяти.
Scientist/решение пользователя уже зафиксировали дизайн. Ни query split, ни
будущие tracks, ни scorer, ни raw/offline payload не открываются.
Минимальный практически значимый эффект не согласован: runner PASS, положительная
точечная Δ или отдельный удачный срез сами по себе не означают практического успеха.

## Контроли и признаки

| Метод | Признаки | Столбцы | Источник обучения |
|---|---|---:|---|
| Acompact | взвешенная сумма 11 pooled visual + исходные 44 ego и 4 command | 560 | только собственная история |
| Crel | исходный C + пять относительных взаимодействий | 45 | обычный H1.2 Top5, реальные train-donor исходы |
| Drel0…4 | Crel с **теми же** 5 совместными перестановками `(R,baseline)` | 45 | исходный H1.2 allowed donor-context |
| A/B/C/D0…4 | исходные OOF прогнозы | — | **только сравнения после fit**, без переобучения/использования как входа |

Для visual берутся **те же** pooled FP32 векторы из неизменного
`history_features.history_features`, без дополнительной нормировки. Старый→текущий:

$$
x_{\rm visual}=\sum_{i=1}^{11}\frac{i}{66}v_i,\qquad
x_{\rm compact}=[x_{\rm visual},x_{\rm ego,44},x_{\rm command,4}].
$$

Пять добавленных столбцов, **до стандартизации**, в исходных единицах total и
R256 в п.п.; при `k<5` среднее только по реальным выбранным донорам:

$$
z_j=(S_j-\frac1k\sum_{\ell=1}^{k}S_\ell)R_{j,\rm pp},\quad
j\leq k;\qquad z_j=0,\quad j>k.
$$

Пустой Top5 даёт пять нулей, один донор — нулевое взаимодействие. `S` — total,
не V, D или стандартизованный score. Соседи, их порядок и padding не меняются.
Для Drel меняются совместно R/baseline в первых 40 столбцах и R в произведениях;
S и соседство остаются настоящими. **Нет rerank, distinct-prefix фильтра, квот,
балансировки или outcome-dependent отбора.**

### Неизменные H1.2 компоненты

`cpu_h12.py`, `h12_features.py`, `h12_metrics.py`, `history_features.py`,
`run_h12.sbatch`, `H1_2_CPU.md` и все остальные существовавшие файлы не редактируются.
Новый `h13_features.FeatureBank.context` вызывает исходный H1.2 context целиком,
получая те же B/C/E/D и trace, проверяет trace, затем преобразует только столбцы.
Total восстанавливается побитно той же формулой из сохранённых V/D первых пяти;
исходный `selected_n` задаёт непустые позиции.

Все детали см. [H1_2_CPU.md](H1_2_CPU.md): whole-prefix outer LOPO, outcome-blind
3 inner folds, исключения outer/validation/собственного train-prefix из доноров,
scales и перестановок, train-only scales/StandardScaler, C-grid
`.001,.01,.1,1,10`, L2/lbfgs, `max_iter=2000,tol=1e-6`, seed42, joint permutations
внутри map×command. Оба класса обязательны; nonfinite/nonconvergence — STOP.
Каждый новый метод и Drel repeat независимо выбирает C по pooled inner AP;
точный tie разрешается меньшим C. Acompact fit/tuning — один раз на fold и
общие **побитно одинаковые** прогнозы для `.5/.75`.

Популяции `full`, `without_sg` (центры **и доноры**), обе заранее заданные смеси
`.5/.75`, только `linear11`. Карта не вход модели и не retrieval-фильтр.
Не выбирать смесь по OOF.

## Pins, alignment и паритет

| Вход | `verified.json` SHA256 |
|---|---|
| H1.2 `/scratch/pr0201/drivememdyn/runtime/h1.2-cpu-367603.WJsJLPEY` | `50d922d406d823222db6f88e3c181c2583edc7aac410bf217b8360c8de0a0e0c` |
| Spatial `h1-spatial-367173.GG2UKmlE` | `701b29223e3eb3951b05487c2f16324bb42bd0459cf86127a0e622385c629d31` |
| A9.9 `a9-dependence-IUoXUFTu` | `9661739b838e8f4fb14bc6b5fecfe051b084ff079be52ad36d1f022b9d5c6b2f` |
| H1.1 `h1-rank-audit-367493.Kyh8bfro` | `40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b` |

1. Штатные cache loader, A9.9 authentication/join и `cpu_h12.Audit`.
2. Все семь H1.2 outputs аутентифицируются marker SHA. Исходный протокол
   сопоставляется со штатным `cpu_h12.protocol()`, execution требует clean revision
   `4b0e9453e0964dc0f0c1653aa4f4ecfb3f6549ee`, job `367603`, принятую команду
   и CPU/training flags; **все** прежние source SHA сверяются с текущими файлами.
   Поэтому изменение старых зависимостей потребует отдельного решения, не fallback.
3. H1.2 provenance точно связывается с текущими cache/A9.9/H1.1 inputs. По всем
   2141 OOF строкам проверяются порядок token, population, prefix/map/command,
   evaluation labels, покрытия методов/смесей/support, finite probabilities,
   равенство A между смесями. AP всех старых методов сверяется с pinned report.
4. Ровно 55 outer folds; исходные train/test группы и token-порядок, все inner
   validation folds и donor/query exclusions сверяются до первого estimator fit.
5. Полные исходные H1.1 outer 50/50 ранги/V/D/total заново сверяются **до обучения**:
   638204/448414 направленных пар, прежний tolerance `2e-12` abs/rel.
6. Каждый из 220 H1.2 fit-контекстов заново строится штатным builder; donor/query
   prefixes, scales/train-pair counts, joint-permutation source SHA/cells сравниваются
   с pinned trace **до fit этого контекста**. Actual trace сохраняется в folds.
   Нормировочные/model SHA H1.3a ожидаемо другие; их не сравнивают с H1.2.
7. Перед публикацией повторные проверки H1.2/H1.1/label inputs, cache stat и малых
   payload SHA, неизменности source identity, отсутствия scorer/CUDA initialization.

Никакие старые прогнозы, готовые outer ranks или labels held/validation центров
не используются как обучающие признаки. Сами labels model-train остаются
настоящими supervised targets, как в H1.2.

## Оценка, единицы и артефакты

**Основной контраст — full ΔAP Crel−C**, отдельно для каждой смеси.
Дополнительно Crel−B, Crel−Drel_mean, Acompact−A, Crel−Acompact.
Without_sg — заранее заданная проверка устойчивости. Drel_mean и legacy D_mean —
**среднее метрик отдельных repeats**, не метрики средних вероятностей.

AP/полные PR и threshold curves через штатный H1.2 scorer. 95% percentile
bootstrap: **2000 resamples целыми prefix, seed42, без refit**, одни и те же
draw-counts для всех моделей и обеих смесей данной популяции. Estimates/CI и
valid/empty draws сохраняются. Интервалы условны на готовых OOF fits; не включают
неопределённость повторного обучения. Prefix — кластер, не доказанная независимая поездка.

Описательные бюджеты считаются **по pooled OOF каждой популяции**, не по отдельным
held folds: `k=ceil(.05*N),ceil(.10*N),ceil(.20*N)`; отдельно 208 **только full**.
Выбираются ровно k центров: вероятность по убыванию, token по возрастанию при ties.
Ties не расширяют бюджет; boundary score и chosen/total tie-size сохраняются.
Это **не рабочий порог**; здесь нет budget CI или выбора лучшего бюджета.
Фиксированная `.5` остаётся только прежней диагностикой.

По всем методам/бюджетам показываются actual denominators срезов
`R>20, baseline<50, baseline=0, 0→100, baseline≥95`: full 75/61/48/20/716,
without_sg знаменатели пересчитываются. Охваченный большой regret —
сумма R центров с R>20 среди selected (п.п.) / сумма R всех таких центров.
Также сохраняются missed large regret и сумма всего охваченного R.
Это не PDM improvement и не измеренный выигрыш памяти. Good alerts — proxy
среди baseline≥95, не фактические ухудшения траектории.

| Файл | Содержимое |
|---|---|
| `oof.jsonl` | только новые прогнозы, один на центр/population/mixture/model; labels только evaluation; support |
| `folds.jsonl` | inner/outer folds, фактические исходные контексты, H1.2 parity, normalizer/fit SHA, C-grid/AP/выбранный C |
| `report.json` | протокол/pins, AP/PR, curves/cohorts, paired CI, budgets и mean repeat metrics |
| `report.html` | автономный HTML/SVG, PR/CI, срезы/бюджеты/охваченный R и provenance, без CDN/сети |
| `summary.txt` | краткая сводка AP, top10%, paired Δ |
| `execution.json`, `provenance.json` | revision/dirty/source SHA, команда, окружение/packages, Slurm/resources/time/exit, все входы |
| `verification.pending.json` → `verified.json` | SHA всех семи outputs, marker последним, atomic no-clobber после fsync |
| `failure.json` | ошибка на принятом output path; ненулевой exit, нет принятого marker |

Resume/overwrite нет. Подмена pin, несовпадение протокола/входов/контекстов,
неполное OOF, невозможные scales/classes или fit failure — STOP, без fallback.

## Вычисления и normal entry

Пространственные признаки обрабатываются одним прежним streaming pooling-проходом;
после compact-преобразования большая A-матрица не сохраняется.
H1.2 retrieval builder вызывается один раз на fit-контекст, общий для обеих смесей,
всех C и Drel repeats. Дополнение — O(N×5) на контекст, компактное A O(N×11×512).
Временные старые B/C/E/D строятся для точного переиспользования исходного builder,
но **не обучаются**. Старые A/B/C/D только читаются после fit для сравнений.
Реальное время/RAM H1.3a ещё не измерены.

Launcher: **один узел/одна задача/ровно 8 CPU/64G/6h**, максимум 8 outer workers,
один поток BLAS/OpenMP, общий `h1-cpu.lock`, без GPU, affinity/node pin и установок.
Production требует Python3.9 и чистый принятый checkout. Только после приёмки
Orchestrator/пользователем, **не запускалось исполнителем**:

```bash
sbatch --parsable scripts/drivememdyn/data_astra/h1/run_h13.sbatch
```

Для приёмки будущего запуска: `COMPLETED 0:0`, `RUN_DIR`, `H1.3a H1.1 PARITY PASS`,
`H1.3a H1.2 INPUT/OOF/FOLD PASS`, все folds с context parity PASS,
`H1.3a CPU PASS`, `VERIFIED_SHA256`, аутентифицированные семь outputs.
Затем обсуждать Δ/CI и tradeoff, не приравнивать engineering acceptance к H1 PASS.

## Локальные проверки

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -m unittest discover -s scripts/drivememdyn/data_astra/h1 -p 'test_cpu_h13.py' -v
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -m unittest discover -s scripts/drivememdyn/data_astra/h1 -p 'test_*.py' -v
bash -n scripts/drivememdyn/data_astra/h1/run_h13.sbatch
git diff --check
```

`test_cpu_h13.py`: формулы/направление времени, unchanged ego/command, raw total,
padding/empty/singleton, первые 40 столбцов и пять permutations/trace в точности
H1.2, outer/validation/own-prefix isolation, without_sg symmetry, compact fit
один раз, serial/parallel bit parity, bootstrap 2000 paired identical Δ,
Drel mean **не ensemble**, ties/undefined cohorts, Python3.9 AST, marker-last и
CPU launcher. Полный synthetic normal entry сначала действительно запускает
H1.2, затем H1.3a с его marker/protocol/OOF/folds; cache loader, A9.9 join, H1.1
integrity/parity, пять permutations, три inner folds, L2 и отчёты настоящие.
Для размера заменены allocation/output/frozen guards, pooling на `[16,5680]`
engineering-матрицу, C-grid на один C; H1.3a bootstrap 17. Production SHA источников
синтетического H1.2 представлен одним настоящим исходником. Тесты corruption и
семантических protocol/revision/provenance ошибок не пропускают обучение/marker.
Реальная spatial форма/численная logistic L2 проверяются прежними тестами.

Это **инженерная синтетика**, не результаты H1.3a на банке, не реальный Python3.9
или Slurm-тест.

### Локальная сверка настоящего pinned H1.2

В соседнем checkout обнаружена уже загруженная копия
`../mighty-pixel/exp/drivememdyn/h1.2-cpu-367603/`; сети не было.
Аутентификация marker/семи outputs, протокола, revision/job/command, исходных
AP и структуры **2141 OOF / 55 folds / 220 contexts** прошла локально.
Cache/A9.9/H1.1 данные при этой проверке не переаутентифицировались:
provenance брался из pinned artifacts, labels сверялись с OOF, не с исходным банком.

В Windows `replay_temporal.py` имеет `i/lf w/mixed`; его raw SHA не совпадает с
production source SHA. Локальная read-only сверка отдельно проверила SHA после
CRLF→LF (`bc21294e4ce61851980d835ac58505a6d0bd61fbe8aa358086b3830d8c3e30eb`).
Остальные исходники совпали побайтово. **Production runner намеренно не
нормализует исходники** и при таком checkout остановится. Ни один старый файл
не изменён. Лог с этой явной оговоркой:
`C:\Users\Colorful\AppData\Local\Temp\opencode\h13-pinned-h12-local-20261220.log`.

### Наблюдавшиеся проверки 20.12.2026

| Проверка | Наблюдение |
|---|---|
| Win CPU Python3.13.14; NumPy2.2.3 / SciPy1.15.2 / sklearn1.6.1 / torch2.6.0+cu126 | локальная среда, не production3.9/sklearn1.2.2; CUDA не использовалась |
| `python -B -m unittest discover -s scripts/drivememdyn/data_astra/h1 -p 'test_*.py' -v` с указанными CPU env | **68/68 PASS**, 90.454 s, exit0; включает все 10 новых тестов |
| Новый полный normal-entry synthetic H1.2→H1.3a | PASS; 5 repeats/3 inner folds, 30 OOF, 15 outer folds, 4 population/mixture results; corruption/semantic failure STOP |
| Python3.9 grammar `ast.parse(feature_version=(3,9))` | PASS для пяти новых `.py`; не тест runtime3.9 |
| `wsl --exec bash -n /mnt/c/Users/Colorful/.local/share/opencode/worktree/93edc9/data-astra/scripts/drivememdyn/data_astra/h1/run_h13.sbatch` | exit0 |
| `git diff --check`; каждый новый файл `git -c core.autocrlf=false diff --no-index --check -- /dev/null <file>` | нет whitespace diagnostics |
| `git diff --name-status`; `git diff --cached --name-status` | пусто: старые файлы неизменны, index пуст |
| revision / dirty | `DriveMemDyn-DataAstra` HEAD `4b0e9453e0964dc0f0c1653aa4f4ecfb3f6549ee`; только 7 новых task-owned untracked файлов |

Полный локальный лог:
`C:\Users\Colorful\AppData\Local\Temp\opencode\h13-full-tests-20261220.log`.
Первый targeted-прогон 9/10 PASS выявил ошибку тестовой проверки (портили final
контекст, но ожидали STOP до первого inner fit); тест исправлен на первый inner
контекст. Последующий полный suite **68/68 PASS** включает исправленную проверку.
Ни network/server/submit, ни stage/commit/push/STATE не выполнялись.

Ограничения: на настоящих cache/labels H1.3a не обучался; реальный повторный
H1.1 rank parity и H1.2 numerical context parity, runtime3.9, окружение/Slurm,
время/RAM и научные результаты H1.3a **не проверены**. Их runner проверяет
fail-closed на будущей normal entry. Локальная source-EOL оговорка выше остаётся;
старые файлы намеренно не исправлялись.
