# DriveMemDyn Temporal — 23.12.2026

## ACTIVE CHECKPOINT
- 25.12.2026 · Temporal `2d5baae` · [T1](T1_RECENCY.md) job 379460 завершён по sacct и логу пользователя, не повторять. Преимущество Recent по заданному критерию не поддержано; Distant чаще даёт сигнал и на крупных, и на baseline≥95. Не выбирать победителя. Перед использованием серверных выходов проверить `verify` по SHA ниже.
- Далее T2 v1: парная Δ согласованности S5 Linear11−Current из **готовых** рангов 367493, без пересчёта H1. Протокол ниже. MainResearch `d310270`, Risk `d76dfa5` (см. `docs/drivememdyn/risk/{S5,E9_4_RESULT}.md` в Risk). Новый расчёт не запущен. T3/T4 условны; 10 с отложены. Перед T5 зафиксировать протокол и получить допуск Core. Новые 1847 до завершения H1 не доноры, затем банк 3027. Внешняя query закрыта.

@dep WAIT Temporal-T2-S5-v1 Core | локальный анализ S5 на старых 1180 | Подтвердить разрешение использовать переданные H1.1 367493 marker 40ba5774… centers и full-{current,linear11}-{offsets,donors,scores} для парной Δ S5 50/50 и сообщить, если контраст уже посчитан. Только путь и ограничения, без запусков, новых данных и query.

## RESEARCH HISTORY

### T1 — результат и переход к T2

Пользователь: `sacct` и `runtime/temporal-h1-379460.log`, МГУ270, 4 CPU, 63 с, batch MaxRSS 633700K, COMPLETED 0:0, launcher exit=0, CPU PASS. Команда из принятого checkout `sbatch --parsable scripts/drivememdyn/temporal/run_temporal.sbatch 2d5baaeef95f9b9d0a41bd8d1f2ac746f5859194`. `RUN_DIR=/scratch/pr0201/drivememdyn/runtime/temporal-h1-379460.p9kXSe5h`, `verified.json` SHA256 `7c00f9270a884a33fef80021f87ee0120844ee86cb801c8ef4522aa0513c04a7`. Реальный паритет Recent прошёл встроенную проверку; численный максимум Δ, точная среда, узел и SHA payload отдельно не прочитаны. Детерминированно, без обучения, нового scorer или подбора. H1 v1, 50/50, LOPO, локальный R256_pp.

| Срез / когорта | n | Recent | Uniform Past | Distant | Recent−Distant: появилось / исчезло | Δ п.п. | исключать по 1 prefix, п.п. |
|---|---:|---:|---:|---:|---:|---:|---:|
| full все |1180|208|224|234|—|—|—|
| full R>20 |75|26|30|32|4 / 10|−8.00|−9.86…−5.77|
| full b≥95 |716|82|91|95|22 / 35|−1.82|−2.04…−1.58|
| без SG все |961|122|123|138|—|—|—|
| без SG R>20 |34|7|8|10|1 / 4|−8.82|−13.33…−3.33|
| без SG b≥95 |669|65|66|73|24 / 32|−1.20|−1.45…−0.77|

`continue_recency_check=False`; `review_tradeoff=False` относится только к росту сигналов у Recent. Исключения prefix — чувствительность фиксированных исходов, не CI. Для Recent−Uniform Past без SG на крупных диапазон −6.67…+3.33. Веса меняют и калибровку динамики; не вывод о бесполезности последних кадров.

T2 v1 до расчёта: та же `full` 50/50, S5 = пятый total. Внутри `(prefix,map,command)` сравнить R>20 и ≤20, меньший S5 у первого = 1, ничья = ½. Проверить 1757 пар, 31/79 смешанных ячеек, 20/29 информативных prefix и совпадение Linear11 с Risk. Основное — среднее парных разностей по равновесным информативным prefix. Как Risk `s5.py:concordance`, общие 2000 bootstrap-выборок целых prefix из всех 29, seed 42, 95% percentile для Δ; диапазон удаления одного информативного prefix. Нижняя граница >0 поддержит преимущество истории на v1, верхняя <0 — Current, иначе неопределённость. Уже известны Linear11 v1 и агрегаты E9.4; не подбирать веса. Проверка 1847 отдельно.

### Подготовка T1 (исторический статус до запуска)
- 25.12.2026 · Temporal · [T1 — давность прошлого](T1_RECENCY.md): текущий кадр 11/66, Recent / Uniform Past / Distant. Uniform всех 11 остаётся MSU. С разрешения пользователя опубликованы `5ad6517` + `2d5baae`; `ls-remote` подтвердил `origin/DriveMemDyn-Temporal` = `2d5baaeef95f9b9d0a41bd8d1f2ac746f5859194`. Core обновился до `d2cb783` (E9, тот же spatial 367173), агент и H1 без изменений, DataAstra `7f1d938`. Далее пользователь запускает sbatch с полным SHA на МГУ270; ждать JOB/лог и внешний exit, не повторять. GPU/query не разрешены.
- Проверено: 8/8 `python -B -m unittest discover -s scripts/drivememdyn/temporal -p 'test_cpu_temporal.py' -v`, `bash -n`, `git diff --cached --check` PASS. Синтетический паритет H1.1 Δ=0, 24/12 направленных пар. Реальный report 367493 совпал с h.protocol() и marker provenance, не весь серверный набор доступен. Исправлены знак контрастов, диапазон исключения prefix, решение и SHA guard; повторное ревью Critic без блокеров. Проверить реальные inputs, runtime, Slurm exit и parity по протоколу, научного результата пока нет.

- Локальные Git refs: Core `DriveMemDyn@9f17815` (merge-base `8223342`, 53/6 уникальных коммитов Temporal/Core), DataAstra `7f1d938` (общая база `1e80635`). Дерево `navsim/agents/drivememdyn` совпадает с Core (`13bc1e41`); `scripts/drivememdyn/data_astra/h1` совпадает с DataAstra (`7b939318`), отсутствует в Core. Перед реализацией, расчётом и передачей заново сверить SHA, затронутые интерфейсы и входы. Передавать только изменения Temporal с явной ссылкой на H1, проверкой на целевом Core и перечнем зависимостей, не всю историю ветки.
- E5: `7f1d938:scripts/drivememdyn/data_astra/expansion_pack.py`, `9f17815:scripts/drivememdyn/{e6_transfer.py,e73/README.md}`. Контракт index `df711900…`, marker `58996125…`: 1847 history_5, 1789 history_10_paired, не 1799 independent. Это кандидаты вне старых 1180, не принятый банк. Реальные payload, результаты и допуск Core не проверены.
- Предложение: сначала без исходов проверить общий token, совпадение последних 11 из 21 frame IDs, время, prefix, команды и одинаковые множества доноров. Только после допуска Core и проверки признаков/исходов: парные 5с/11 против 10с/11 (шаг 2 по индексам), затем 10с/21. Отдельно проверять выравнивание: перестановка прошлого только донора при фиксированном текущем кадре требует cross-time сходств; это не штатный H1. Не дублировать извлечение или uniform MSU.

## Принятые передачи 24.12.2026

- Temporal-H1-ref-v1 — `mighty-pixel/docs/drivememdyn/STATE.md#temporal-h1-ref-v1`, `exp/drivememdyn/h1-rank-audit-367493.Kyh8bfro/` у Core. Проверены SHA `rank_audit.py` @ `66a7ca3` (без изменений здесь), marker `40ba577422707660dd7ead198e3c7604d9816278b1894e4c7095e39e762db78b` PASS, 16/16 локальных из 21 payload, включая report. Серверный exit отдельно не проверен. Any-Top5 ungated на R256_pp>20, current→linear11: 50/50 V/D full 23→26 из 75, без SG 10→7 из 34; на baseline≥95 соответственно 104→82 из 716 и 62→65 из 669. Локальная диагностика 75/25 `h1_ablation.json` SHA `25d3a3fdb123a0b07cec4b500f794f5260ba242d3fe228f9b9d04fcc70d86ca9` Vva сверена; исходник расчёта отличается от текущего. Временной uniform не вычислен: uniform в отчёте — случайные доноры. Для новых весов нужны покадровые данные `h1-spatial-367173.GG2UKmlE`, не агрегаты H1.1.
- Temporal-E5-paired-v1 — `7f1d938:docs/drivememdyn/STATE.md:32–34`, PASS Astra. Сверены SHA кода `expansion_pack.py` @ `7ed5d31` (`6312da63…`), проверки парности и pins с Core E6: index `df711900465445a6456634483a225a84e29a5d899fbbc1c5b0d5c624fc93ba39`, verified `58996125e3845930df1571117222a3f6176c0206e4d8b19c79d168cf828a765e`. Только контракт candidate_only, не проверка копии МГУ270 и не допуск в банк.

Владелец: Temporal, ветка `DriveMemDyn-Temporal`, база H1 `1e80635`. Общий STATE — исторический. Писать только в `docs/drivememdyn/temporal/`, `scripts/drivememdyn/temporal/`, `navsim/agents/drivememdyn/temporal/`. TMB, визуализатор, текущая абляция uniform и итог H1 остаются у MSU.

Вопрос: помогает ли временная структура, а не только число наблюдений? Начать с `scripts/drivememdyn/data_astra/h1/GPU_STAGE.md` и `H1_1_RANK_AUDIT.md`. Банк v1: 1180 эпизодов, 29 prefix. По сводке MSU 367173/367493 Any-Top5 75/25 текущий кадр → linear11: крупных 18→27 full, 11→9 без Singapore. Бюджеты различаются, общий эффект не доказан.

Не менять архитектуру самостоятельно. Не дублировать извлечение данных, query закрыт. Локально / МГУ270 CPU; GPU только после отдельного решения пользователя.
