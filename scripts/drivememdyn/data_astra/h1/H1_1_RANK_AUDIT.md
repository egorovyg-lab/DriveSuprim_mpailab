# H1.1 — описательный аудит всего ранжированного списка

Отдельный entry point; существующие H1 файлы не меняются. Это **опыт донора**,
не выигрыш запроса, не моделирование коррекции и не доказательство эффекта памяти.
Без query split, `offline_only`, модели, scorer, GPU, новых зависимостей или
подбора параметров. Synthetic — только инженерная проверка.

## Зафиксированный протокол / приёмка

Используются `cpu_pilot.py` и нормальный `gpu_stage.load_cache`:

* spatial cache `h1-spatial-367173.GG2UKmlE`, marker SHA
  `701b29223e3eb3951b05487c2f16324bb42bd0459cf86127a0e622385c629d31`;
* A9.9 `a9-dependence-IUoXUFTu`, marker SHA
  `9661739b838e8f4fb14bc6b5fecfe051b084ff079be52ad36d1f022b9d5c6b2f`;
* CPU pilot `h1-cpu-367187.49PJj7FL`, marker SHA
  `fcd37141c6c3c6b912e2d274aebf245b66cc65c4c08b86e23f383c9ad81142ec`.

Все корни — `/scratch/pr0201/drivememdyn/runtime/`. Проверяются SHA marker,
payloads и provenance-привязки. `folds.jsonl` и `per_query.jsonl` пилота читаются
**потоково**, с SHA до и во время чтения и повторной проверкой перед публикацией.
Историческое имя `per_query.jsonl` здесь означает OOF центры **банка**, не query split.
Report/provenance/execution пилота также проверяются. Неиспользуемые
summary/per_prefix пилота не читаются. Крупные spatial maps проверяет только
штатный loader, затем mmap освобождается; на выходе — stat всех файлов и
повторный SHA малых реально используемых payloads. Источник должен быть неизменен.

Сохраняются LOPO целыми prefix, train-only scales отдельно для fold/window/
популяции, 50/50 visual/dynamic, `linear11` и `current`, full и **симметрично**
without_sg (query-центры банка И доноры). Никаких новых retrieval фильтров:
одинаковая текущая команда, другой prefix. Карта только для среза.
Полный ungated список — **638204 / 448414 направленных пар на каждое окно**.
Ранг total descending, token ascending при точном tie. Исходы используются
после ранжирования. Для `.4..9` фильтр включительный, сохраняет тот же порядок.

STOP без verified marker при любом нарушении: размеры/связи данных, fold scales,
top5 IDs/visual/dynamic/total/n/k/исходы/взвешенные прогнозы двух fixed modes
и **все** retrieval metric trees Top1/Top5 всех 37 joint gates не совпали с пилотом.
FP64 tolerance `2e-12` absolute/relative — только численная проверка, не порог поиска.
Случайные/переставленные контроли пилота не пересчитываются: H1.1 использует
точное ожидание равномерной перестановки **того же n,m**, без Monte Carlo.

Метрики: n, m доноров с `R256_pp>20`, первый положительный ранг и `rank/n`;
отсутствие поддержки отдельно от пустого списка. Для всех целых k и отдельно
1/3/5/10/20/50/100/all: **any-hit**, среднее число/доля положительных доноров,
тревоги на baseline>=95, накопленный охват суммы R **центров с R>20**.
`k` обрезается до n, `all` — индивидуальный полный список. Пустой список:
hit/count=0, fraction=null. hit/coverage знаменатели включают всех центров,
доля доноров — только n>0 (знаменатель записан). R coverage не является gain.

Ожидание hit: `1-C(n-m,k)/C(n,k)` через устойчивый log-survival
`log1p/expm1`; E(count)=k*m/n, E(fraction)=m/n при n>0. Сохраняются
парные фактическое-ожидаемое разницы по центрам и агрегатам; дополнительно
matched-center `linear11-current`. Нет p-value/CI или заявления о значимости.
Единица split — целый prefix, физическая независимость не доказана.

Срезы full: все/75/61/48/20/716 = all, R>20, baseline<50, baseline=0,
0→100, baseline>=95. Те же предикаты без SG; не сохраняются прежние знаменатели.
Все **36** совместных порогов плюс visual-only и dynamic-only; в каждой строке
сетки ссылки на соответствующие single-modality таблицы (6+6 уникальных,
без дублирования). Для каждого: n passed distribution/mean, coverage, наличие
совместимого y=1, hit@1/5, и остальные fixed k. Пороги не выбираются.

## Команда после приёмки кода

Только пользователь запускает из корня **чистого принятого** checkout
DriveMemDyn-DataAstra; uncommitted новая реализация production guard не проходит:

```bash
sbatch --parsable scripts/drivememdyn/data_astra/h1/run_rank_audit.sbatch
```

Как `run_cpu.sbatch`: batch, 1 node/1 task/4 CPU/48G/3h, без GPU и binding;
Python `runtime/envs/drivesuprim39/bin/python`, строго 3.9, single-thread
BLAS/OpenMP, существующее окружение без установки. Общая с пилотом CPU lock.
Приватный новый `h1-rank-audit-<JOB>.XXXXXXXX`, umask 077. Resume/overwrite нет.

Для принятия: `COMPLETED 0:0`, `H1.1 FULL RANK AUDIT PASS`, проверенный SHA
`verified.json`, parity и оба числа направленных пар. Сам по себе вывод команды
не научный результат.

## Приватный формат и разбор

* `centers.jsonl`: канонический глобальный `center_index`, token, prefix,
  command/map, baseline_pp/R256_pp/y. Одна таблица для запросов-центров и доноров.
* Для каждого `{full,without_sg}-{linear11,current}` три стандартных **NPY,
  allow_pickle=False**: `offsets` int64 `[1181]`, `donors` int64 `[pairs]`,
  `scores` float64 `[pairs,3]` (visual,dynamic,total), без округления.
  Центр i занимает `[offsets[i]:offsets[i+1]]`; его локальный индекс+1 — ранг.
  Donors — глобальные center indices. Без SG исключённые центры имеют пустой
  сегмент; глобальная индексация не меняется. Никакого усечения topK/порогом.
* `per_center.jsonl`: n/m/первый ранг/нормированная позиция/support, fixed-k
  фактические/ожидаемые величины и парные разницы для каждого активного центра.
* `curves.jsonl`: все k, популяция/окно/когорта, hit/count/fraction и expectation/
  paired differences/R coverage, число доступных/положительных доноров на
  **самом** ранге k, число первых попаданий на k.
* `report.json`: протокол/ограничения, ungated распределения и fixed-k,
  вся сетка/оба single filters, parity, linear-current, provenance.
* `summary.txt`: короткая сводка для чата. `fixed_modes.txt` и stdout:
  ungated, joint .4/.4 .5/.5 .6/.6 и соответствующие single filters, все
  критические группы с coverage/support/hit@1/5.
* `folds.jsonl`, `execution.json`, `provenance.json`: scales, revision/dirty,
  source SHA (включая транзитивные helpers), команда/версии/ресурсы/RSS/время,
  pins и exit status. Реальные входы/таблицы остаются приватными.
* `verification.pending.json`, затем **атомарный no-clobber verified.json
  последним**, только после fsync и SHA всех готовых артефактов. Ошибка:
  failure.json и ненулевой exit, нет принятого marker.

Пример локального чтения **в приватном RUN_DIR**, без экспорта данных:

```python
import json
from pathlib import Path
import numpy as np
root = Path("RUN_DIR")
centers = [json.loads(line) for line in (root / "centers.jsonl").open()]
offsets = np.load(root / "full-linear11-offsets.npy", allow_pickle=False)
donors = np.load(root / "full-linear11-donors.npy", mmap_mode="r", allow_pickle=False)
scores = np.load(root / "full-linear11-scores.npy", mmap_mode="r", allow_pickle=False)
i = 0
for rank, row in enumerate(range(int(offsets[i]), int(offsets[i+1])), 1):
    donor = centers[int(donors[row])]
    visual, dynamic, total = scores[row]
    # donor["token"], donor["baseline_pp"], donor["R256_pp"]; rank is 1-based.
```

Сначала сверять SHA файлов с verified marker; содержимое не публиковать.
Сложность: существующие расстояния O(P*11), scales O(folds*P*11),
ранжирование O(sum n*log n), аналитические кривые O(sum n), агрегаты линейны
по центрам×рангам×когортам; полные списки ~66.4 МиБ без NPY headers, плюс
JSON evidence. Spatial maps читаются штатной проверкой, не для нового inference.

## Дешёвые локальные проверки (не запуск кластера)

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s scripts/drivememdyn/data_astra/h1 -p 'test_rank_audit.py' -v
bash -n scripts/drivememdyn/data_astra/h1/run_rank_audit.sbatch
git diff --check
```

Тесты: ручные ранги/метрики/R-denominators, точная комбинаторика, численная
устойчивость, отсутствие поддержки/пустая когорта, ties/cutoff, leakage,
полный synthetic normal entry через реальный loader и pilot parity,
симметричное without_sg, приватный формат, corruption/no-clobber marker,
AST grammar 3.9. Локальный Python другой версии не доказывает runtime 3.9,
Slurm или доступность pinned production файлов.

### Наблюдавшиеся локальные проверки

19.12.2026, Windows, Python 3.13.14 / NumPy 2.2.3 / torch 2.6.0+cu126,
CUDA_VISIBLE_DEVICES пустой, вычисления на CPU. Полная команда discovery выше
с `-p 'test_*.py'`: **42/42 PASS**, 18.102 с; сюда входят 8 новых H1.1 тестов.
Git Bash `bash -n run_rank_audit.sbatch`: exit 0. `git diff --check`: exit 0.
AST обоих новых Python файлов с grammar `(3,9)` — PASS внутри тестов.
Synthetic entry воспроизвёл 56 fixed bank rows, 296 report metric trees,
7 folds, max score delta **0.0**, затем проверил отказ при corruption.
До исправления один тест обнаружил, что buffering может скрыть одновременную
замену JSONL после prehash: добавлен контроль stat до/после streaming.
Текущий production SHA/паритет с **реальными** 367187, Python 3.9 runtime,
48G Slurm allocation и walltime здесь не проверялись.
