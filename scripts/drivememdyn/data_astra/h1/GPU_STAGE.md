# H1: приватный GPU-кэш, не результат проверки гипотезы

## Контракт и приёмка

Это реализация согласованного извлечения признаков, без обучения, выбора научных
порогов, масштабов динамики, поиска лучшей конфигурации или выводов H1. Вся
фиксированная банковая выборка: **1180 окон × 11 кадров**, **9652 уникальных
кадра**, **28956 JPEG**. Окно идёт от старого кадра к текущему. Единственный
источник наблюдений — `inputs/a7/bank_{history,frames,cameras}.jsonl` из пакета
`/scratch/pr0201/drivememdyn/dataastra-a9-pack.d9c6gsv0`.

Pins:

- `index.json`: `89fae09cadb6c9c0dafd14fc365ca306a97c0dc77c1e335d04fed7cb3beb99dd`;
- `verified.json`: `8614090a0e777e467828d3b3bbd03be3777cf61f14cc7886b01ac779d6364fd1`.

Проверяются также pinned control/assignment, A8 request/execution, source profile,
checkpoint, teacher vocabulary, версии пакетов и реально импортированные исходники
через прежние `a9_gpu_replay`/`a9_replay` helpers. НЕ вызывать здесь
`transfer.verify`, `cpu.package_context` или `a9_9.audit.authenticate`: они могут
читать закрытые для этого процесса payload/labels. Индекс и SHA метаданных
пакета читать можно; `offline_only`, query, scorer labels, A9.7–9 outcomes,
offline pickle и будущее не открываются.

Приёмка: точный causal join/порядок/временные интервалы, все уникальные кадры
без добора, точное равенство первого backbone output и teacher `patch_token`,
конечные FP32 признаки/cosine, восстановленная допустимость всех сохранённых пар,
проверка SHA и схем записанных артефактов. Любой отказ — STOP, без подмены кадра.
`verified.json` публикуется атомарно последним; прерванный каталог не принимается.
Локальная синтетика — только инженерное свидетельство, не результат NAVSIM/H1.

## Что вычисляется

Прежний checkpoint, seed 42, FP32 batch 1, TF32 off, cudnn benchmark off,
eval/no_grad; настройки refinement не меняются. Первая полная teacher-подача —
только проверка тождественности `patch_token`; для остальных кадров вызывается
только `teacher._backbone`, как в `replay_temporal.py`. Нет hooks или monkeypatch
модели. Это `patch_token` **после штатного backbone avgpool, до downscale_layer**,
не ранние сырые свёрточные карты и не downscaled transformer features.

`spatial_rows` из неизменённого `similarity.py`: L2-нормировка по C отдельно в
каждом H,W с eps=1e-8, затем деление на sqrt(H*W), БЕЗ повторной нормировки
плоской строки. Хранится FP32 `[9652,512,16,64]` в C,H,W порядке, без pooling,
квантования или потери расположения патчей. Нулевой патч даёт ноль.
Математически dot плоских строк равен среднему локальных cosine.

До планирования блоков разрешены только пары разных **целых prefix** с одинаковой
**текущей** командой; segmented log не заменяет prefix. Карта не участвует ни в
парах, ни в признаках. ID служат только join/exclusion/order. Для каждого окна
сравниваются ровно offsets `-10..0` с теми же offsets другого окна: без сдвига,
поиска ближайшего времени, cross-time matching или будущего. Симметричная
неупорядоченная пара хранится один раз (`i<j`), затем используется в обе стороны.

Группировка по двум блокам уникальных frame rows, FP32 GEMM и выбор только
нужных выровненных элементов; прочие элементы временного dense tile не сохраняются
и никогда не участвуют в выборе доноров. На GPU не более двух feature-блоков
и небольших промежуточных тензоров; нет `[pairs,11,C,H,W]`. При
`--block-size 256` одна карта-блок ~512 MiB. Большой feature-массив единственный
на диске, читается mmap. Повторно используемые кадры не извлекаются заново.
Блочное FP32 суммирование может отличаться в последних битах от прямого local
cosine; синтетическая проверка использует atol 2e-7, rtol 2e-6, НЕ научный порог.
Не заявляется битовая идентичность разных GPU/версий.

## Артефакты и ресурсы

Свежий приватный `runtime/h1-spatial-JOBID.*` (umask 077):

- `arrays/features.npy`: нормализованные пространственные признаки (~18.85 GiB);
- `arrays/pairs.npy`: int64 `[P,2]`, индексы в стабильном списке центров;
- `arrays/cosines.npy`: FP32 `[P,11]`, временно НЕ усреднённые cosine;
- `observations.json`: frame tokens/order, frame-row joins, ego `[vx,vy,ax,ay]`,
  timestamps, log/prefix, команды и camera paths; карта не сохраняется;
- `execution.json`: revision/dirty, команда, окружение, allocation, input pins;
- `resources.json`, `features_runtime.json`, `cosines_runtime.json`: бюджеты,
  времена, peak CUDA/RSS, настройки и parity;
- `manifest.json`: размеры/SHA всех payload, shapes/counts/exit status;
- `verification.pending.json`, финальный `verified.json`;
- при ошибке `failure.json`, БЕЗ принятого маркера.

Slurm: 1 узел/задача, 1 GPU без nodelist/index override, 4 CPU (guard разрешает
1..64), 48 GiB RAM, 3 часа. Runtime требует видимую **A100**, иначе STOP.
Launcher требует ≥24 GiB до soft quota; Python отдельно проверяет свободный диск,
выделенную RAM и фактически свободную CUDA память до большого выделения.
Бюджет RAM включает весь feature-кэш как page cache, план пар и запас. Фактический
расход/скорость на МГУ270 пока НЕ измерены. Параллельные запуски исключает flock.

Лог — `runtime/h1-spatial-JOBID.log`; exit status — рядом с каталогом,
`RUN_DIR.exit-code`, не меняет принятый payload. Личный tmp/cache и снимки quota —
отдельный `CACHE_DIR`, печатается в логе. Автоудалений нет. При STOP/timeout
незавершённый результат не возобновляется; новый запуск создаёт новый каталог.
Успешный кэш переиспользуется downstream без модели, исходного пакета и GPU.

## Запуск (здесь НЕ выполнялся)

Сначала владелец принимает изменения в чистую ревизию. Текущий task не делает
коммитов: launcher намеренно откажет dirty checkout. Из корня принятой ветки
на МГУ270, после отдельного разрешения на вычисления:

```bash
sbatch scripts/drivememdyn/data_astra/h1/run_gpu.sbatch
```

Читать `RUN_DIR`, `VERIFIED_SHA256`, итоговый PASS и exit status в логе.
Проверка уже полученного кэша в отдельном разрешённом CPU allocation:

```bash
CUDA_VISIBLE_DEVICES="" /scratch/pr0201/drivememdyn/runtime/envs/drivesuprim39/bin/python -B scripts/drivememdyn/data_astra/h1/gpu_stage.py verify "$RUN_DIR" --marker-sha256 "$VERIFIED_SHA256"
```

Повторная проверка SHA/нормировок читает большой массив; это не дешёвый
login-node smoke. Не запускать её на login автоматически.

## Повторное CPU-использование

Импортировать `gpu_stage` из этой папки:
`manifest, metadata, arrays = load_cache(Path(RUN_DIR), VERIFIED_SHA256)`.
Это аутентифицирует marker/manifest/payload и открывает массивы read-only mmap.
`center_inputs(metadata, arrays, token)` возвращает стабильные `donor_tokens`,
`visual[D,11]`, `query_ego[11,4]`, `donor_ego[D,11,4]`; при отсутствии допустимых
доноров D=0, без подмены. Индексы P не являются directed donor ranks.

Эти три числовых массива можно передать как FP32 CPU tensors в существующий
`similarity.aligned_scores`, с ЯВНО отдельно согласованными положительными
sigma_v/sigma_a и weighting. Temporal weights, dynamic scales и thresholds
в этот GPU-этап не входят и здесь не подбираются. Только окна 0/5 с (суффиксы
1/11 кадров); длинную историю из этого кэша изобретать нельзя.
Аутентификация SHA обязательна перед downstream reuse; не считать один факт
наличия `verified.json` достаточным.

## Локальные проверки

Из корня checkout:

```bash
python -B -m unittest discover -s scripts/drivememdyn/data_astra/h1 -p 'test_*.py' -v
python -B -m unittest discover -s scripts/drivememdyn/data_astra -p test_a9_gpu_replay.py -v
python -B -c "import ast,pathlib; ps=list(pathlib.Path('scripts/drivememdyn/data_astra/h1').glob('*.py')); [ast.parse(p.read_text(),feature_version=(3,9)) for p in ps]; print('AST3.9 PASS',len(ps))"
bash -n scripts/drivememdyn/data_astra/h1/run_gpu.sbatch
```

Проверки: прямой/блочный cosine с разными размерами блоков, сохранение позиции,
идентичность/антипод/ноль, порядок времени, повторяемость и mmap roundtrip,
смена uniform/linear CPU весов без GPU, повторное использование overlapping
frames, whole-prefix exclusion через разные log, другая команда, испорченные
входы/выходы/manifest/marker, finite/no-grad, ресурсные guards, основной
`run` с synthetic CPU extraction и отсутствие маркера при injected failure.
Дополнительно настоящий `extraction` прогоняется на 44 синтетических FP32
картах полного размера: подменены teacher/CUDA boundary/observation, но реальны
нормировка, mmap-запись, блочное умножение и сверка сохранённого результата.
Унаследованный тест дополнительно проверяет настоящий input provenance helper
на poison offline/scorer/reference payload.

Ограничения: на Windows проверка `run` подменяет POSIX ownership/permissions,
Slurm guard, extraction и RSS; это тест транзакции, НЕ GPU-интеграция.
Реальные Python 3.9/pinned runtime, Lustre, A100, Slurm и реальные JPEG здесь
не проверены. Из-за запрета сети внешние API-документы не запрашивались.
Timestamp/index checks не доказывают causal provenance готового ego; разные
prefix не доказывают независимость физических поездок. H1 не оценивалась.

Наблюдавшаяся локальная проверка 18.12.2026: Windows, Python 3.13.14,
torch 2.6.0+cu126, numpy 2.2.3, вычисления только CPU. H1 suite — **20/20 PASS**
(5.240 с); унаследованный `test_a9_gpu_replay.py` — **15/15 PASS**
(50.236 с); AST с grammar 3.9 для всех 4 Python-файлов — PASS;
`bash -n` launcher — PASS; whitespace task-owned файлов — PASS.
Первичные Windows-only отказы (незакрытый mmap в тесте и fsync read-only fd)
исправлены, итоговый набор перепроверен. Это НЕ запуск целевого Python 3.9.
Все изменения task-local; STATE и согласованный `similarity.py` не менялись.
