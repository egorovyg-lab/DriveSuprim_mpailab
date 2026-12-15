# A8.3–7: один ограниченный инженерный запуск

Только четыре зафиксированных bank-эпизода из A8.1–2. Это проверка проводки
teacher → абсолютный ID → свежий local PDM, **не научный протокол**, не query,
не оценка пользы памяти и не разрешение масштабирования.

## Команда пользователя

На **egorov@astra**, из чистой `DriveMemDyn-DataAstra`, содержащей эти файлы:

```bash
bash scripts/drivememdyn/data_astra/run_a8.sh
```

Аргументы, замена путей/эпизодов/GPU, resume, fallback и повторное использование
RUN_DIR не предусмотрены. Скрипт не начинает/останавливает контейнеры, не
меняет старый checkout, данные или эксперименты. Используется только `docker exec`
в уже работающем `egorov_drivesuprim`. Пользователь должен заранее опубликовать/
доставить принятую ревизию обычным согласованным способом; launcher этого не делает.

## Фиксация и остановки

- Предок ревизии: `4ff59d433ecac3a4bc0c179a69244388d25232b8`; чистая ветка обязательна.
- Принятый preflight: `$HOME/dataastra-a8-preflight.aze5ff20`.
  SHA environment: `d27ed9857dca9d52d61b89e4c6c65f85a927f6fd97792e3a84d842b3c2a19e7d`.
  SHA selection берётся из `a8_preflight.SELECTION`.
- Повторная полная проверка A7 через `catalog_inputs` / `catalog_tables`, повторное
  вычисление фиксированного выбора через `a8_preflight.select`. Только 1180
  разрешённых позиций, без замены двух исключений.
- Проверяются image ID контейнера, версии пакетов, обязательные исходники,
  импортированные пути/SHA, карты, checkpoint, словарь и перенесённый exporter.
  Разрешена только согласованная пара `astra_diagnostic_export_off`;
  фактическое `getattr(config.inference, "export_candidates", False) is False`
  проверяется без присваивания флагу. Иначе STOP.
- Новый приватный `/auto/ws/diffusiondrive_workspace/exp_v2/dataastra-a8.*`
  (umask 077; минимум 10 GiB свободного места), видимый в контейнере как
  `/workspace/exp_v2/dataastra-a8.*`. HOME/TMP/cache направлены туда, bytecode отключён.
- Только физическая GPU0: GTX1080 8-GiB-класса, 8000–8192 MiB по отчёту драйвера,
  минимум 7500 MiB свободно, без compute-процессов на её UUID.
  Проверки на хосте до подготовки и непосредственно перед inference, затем в
  контейнере до первого CUDA-контекста. `CUDA_VISIBLE_DEVICES` — только этот UUID.
  GPU1 не выбирается. Если условия не выполнены, STOP, не ожидание/повтор.
  Эта проверка не является атомарной резервацией GPU против внешних пользователей.

## Фазы и контроль

0. `check`: до извлечения фото проверить NVML, изоляцию CUDA и SHA256 FP32-массивов student/teacher из checkpoint на CPU. `check.json` фиксирует обе суммы. Эталон абсолютных ID — teacher, не исходный `.npy` (совпадает со student). Сверять SHA256 teacher после загрузки и на каждом выходе, без допуска.
1. CPU `prepare`: только `bank_history → bank_frames → bank_cameras`. Последовательное
   чтение нужных архивов; SHA/размер JPEG, декодирование RGB 1080×1920, отказ на
   нулевых/константных изображениях. Пишутся только нужные фотографии в новый RUN_DIR.
2. FP32 batch1 `infer`: `replay_temporal.load_teacher` и `observation`; eval/no_grad,
   seed 42, без AMP/TF32. На эпизод один reference-forward по списку истории
   (изображения старые→новые, статусы наоборот) и один forward текущего кадра с
   независимой сборкой crop/resize. Точное равенство входов и `final_traj`.
   Никаких L1/R1-заглушек или подмены камер. Только `export_candidates` из
   принятого `error_bank.py`; 256 уникальных абсолютных ID, [256,40,3], проверка
   фактического словаря и выбора baseline. Все четыре экспорта сохраняются
   **до открытия сырых логов/cache**.
3. Новый CPU-процесс `score` после завершения GPU-процесса и повторного host gate.
   `cache_smoke.build_one`: SHA исходного pickle, штатный Scene 4+10,
   новый MetricCacheProcessor, запись/чтение и проверка идентичности.
   `cache_smoke.probe` на каждом вызове заново десериализует исходные байты,
   создаёт чистые scorer/simulator/LogReplayTrafficAgents.
   Baseline через сохранённый `final_traj` отдельно до и после двух проходов;
   256 кандидатов вперёд и 256 назад. Всего 2056 scoring calls.
   Девять конечных метрик в [0,1], join по (token, absolute_id), абсолютный допуск
   повторов ≤1e-8 без rtol. `human_penalty_filter=True`, веса baseline из закреплённого YAML.
   Safety: NC, DAC, DDC, TLC, TTC; atol=0; baseline допустим,
   0 ≤ constrained regret ≤ unrestricted regret.
4. Независимое чтение сохранённых JSON на хосте и проверка 4×256 связей,
   повторов, baseline, admissible и regret. Только `verified.json` означает PASS.

## Артефакты и наблюдение

Launcher печатает RUN_DIR, начало/завершение фаз и их время. Детали:

- `request.json`, `code/`: выбранная проекция, все pins и точные копии исполняемых модулей;
- `check.log`, `prepare.log`, `infer.log`, `score.log`: прогресс/traceback;
- `*_runtime.json`: Python, пакеты, импортированные пути/SHA и время;
- `*_host_gpu_gate.json`, `infer_container_gpu_gate.json`, `inference.json`;
- `photos.json`, `exports/*.json`, `exports.json` (сохраняются до offline);
- `offline_only/`: только новые cache; `protocol.json`: явные веса/фильтр/safety;
- `score_progress.jsonl`: результат каждого кандидата сразу после вычисления;
- `scores/*.json`: оба прохода и оба baseline; `episodes/*.json`: проверенные regret;
- `execution.json`, `verified.json`: команда, ревизия/dirty=false, exit status, SHA артефактов.

При ошибке: ненулевой exit, `execution.json.partial` и/или `*_failure.json`, без
`verified.json`; артефакты сохраняются для диагностики, эпизоды не заменяются.
Во время длинной фазы можно читать её `*.log` и `score_progress.jsonl` отдельно;
launcher не запускает мониторинговых серверов.

## Локальные проверки

Из корня репозитория (Python с уже установленными numpy/Pillow/torch/cv2/PyYAML):

```bash
PYTHONPATH=scripts/drivememdyn/data_astra:. python -B -m unittest discover -s scripts/drivememdyn/data_astra -p test_a8.py -v
bash -n scripts/drivememdyn/data_astra/run_a8.sh
```

Тесты — **синтетическое инженерное свидетельство**: позитивные prepare/infer/score
с фальшивым teacher и scorer, настоящие JPEG/crop/torch exporter и JSON-roundtrip;
отказы pins/импортов/камер/нулей/ID/score/regret/GPU. Ни реального NAVSIM runtime,
ни модели, ни карт, ни GPU они не проверяют. AST проверяется с грамматикой Python3.9,
а реальное выполнение 3.9 проверяется launcher-ом на Astra; локальный тест под
другой версией Python не является доказательством runtime-совместимости.
