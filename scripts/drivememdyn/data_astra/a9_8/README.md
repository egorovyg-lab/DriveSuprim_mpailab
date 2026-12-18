# A9.8 — только offline-диагностика полного банка

Вход: `/scratch/pr0201/drivememdyn/runtime/a9-consolidated-TyZ0T4q4/verified.json`,
SHA256 `f747a89ccd4377d276e5faa418144b5d6d77304c654e9195d8c507343bc5c662`.
Источник не изменяется. Старый checkout и Git-объекты A8/A9 не нужны.
Нет модели, scorer, pickle, query, чтения будущих журналов/траекторий,
квот, удаления или сокращения банка. Используется только Python stdlib.

## Команды

Локальные синтетические проверки (не запуск на данных):

```bash
python -B -m unittest discover -s scripts/drivememdyn/data_astra/a9_8 -p 'test_*.py' -v
bash -n scripts/drivememdyn/data_astra/a9_8/run_a9_8.sbatch
```

После отдельной приёмки кода и разрешения запуска пользователем, из корня
чистого актуального checkout `DriveMemDyn-DataAstra` на МГУ270:

```bash
sbatch scripts/drivememdyn/data_astra/a9_8/run_a9_8.sbatch
```

Launcher: partition=batch, 1 узел / 1 задача / 1 CPU, без GPU, 8G RAM,
лимит 2 часа; Python 3.9 в существующем `runtime/envs/drivesuprim39`.
Ассистент эту команду на кластере не запускал. Новый приватный каталог
`runtime/a9-diagnostics-XXXXXXXX` (umask 077), путь `RUN_DIR` в stdout.
Не подавать старый или непустой каталог; повтор — в новый каталог.
Чистый checkout требуется только текущий, для provenance реализации.

## Приёмка и выход

Отказ при несовпадении SHA/схемы/связей: нет итогового `verified.json`;
после рабочего guard возможен `failure.json`. Единственный признак
успеха — финальный `verified.json` со status=PASS и совпадающими SHA
всех пяти выходных файлов, строка `A9.8 PASS`, exit=0:

- `report.json`: 35 ячеек baseline×R, точные counts и доля суммы R;
  частоты по картам, командам, логам, session_id и обоим протоколам;
  safety отдельно/совместно, top-k ordinary/safe.
- `summary.txt`: короткая сводка.
- `per_episode.jsonl`: все 1180 эпизодов; 256 абсолютных ID, selection
  scores, forward PDM, допустимость и пятибитная сигнатура отказов;
  компоненты baseline, ties oracle, ранги/границы top-k.
- `inputs.json`: ровно прочитанные/хешированные файлы с SHA.
- `execution.json`: текущая ревизия/dirty, исходники A9.8, команда,
  allocation, host/job, Python/platform, время до публикации и exit status.

Проверяются A9.7 marker→index/report/execution/summary; index→закреплённые
A8/pilot/remaining marker, manifest/control, accepted transaction,
export/scores/episode/inference; assignment и причинные таблицы A7 связывают
token→log/session/map/command. SHA исходного лога проверяется как
связь provenance, **сам лог не читается**. Данные не перескориваются.
Хеши всех использованных файлов перечитываются до финального marker.
Не перечитываются неиспользуемые JPEG, кэши, calls.jsonl и Python старого
checkout: их приёмка наследуется от pinned A9.7, а не утверждается заново.

Обязательны 1180 / 302080, 4/12/1164, legacy=14/fixed=1166;
строгое `R > 0/5/10/20` п.п. = `623/223/151/75`.
Реконструируется весь сохранённый статистический отчёт A9.7.

## Смысл диагностик и ограничения

Baseline-бины используют сохранённый baseline PDM A9.7 (standalone probe).
Regret и safety вычисляются от **forward baseline ID**, не от probe;
оба baseline явно сохранены. Повторы проверяются с atol=1e-8,
пять safety-компонент сравниваются независимо с atol=0.
Порядок битов задан `report.safety.components`; `00000` — допустим.
Нули baseline и R=100 перечислены с компонентами в отчёте.

Ранг — по убыванию `selection_scores`, не по порядку абсолютных ID.
Все равные максимумы PDM учитываются, saved oracle ID проверяется
штатным правилом (при равенстве предпочесть baseline, иначе первый
в исходном pool). Для ранга/покрытия этот ID tie-break **не используется**.
Интервал лучшего ранга множества — точные min/max по всем перестановкам
равных selection scores. Top-1/5/10/32/64/128/256 сообщает гарантированное
и возможное покрытие oracle, коррекции и доступный выигрыш на границе
ничьей. Для safe недопустимые кандидаты дают нулевой доступный выигрыш.
Коррекция означает строго лучший baseline кандидат, R=0 не успех;
знаменатель fraction_correctable — эпизоды с соответствующим R>0.
Oracle coverage отдельно включает R=0, это **не доля коррекции**.
Доступный выигрыш усредняется по всем эпизодам, включая нули.

Фиксированный банк смешивает два TTC-протокола; он не гармонизирован.
Логи и session_id — описательные кластеры, не независимые наблюдения.
Аудированного соответствия физически независимым группам в схеме
A9.7 нет: статус unavailable, без CI/тестов/псевдонезависимости.
Пороги — заданные описательные интервалы, не научный критерий,
не правило вмешательства и не оценка эффекта памяти.

Синтетика покрывает пороги, ties и exhaustive перестановки границы,
safety/forward baseline, mixed schemas, corruption/связи provenance,
полное распределение 1180/302080, публикацию/отказ/no-replace,
allocation и AST Python 3.9. Локальный AST не заменяет настоящий запуск
Python 3.9/Slurm или проверку реальных серверных файлов.
