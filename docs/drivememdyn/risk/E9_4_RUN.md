# E9.4 · Risk · 25.12.2026

Core-E94-Risk-v1 передаёт Risk реализацию, но не меняет байты
[протокола](E9_4_S5_FREEZE_V1.md) `2a27bc2`. Core только интегрирует.
Ниже — инженерная приёмка, не результат на E5.

## Производственный путь

Только пользователь на МГУ270, clean detached Risk (`RISK_REV` полный SHA),
Core `d2cb78362c1dc5fefd3cf1d66414576cfe79fb31` и DataAstra
`7f1d938bac8140ab028ac540ecf9c8d1157efa20` в существующих `$HOME/.worktrees`
из handoff. Из корня Risk: `sbatch --parsable scripts/drivememdyn/risk/run_e94.sbatch`.
До подачи проверить `squeue -u pr0201`, `lfs quota -u pr0201 /scratch`, бюджет
новых данных по allocated включая все треки, временные файлы и логи. Передать
`E94_OTHER_UPPER_BYTES` (подтверждённая верхняя граница прочих новых данных,
68–299 млрд байт) и `E94_AUDIT_OK=yes` только при отсутствии параллельных
записей. Резерв 1 млрд байт, из них ≤900 млн для рабочего каталога, дополнительно
требуется ≥1 млн KiB до soft quota. Блокировки E7/E9 защищают только от
согласованных writers. Размер проверяется до marker, это не системная квота.
Один CPU, 16 GiB, час, без GPU, повторного inference/scoring и query.

`$R=/scratch/pr0201/drivememdyn/runtime`. Bootstrap/Slurm log
`$R/risk-e94-bootstrap-<job>.log`; приватный каталог `$R/e94-<job>.<suffix>`.

1. `inputs.json` до расчётов: версии, входные pins и ожидаемые offline SHA.
   `stage.load_cache` и `cross.load_cache` читают и хешируют в том числе
   сохранённые карты; повторных вычислений карт и копирования кешей нет.
   E9.1 job 379068, frozen H1 367173, E9.3 379271, проверка Core 379307.
2. `ranks.npy` int64 `[1059805,2]`: глобальные индексы строк `pairs.npy`
   по порядку новых центров, внутри — убывание S, столбцы 50 и 75.
   Границы блоков — накопительные `pool_n` из `scores.json`. Для пятого
   элемента блока индекс `start+4`. `score_seal.json` содержит обе SHA,
   масштабы и pins. Перед доступом к E7 проверить чтением и вывести SHA.
3. E8 не таблица. Только после seal читаются проверенные маркеры, отчёты,
   accepted score transactions и episode E7.2 + E7.3. Сверка 12+1835,
   без дублирования пилота; SHA проекции и источники в `report.json`.
   Локальный PDM, не официальный EPDMS. Агрегаты E8 известны заранее.
4. `execution.json`, повторная проверка outputs, `verified.json` последним.
   Принять только при `COMPLETED 0:0`, `E9.4 CPU PASS`, согласованных
   SHA, версиях, классах и знаменателях. Вернуть вывод log, `sacct`, SHA и
   агрегаты; не пересылать списки центров и ранги. При ошибке сохранить
   каталог и остановиться; нет resume, overwrite и автоматического повтора.

## Проверки до запуска

- Windows Python 3.13: `python -B -m unittest discover -s scripts/drivememdyn/risk -v`
  28 PASS, 1 SKIP (привилегия symlink); WSL Python 3.12 label suite 17/17,
  включая symlink. Bash syntax PASS; AST 3.9 не подтверждает runtime 3.9.
- Проверены Git SHA256 freeze, `s5.py`, `preflight.py`; сравнены producer-схемы
  Core E7.2/E7.3 и транзакция `7f1d938:a9_pilot.commit`. Синтетически выполнены
  настоящие `stage.load_cache`, `cross.load_cache`, `rank` на 6×1, сохранение
  и чтение accepted через `a9_pilot.transaction/commit`. Локальные H1/A9
  совпадают с reference по Git, cross сверен с Core по LF-байтам.
- Отдельная инженерная проверка на синтетических размерах 1180×1847,
  1059805 cross-пар: rank → настоящий `cross.save/read` → seal → синтетические
  1847 транзакций → отчёт и повтор SHA, ~17.2 MB. Не проверка реальных данных.
- Независимое статическое ревью: устранена преждевременная публикация до
  проверки диска, добавлена запись pins до rank. Совместимость с реальными
  файлами, рабочая среда МГУ270 и численный вывод пока не проверены.
