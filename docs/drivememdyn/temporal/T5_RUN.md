# T5 v1 · запуск на МГУ270

Только пользователь после приёмки кода и публикации согласованного SHA.
Дизайн и обязательные pins — [freeze cdb0e90](T5_FREEZE_V1.md).
Из чистого корня Temporal на принятой ревизии, без обращения к данным:

```bash
(
set -euo pipefail
R=/scratch/pr0201/drivememdyn/runtime
test "$(git rev-parse HEAD)" = "${TEMPORAL_REV:?accepted full SHA}"
test -z "$(git status --porcelain --untracked-files=all)"
for rev in d2cb78362c1dc5fefd3cf1d66414576cfe79fb31 7f1d938bac8140ab028ac540ecf9c8d1157efa20; do
    tree="$HOME/.worktrees/DriveMemDyn-${rev:0:12}"
    if [[ $rev == 7f1d938* ]]; then tree="$HOME/.worktrees/DriveMemDyn-DataAstra-${rev:0:12}"; fi
    test "$(git -C "$tree" rev-parse HEAD)" = "$rev"
    test -z "$(git -C "$tree" branch --show-current)"
    test -z "$(git -C "$tree" status --porcelain --untracked-files=all)"
done
bash -n scripts/drivememdyn/temporal/run_t5.sbatch
env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" "$R/envs/drivesuprim39/bin/python" -B scripts/drivememdyn/temporal/t5.py --check-sources
squeue -u pr0201
lfs quota -u pr0201 /scratch
)
```

Требуется `PINNED_GIT_SOURCES_PASS 17` в Git-базе Temporal, включая
Risk `2a27bc2`, `5e1d7ce`, `d76dfa5`. Проверка не подтверждает SHA данных.
Любая ошибка — остановиться, чужие checkout не исправлять.

До отправки согласовать с Core отсутствие конфликтующих записей (включая
вне Slurm), актуальный allocated объём всего проекта и верхнюю границу
роста остальных записей, включая временные, до окончания T5. `squeue`
и quota сами по себе не дают этой оценки. `T5_OTHER_UPPER_BYTES` — их
суммарная верхняя граница в байтах без T5, допустимо 68–299 млрд.
Не подставлять порог вместо аудита. Нужен запас ≥1 000 000 KiB до soft
quota и ≥1 GB до лимита проекта 300 GB. При неопределённости не запускать.

После успешной проверки и аудита, из того же каталога:

```bash
sbatch --parsable --export=ALL,TEMPORAL_REV="${TEMPORAL_REV:?accepted full SHA}",T5_AUDIT_OK=yes,T5_OTHER_UPPER_BYTES="${T5_OTHER_UPPER_BYTES:?audited bytes}" scripts/drivememdyn/temporal/run_t5.sbatch
```

Один CPU, 64 GiB, час. После завершения:

```bash
sacct -j "${JOB:?Slurm ID}" --format=JobID,State,ExitCode,Elapsed,MaxRSS,AllocCPUS
cat "/scratch/pr0201/drivememdyn/runtime/temporal-t5-bootstrap-${JOB}.log"
```

Сверить `RUN_DIR`, ревизию и окружение в `execution.json`, SHA входов,
общего seal, отчёта и файлов `verified.json`, паритет и покрытие по freeze.
Нужны также `T5 CPU PASS`, `T5 launcher exit=0` и `COMPLETED 0:0`.
При STOP не повторять автоматически. Передавать агрегаты и provenance,
не индивидуальные таблицы.
