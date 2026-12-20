# Авария Python на macOS

Диагностика выполнена 15 декабря 2026 после системного окна «Приложение Python неожиданно завершило работу». Кнопка «Открыть снова» не оставила второго экземпляра MLflow или Flask.

## Что завершилось

Оба отчёта лежат в `~/Library/Logs/DiagnosticReports/`:

| Время | Сигнал | PID | Сбойный символ |
| --- | --- | --- | --- |
| 21:07:55 | SIGBUS, `EXC_BAD_ACCESS`, `KERN_PROTECTION_FAILURE` | 9371 | `libopenblas64_.0.dylib` `gemm_thread_n` |
| 21:20:29 | SIGSEGV, `EXC_BAD_ACCESS`, `KERN_INVALID_ADDRESS` | 10528 | `libopenblas64_.0.dylib` `gemm_thread_n` |

Исполняемый файл в обоих случаях: `/Library/Frameworks/Python.framework/Versions/3.11/Resources/Python.app/Contents/MacOS/Python`. Это тот же Python 3.11.9, на котором собран `.venv`. Ответственный процесс — `node` агента Cursor, не сервер MLflow и не Flask.

Первый сбой совпадает с импортом MLflow в песочнице агента: код выхода 138. Второй совпадает с импортом pandas в той же песочнице: код выхода 139. Адрес второго сбоя находится сразу за концом стека потока. Первый попадает в stack guard другого потока. В списке образов назван OpenBLAS. LightGBM, SciPy и PyCaret в этих отчётах не фигурируют.

Те же импорты вне песочницы проходят. Память в момент проверки: 16 GB, свободно около 65%, `swapins` и `swapouts` равны 0. Это не OOM.

Файл `/Library/Logs/DiagnosticReports/Python_2026-12-15-191717_MacBook-Air-Ekaterina.diag` создан в 19:17, до запуска MLflow и Flask в этой сессии. Это системный diagnostic, не `.ips` падения проектного интерпретатора, и он не использован как причина.

## Состояние после «Открыть снова»

- MLflow один: `127.0.0.1:5001`, мастер gunicorn 9636 и четыре воркера. Порт отвечает.
- Flask один: `127.0.0.1:8000`, PID 9993.
- Порт 5000 по-прежнему у ControlCenter, PID 822. Процесс не завершался.
- Лишнего Python.app без аргументов нет. Упавшие PID 9371 и 10528 уже не существуют.
- `PRAGMA integrity_check` для `mlflow/mlflow.db` и `logs/requests.db`: `ok`.
- Registry не изменился: версия 1 Staging, версия 2 Production.
- В журнале запросов по-прежнему 3 строки.
- Хеши `.pkl`, датасетов и обеих баз записаны в `macos_python_crash.json`.

## Что сделано с причиной

Python и `.venv` не переустанавливались. Численные команды агента дальше запускаются вне песочницы. Новые процессы обучения перед импортом NumPy ставят один поток OpenBLAS, OpenMP и vecLib. Уже запущенные MLflow и Flask не перезапускались, чтобы не менять проверенные предсказания.
