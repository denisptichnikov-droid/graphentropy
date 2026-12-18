# Направленная кривизна Риччи

[Анизотропия Риччи](../../docs/Ricci_Anisotropy.md) · [Интерактивный пример](../../docs/Ricci_Experiment.html) · [Протокол](../../docs/design.md)

## Воспроизведение

Для полного анализа нужны результаты [первой](../lm/README.md) и [второй](../fisher/README.md) серий. В каждой серии команды запускаются из корня репозитория. Для аналитического примера с четырьмя токенами достаточно подготовить Tiny Shakespeare, поскольку общий модуль символьной сети читает этот корпус при импорте.

~~~sh
python -B prepare_data.py --download --models Shakespeare
python -B work/aniso/pair_example.py
node work/aniso/test_demo.js
~~~

Вторая команда строит таблицу `pair_example.csv`. Необязательная проверка в `Node.js` 24 сверяет её с формулами интерактивной иллюстрации в 281 точке и проверяет 843 обновления ползунков.

## Все измерения

В каталоге хранятся компактные сводки. Повторный запуск перезапишет одноимённые таблицы. Скрипты сохраняют матрицы в work/aniso/operators и фрагменты таблиц в work/aniso/ends. Если файл уже есть, скрипт повторно его использует. Для нового расчёта без кэша используйте чистую копию репозитория. Пересчёт полных тензоров Stories15M занимает больше времени, чем аналитические примеры. Уровень округления зависит от версии BLAS.

~~~sh
python -B work/aniso/example.py
python -B work/aniso/pair_example.py
python -B work/aniso/bundle.py
python -B work/aniso/gpath.py
python -B work/aniso/head_null.py
python -B work/aniso/head_drop.py
python -B work/aniso/head_drop_soft.py
python -B work/aniso/rare.py
python -B work/aniso/tstage.py
python -B work/aniso/finite.py
python -B work/aniso/large_tensors.py
python -B work/aniso/natural.py 260K
python -B work/aniso/natural.py 15M
python -B work/aniso/endings.py 260K
python -B work/aniso/endings.py 15M
python -B work/aniso/results.py
python -B work/aniso/equalize.py 260K
python -B work/aniso/equalize.py 15M 0 4
python -B work/aniso/equalize.py 15M 1 4
python -B work/aniso/equalize.py 15M 2 4
python -B work/aniso/equalize.py 15M 3 4
python -B work/aniso/equalize.py
python -B work/aniso/newruns.py
python -B work/aniso/transfer_test.py
python -B work/aniso/plot.py
python -B work/aniso/check.py
~~~

Скрипт `check.py` проверяет полные результаты после выполнения всех предыдущих шагов. Для данных раннего теста с редкими токенами используются `rare.py` и `head_drop.py`. Матрицы для проверки старых состояний Stories15M формирует `large_tensors.py`.

## Как искать данные

- `analytic.csv`, `pair_example.csv` и `bundle.csv` содержат два аналитических контроля и интегрирование пучков геодезических.
- `gpath_*.csv` содержит исследование предыдущих 16 путей. Единица статистического анализа — пара исходных контекстов.
- `natural_*.csv`, `directions.csv`, `end_summary.csv` и `entropy_control.csv` содержат сравнение проекций в исходных точках, после изменения длины контекста и выравнивания энтропии. В таблицах period означает 24 токена с точкой, short — 23 с точкой, cut — 23 без финальной точки.
- `head_null_*.csv` содержит точечные замены выходного слоя, `head_drop_*.csv` и `rare.csv` — опыты с редкими токенами. Набор редких токенов фиксируется локально в каждой точке.
- `tstage_*.csv` содержит эволюцию на старых запусках. В `runs_501.csv` и следующих файлах до `runs_508.csv` собраны измерения новых сетей. Итоги прогнозирования в `transfer_metrics.csv` и `transfer_deltas.csv`. base и rank относятся к заранее определённому сравнению, history и historyRank к более простой истории без размера выборки.
- `finite_summary.csv` и `finite_intervals.csv` относятся к прогнозированию KL в известном направлении выходной головы. Этот эксперимент отделён от прогнозирования на будущих этапах обучения.
