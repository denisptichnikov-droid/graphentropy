# Геометрия Фишера

[Метрика Фишера и геодезические](../../docs/Fisher_Geometry.md) · [Интерактивные графики](../../docs/Fisher_Geometry.html)

## Воспроизведение

Сначала пройдите оба раздела расчётов в [первой серии](../lm/README.md). Понадобятся сохранённые после обучения состояния, прогнозы и измерения на двух предобученных моделях. Все команды этого раздела выполняются из корня репозитория. В каталоге есть сводки confidence.csv, layers_summary.csv, geo_summary.json и replace_summary.csv. При повторном вычислении файлы с теми же именами перезаписываются. Контексты и исходные тексты готовит [prepare_data.py](../../prepare_data.py).

~~~sh
python -B work/fisher/fisher.py
python -B work/fisher/training.py
python -B work/fisher/benchmark.py
python -B work/fisher/weighted.py
python -B work/fisher/temperature.py
python -B work/fisher/calibration.py
python -B work/fisher/profiles.py 260K
python -B work/fisher/profiles.py 15M
python -B work/fisher/through.py
python -B work/fisher/geodesics.py
python -B work/fisher/along.py
python -B work/fisher/intervene.py
python -B work/fisher/transfer_f.py
python -B work/fisher/summarize.py
python -B work/fisher/visual.py
python -B work/fisher/figure.py
python -B work/fisher/verify.py
node work/fisher/test_ui.js
~~~

Необязательная команда с `Node.js` 24 проверяет работу интерактивных графиков в файле, который создаёт `visual.py`. Если файл ещё не построен, проверяется версия из docs. Для построения статической иллюстрации нужен Matplotlib. Проверка `verify.py` требует все сгенерированные таблицы. Дольше всего рассчитываются профили Stories15M и вариационные траектории.

## Карта данных внутри fisher

| Файлы | Содержимое |
|---|---|
| `curves.csv`, `training.csv`, `pointwise.csv` | Средние по 12 инициализациям, все 264 состояния и 29 568 отдельных точек |
| `forecast.csv`, `deltas.csv`, `predictions.csv`, `folds.csv` | MAE, RMSE, парные интервалы, предсказания и ошибки по инициализациям |
| `weighted_*.csv` | Дополнительные свёртки Ricci по направлениям сдвига, с контрольной панелью тех же 12 примеров |
| `confidence.csv`, `temperature.csv`, `calibration.csv` | Внутри каждой точки и с температурой, подобранной на другой половине контекстов |
| `layers_summary.csv`, `depth_*.csv`, `graphs_*.csv` | Спектры и геометрия по блокам, прямое чтение через финальную голову |
| `through_*.csv`, `replace_*.csv` | Отклик с прохождением оставшихся блоков и полная замена одного токена |
| `geo_pairs.csv`, `geo_paths.csv`, `along.csv` | 16 пар, энтропия при одинаковой доле длины, кривизна в узлах вариационной сетки |
| `geo_*knots.json`, `geo_*convergence.csv`, `geo_shell.csv` | Узлы, сходимость, дополнительная проверка ограниченной нормы |
| `inter_*.csv`, `transf_*.csv` | Конечные амплитуды, точность и перенос между текстами |
| `sphere_tests.csv`, `shell_test.json`, `inter_checks.json`, `transf_checks.json` | Численные проверки |
 
Все индексы примеров начинаются с нуля. В таблицах вмешательств period обозначает Stories260K, period15 — Stories15M. В остальных таблицах wide — широкая обучающая выборка, small — малая. ΔNLL соответствует test, ΔKL соответствует test_kl. centered означает вычитание среднего профиля по другим запускам. В HTML включены все данные для представленных диаграмм, открывать сетевые ссылки не требуется.
