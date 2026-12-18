# GraphEntropy

Как меняется геометрия предсказаний языковой модели, когда мы уменьшаем вероятность редких токенов? Здесь собраны доказательства, воспроизводимые опыты на CPU и числовые результаты.

Фиксируем вход линейного декодера и матрицу весов $W$. Для условных вероятностей следующего токена $p=\operatorname{softmax}(Wu+b)$ метрика Фишера равна $\operatorname{Cov}_p(W)$. Если аффинная оболочка частых токенов не покрывает всё пространство, маловероятные токены поддерживают метрику в оставшихся направлениях. Это позволяет небольшой по полной вариации замене распределения заметно изменить кривизну.

## Сравнение шести моделей

[Результаты и ограничения эксперимента](docs/Results.md) · [288 парных измерений](work/tail/pairs.csv) · [Сводка](work/tail/comparison.json)

При одинаковой полной вариации распределений подавление хвоста сильнее изменило направленную кривизну, чем повышение логита лидера, в 285 из 286 нетождественных пар. В двух других парах оба вмешательства математически совпадают. На Stories110M знак поменялся в 12 из 48 случаев, на SmolLM2 — в 6 из 48, на квантованной GPT‑2 — в 0 из 48. Для интерпретации важны геометрия частых токенов, распределение вероятностей и сила сдвига.

![Сопоставление трёх вмешательств](docs/Effects.png)

## Проверка на Stories110M

После уменьшения логитов хвоста суммарной вероятности до 0,1% на 7 знак направленной кривизны изменился в 12 из 48 контекстов. Формула применима к 44 из них. Во всех 44 случаях совпали знак кривизны после вмешательства и направление изменения относительно исходного значения. Медианная абсолютная ошибка составила 0,000148 при медианном абсолютном изменении 0,490.

![Прогноз и прямой расчёт на Stories110M](docs/Prediction.png)

[Первые восемь прогнозов](https://github.com/denisptichnikov-droid/graphentropy/commit/76b9c2eb3eb7fb7c788302cbcc4a003d04758156) и [расширенная выборка](https://github.com/denisptichnikov-droid/graphentropy/commit/18accd485315a7d6e86f08ab7b19ae40a7df0ea7) записаны до прямых измерений. Для сверки [численных результатов](work/tail/validation_110M.csv) без весов выполните `python -B work/tail/check_forecast.py` с установленным NumPy.

## Материалы

- [Квадратичная асимптотика направленной кривизны](docs/Directional.md) и [прогноз по исходным весам для восьми контекстов Stories110M](work/tail/forecast_110M.csv)
- [Расширение прогноза на 44 контекста](work/tail/forecast_110M_48.csv) и [особый случай одного лидера](work/tail/one_leader.csv)
- [Влияние хвоста и доказательства](docs/Ricci_Tail_Proofs.md) и [ограничения на восстановление кривизны по одной геодезической](docs/Ricci_Identifiability.md)
- [Анизотропия Риччи](docs/Ricci_Anisotropy.md), [геометрия Фишера](docs/Fisher_Geometry.md) и [геометрия скрытых состояний](docs/Neural_Geometry.md)
- [Протокол измерений](work/tail/design.md) и [данные для воспроизведения](DATA.md)
- [Ранние эксперименты с нейросетями](work/lm/README.md), [Фишером](work/fisher/README.md) и [анизотропией](work/aniso/README.md)
- [Отклик GraphRAG на изменения графа](graphrag/README.md) с обезличенными числовыми таблицами и проверкой сводных результатов

## Запуск

Выполняйте команды из корня проекта в отдельном окружении Python 3.11+. Подготовка данных сверяет SHA-256. Веса и исходные тексты хранятся локально. Параметры, модели и данные подчиняются условиям соответствующих источников.

```bash
python -m pip install -r requirements.txt
python -B work/tail/limit.py
python -B work/tail/single.py
python -B prepare_data.py --download --models 260K 15M 42M 110M
python -B work/tail/verify.py
python -B work/tail/launch.py 260K all 1 3
python -B work/tail/launch.py 15M all 2 3
python -B work/tail/launch.py 42M all 2 3
python -B work/tail/forecast_limit.py 110M 8
python -B work/tail/forecast_limit.py 110M 48
python -B work/tail/singleton.py
python -B work/tail/launch.py 110M all 2 3
python -B work/tail/check_forecast.py
python -B work/tail/quadratic.py
python -B work/tail/quadratic.py 260K 15M 42M
python -B work/tail/stats.py 260K 15M 42M 110M
```

Первая пара численных тестов не требует весов. Для повторного **расчёта с нуля** используйте отдельную копию проекта и перенесите готовые таблицы по [инструкции](work/tail/README.md). Обычный запуск продолжает частично выполненную серию, пропуская готовые контексты.

Для проверки на двух других семействах используем первые 24 токена первых 48 историй с родным токенизатором каждой модели. Тексты на выходе токенизаторов могут отличаться по длине. Для GPT-2 взята сторонняя 8-битная версия [readme-lm](https://github.com/magni-hq/readme-lm/tree/cc124cd4c4ca2452cbe25f8f77c6d0471897d68b/gpt2). Сценарий проверяет каждую часть весов перед распаковкой. Внешний код моделей не загружается.

```bash
python -B prepare_data.py --download --models Smol
python -B work/smol/prepare_smol.py
python -B work/gpt2mini/prepare_gpt2.py --fetch
python -B work/tail/external.py Smol GPT2
python -B work/tail/quadratic.py Smol
python -B work/tail/reframe.py 42M 110M Smol GPT2
python -B work/tail/comparison.py
python -B work/tail/figures.py
```

Наблюдения относятся к метрике выходного распределения на свободных координатах декодера. Редкость определяется условной вероятностью токена в данном контексте. Влияние частоты токена при обучении и причинная связь с качеством ответов требуют отдельных проверок.
