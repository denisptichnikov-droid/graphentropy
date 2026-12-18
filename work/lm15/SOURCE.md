# Stories15M

Модель [Karpathy tinyllamas](https://huggingface.co/karpathy/tinyllamas). Указана лицензия MIT. Файл лицензии проекта llama2.c находится в соседнем каталоге lm_pretrain. Файлы весов и токенизатора получены из [зеркала treeform/llama2.nim](https://github.com/treeform/llama2.nim/tree/b6a16604a3e0fa30319fdbd4d51f287ce2e67801). Проверены Git blob SHA-1, структура заголовка и размеры массивов. Веса загружены из бинарных данных, загрузки чужого Python-кода нет.

| Файл | Git SHA-1 | SHA-256 |
|---|---|---|
| stories15M.bin | a84ed9f6c29346c958a09bfecf9b468750842b72 | cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a |
| tokenizer.bin | e6c1b23ec0c18ebfd7162ef838a77d559b7e3316 | 50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361 |

Модель имеет 15 191 712 параметров, 6 блоков, 288 скрытых координат, 6 голов, контекст до 256 токенов, словарь 32 000 токенов. Сравнение с 260K носит описательный характер. Помимо масштаба различаются токенизатор, число блоков и устройство внимания.
