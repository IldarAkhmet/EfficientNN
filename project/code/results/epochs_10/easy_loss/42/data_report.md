# Данные: easy_loss

Размер: 6735. Классы 0/1: 2978/3757.
Длина токенов до усечения: min 4, медиана 11.0, среднее 13.59, p90 26.0, max 64.
Средний proxy loss: 0.0002.
Средняя попарная cosine-дистанция: 0.7870.

Примеры: короткий, медианный и длинный внутри выборки:

- index=2727, label=0, tokens=4: pathetic 
- index=13665, label=1, tokens=11: very entertaining , thought-provoking film 
- index=21750, label=1, tokens=64: there are n't too many films that can be as simultaneously funny , offbeat and heartwarming ( without a thick shmear of the goo , at least ) , but `` elling '' manages to do all three quite well , making it one of the year 's most enjoyable releases . 

Метка 0 — отрицательная тональность, 1 — положительная. Использован только train.
