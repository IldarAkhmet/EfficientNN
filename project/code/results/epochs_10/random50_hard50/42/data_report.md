# Данные: random50_hard50

Размер: 6735. Классы 0/1: 2978/3757.
Длина токенов до усечения: min 4, медиана 10.0, среднее 13.57, p90 27.0, max 65.
Средний proxy loss: 0.3984.
Средняя попарная cosine-дистанция: 0.8498.

Примеры: короткий, медианный и длинный внутри выборки:

- index=331, label=1, tokens=4: men 
- index=60327, label=0, tokens=10: since freddy got fingered 
- index=19493, label=1, tokens=65: 's hard to imagine anyone managing to steal a movie not only from charismatic rising star jake gyllenhaal but also from accomplished oscar winners susan sarandon , dustin hoffman and holly hunter , yet newcomer ellen pompeo pulls off the feat with aplomb 

Метка 0 — отрицательная тональность, 1 — положительная. Использован только train.

Selection: Top proxy-loss examples from the existing hard pool; random component sampled from train excluding the complete hard pool, separately per class
Hard: 3368; random: 3367; exact hard fraction: 0.500074.
