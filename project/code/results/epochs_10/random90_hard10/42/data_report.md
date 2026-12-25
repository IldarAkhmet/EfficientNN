# Данные: random90_hard10

Размер: 6735. Классы 0/1: 2978/3757.
Длина токенов до усечения: min 4, медиана 11.0, среднее 14.61, p90 28.0, max 65.
Средний proxy loss: 0.3610.
Средняя попарная cosine-дистанция: 0.8384.

Примеры: короткий, медианный и длинный внутри выборки:

- index=2083, label=1, tokens=4: complex 
- index=65802, label=1, tokens=11: the one-liners are snappy 
- index=19493, label=1, tokens=65: 's hard to imagine anyone managing to steal a movie not only from charismatic rising star jake gyllenhaal but also from accomplished oscar winners susan sarandon , dustin hoffman and holly hunter , yet newcomer ellen pompeo pulls off the feat with aplomb 

Метка 0 — отрицательная тональность, 1 — положительная. Использован только train.

Selection: Top proxy-loss examples from the existing hard pool; random component sampled from train excluding the complete hard pool, separately per class
Hard: 674; random: 6061; exact hard fraction: 0.100074.
