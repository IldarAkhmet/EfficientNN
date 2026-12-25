# Данные: medium_difficulty

Размер: 6735. Классы 0/1: 2978/3757.
Длина токенов до усечения: min 4, медиана 13.0, среднее 16.14, p90 31.0, max 68.
Средний proxy loss: 0.0003.
Средняя попарная cosine-дистанция: 0.8408.

Примеры: короткий, медианный и длинный внутри выборки:

- index=790, label=1, tokens=4: thank 
- index=30574, label=0, tokens=13: lots of boring talking heads , etc. -- 
- index=42423, label=1, tokens=68: it 's hard to imagine anyone managing to steal a movie not only from charismatic rising star jake gyllenhaal but also from accomplished oscar winners susan sarandon , dustin hoffman and holly hunter , yet newcomer ellen pompeo pulls off the feat with aplomb . 

Метка 0 — отрицательная тональность, 1 — положительная. Использован только train.

Selection: Uniform sample from loss ranks [40%, 60%) within each class; ties broken by train index
