import numpy as np


# Вариант 43: Парковки/Сенсоры
# Студент: СолодиловКД
# Группа: ИВТБ-1303


# 1. Загрузка и подготовка типов

dtype = [
    ('ts', 'int32'),
    ('lot_id', 'int16'),
    ('occ', 'float32'),
    ('rate', 'float32'),
    ('viol', 'uint8'),
    ('entry', 'uint16')
]

data = np.genfromtxt(
    'data.csv',
    delimiter=',',
    names=True,
    dtype=dtype
)

print('1. Загрузка данных')
print('Количество строк:', data.shape[0])
print('Объем памяти, байт:', data.nbytes)
print('Объем памяти, Мбайт:', round(data.nbytes / 1024 / 1024, 4))


# Проверка NaN и Inf в числовых полях

numeric_fields = ['occ', 'rate', 'entry']

nan_count = 0
inf_count = 0
total_count = 0

for field in numeric_fields:
    values = data[field].astype('float64')
    nan_count += np.isnan(values).sum()
    inf_count += np.isinf(values).sum()
    total_count += values.size

bad_percent = (nan_count + inf_count) / total_count * 100

print('Количество NaN:', nan_count)
print('Количество Inf:', inf_count)
print('Доля NaN и Inf:', round(bad_percent, 4), '%')

if bad_percent > 3:
    print('Предупреждение: NaN и Inf больше 3%')

np.save('raw_array.npy', data)


# 2. Векторизованная фильтрация и очистка

bad_occ = (data['occ'] < 0) | (data['occ'] > 100)
bad_rate = data['rate'] < 0

entry_p99 = np.percentile(data['entry'], 99)
bad_entry = data['entry'] > entry_p99

bad_rows = bad_occ | bad_rate | bad_entry

print('\n2. Очистка данных')
print('Количество строк с аномалиями:', bad_rows.sum())
print('Доля строк с аномалиями:', round(bad_rows.mean() * 100, 4), '%')

cleaned = data.copy()

cleaned['occ'] = np.clip(cleaned['occ'], 0, 100)
cleaned['rate'] = np.where(cleaned['rate'] < 0, 0, cleaned['rate'])
cleaned['entry'] = np.clip(cleaned['entry'], 0, entry_p99).astype('uint16')

np.save('cleaned_array.npy', cleaned)


# 3. Группировка и нормализация

groups, inverse, counts = np.unique(
    cleaned['lot_id'],
    return_inverse=True,
    return_counts=True
)

mean_occ = np.zeros(len(groups), dtype='float32')
std_occ = np.zeros(len(groups), dtype='float32')
max_rate = np.zeros(len(groups), dtype='float32')

for i in range(len(groups)):
    mask = inverse == i
    mean_occ[i] = cleaned['occ'][mask].mean()
    std_occ[i] = cleaned['occ'][mask].std()
    max_rate[i] = cleaned['rate'][mask].max()

print('\n3. Группировка по lot_id')
print('Количество групп:', len(groups))

group_table = np.zeros(
    len(groups),
    dtype=[
        ('lot_id', 'int16'),
        ('count', 'int32'),
        ('mean_occ', 'float32'),
        ('max_rate', 'float32')
    ]
)

group_table['lot_id'] = groups
group_table['count'] = counts
group_table['mean_occ'] = mean_occ
group_table['max_rate'] = max_rate

print('Первые 10 групп:')
print(group_table[:10])


# Z-score нормализация occ по группам

occ_z = np.zeros(cleaned.shape[0], dtype='float32')

for i in range(len(groups)):
    mask = inverse == i

    if std_occ[i] == 0:
        occ_z[mask] = 0
    else:
        occ_z[mask] = (cleaned['occ'][mask] - mean_occ[i]) / std_occ[i]

normalized_dtype = cleaned.dtype.descr + [('occ_z', 'float32')]
normalized = np.empty(cleaned.shape, dtype=normalized_dtype)

for name in cleaned.dtype.names:
    normalized[name] = cleaned[name]

normalized['occ_z'] = occ_z

np.save('normalized_array.npy', normalized)


# 4. Скользящее окно и разница

k = 25

occ = cleaned['occ'].astype('float64')
cumsum = np.cumsum(np.insert(occ, 0, 0))
moving_avg = (cumsum[k:] - cumsum[:-k]) / k

occ_ma25 = np.empty_like(occ)
occ_ma25[:k - 1] = np.nan
occ_ma25[k - 1:] = moving_avg

rate = cleaned['rate'].astype('float64')

rate_diff = np.empty_like(rate)
rate_diff[0] = 0
rate_diff[1:] = np.diff(rate)

print('\n4. Скользящее среднее и разница')
print('Первые 10 значений occ_ma25:')
print(occ_ma25[:10])
print('Первые 10 значений rate_diff:')
print(rate_diff[:10])


# Добавляем occ_ma25 и rate_diff в массив

work_dtype = normalized.dtype.descr + [
    ('occ_ma25', 'float32'),
    ('rate_diff', 'float32')
]

work = np.empty(normalized.shape, dtype=work_dtype)

for name in normalized.dtype.names:
    work[name] = normalized[name]

work['occ_ma25'] = occ_ma25.astype('float32')
work['rate_diff'] = rate_diff.astype('float32')


# 5. Производные признаки

income_est = cleaned['rate'] * cleaned['entry']

viol_per_entry = np.where(
    cleaned['entry'] > 0,
    cleaned['viol'] / cleaned['entry'],
    0
)

income_est = np.nan_to_num(income_est, nan=0, posinf=0, neginf=0)
viol_per_entry = np.nan_to_num(viol_per_entry, nan=0, posinf=0, neginf=0)

feature_dtype = work.dtype.descr + [
    ('income_est', 'float32'),
    ('viol_per_entry', 'float32')
]

features = np.empty(work.shape, dtype=feature_dtype)

for name in work.dtype.names:
    features[name] = work[name]

features['income_est'] = income_est.astype('float32')
features['viol_per_entry'] = viol_per_entry.astype('float32')

print('\n5. Производные признаки')
print('Добавлены поля income_est и viol_per_entry')


# 6. Условная агрегация по группам

high_occ = cleaned['occ'] > 80

conditional_stats = np.zeros(
    len(groups),
    dtype=[
        ('lot_id', 'int16'),
        ('mean_conditional', 'float32'),
        ('median_conditional', 'float32'),
        ('p90_conditional', 'float32')
    ]
)

conditional_stats['lot_id'] = groups

for i in range(len(groups)):
    mask = (inverse == i) & high_occ
    values = cleaned['rate'][mask]

    if values.size > 0:
        conditional_stats['mean_conditional'][i] = values.mean()
        conditional_stats['median_conditional'][i] = np.median(values)
        conditional_stats['p90_conditional'][i] = np.percentile(values, 90)
    else:
        conditional_stats['mean_conditional'][i] = 0
        conditional_stats['median_conditional'][i] = 0
        conditional_stats['p90_conditional'][i] = 0

conditional_array = np.column_stack([
    conditional_stats['lot_id'],
    conditional_stats['mean_conditional'],
    conditional_stats['median_conditional']
])

print('\n6. Условная агрегация')
print('Первые 10 строк:')
print(conditional_stats[:10])
print('Массив формы:', conditional_array.shape)


# 7. Лаговые признаки

prev_occ = np.roll(cleaned['occ'], 1)
prev_occ[0] = cleaned['occ'][0]

occ_lag_diff = cleaned['occ'] - prev_occ

growth_count = np.sum(occ_lag_diff > 0)
fall_count = np.sum(occ_lag_diff < 0)
same_count = np.sum(occ_lag_diff == 0)

print('\n7. Лаговые признаки')
print('Рост:', growth_count)
print('Падение:', fall_count)
print('Без изменений:', same_count)

print('Доля роста:', round(growth_count / data.shape[0] * 100, 4), '%')
print('Доля падения:', round(fall_count / data.shape[0] * 100, 4), '%')

signs = np.sign(occ_lag_diff)
unique_signs, sign_counts = np.unique(signs, return_counts=True)

print('Распределение знаков:')
print(unique_signs)
print(sign_counts)

lag_dtype = features.dtype.descr + [
    ('prev_occ', 'float32'),
    ('occ_lag_diff', 'float32')
]

with_lags = np.empty(features.shape, dtype=lag_dtype)

for name in features.dtype.names:
    with_lags[name] = features[name]

with_lags['prev_occ'] = prev_occ.astype('float32')
with_lags['occ_lag_diff'] = occ_lag_diff.astype('float32')


# 8. Групповая робастная замена выбросов

iqr_fixed = with_lags.copy()
replaced_by_group = np.zeros(len(groups), dtype='int32')

for i in range(len(groups)):
    mask = inverse == i
    values = iqr_fixed['occ'][mask]

    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    median_value = np.median(values)

    outliers = mask & (
        (iqr_fixed['occ'] < lower) |
        (iqr_fixed['occ'] > upper)
    )

    replaced_by_group[i] = outliers.sum()

    iqr_fixed['occ'] = np.where(
        outliers,
        median_value,
        iqr_fixed['occ']
    )

print('\n8. IQR-обработка выбросов')
print('Количество замен по группам:')
print(np.column_stack([groups, replaced_by_group]))

print('Всего заменено:', replaced_by_group.sum())
print(
    'Общая доля изменённых записей:',
    round(replaced_by_group.sum() / data.shape[0] * 100, 4),
    '%'
)


# 9. Проверка согласованности и логической целостности

bad_logic = (
    (iqr_fixed['occ'] < 0) |
    (iqr_fixed['occ'] > 100) |
    (iqr_fixed['rate'] < 0) |
    ((iqr_fixed['entry'] == 0) & (iqr_fixed['viol'] > 0))
)

print('\n9. Проверка логической целостности')
print('Количество нарушений:', bad_logic.sum())
print('Доля нарушений:', round(bad_logic.mean() * 100, 4), '%')

logic_fixed = iqr_fixed.copy()

logic_fixed['occ'] = np.clip(logic_fixed['occ'], 0, 100)
logic_fixed['rate'] = np.where(logic_fixed['rate'] < 0, 0, logic_fixed['rate'])

logic_fixed['viol'] = np.where(
    logic_fixed['entry'] == 0,
    0,
    logic_fixed['viol']
).astype('uint8')


# 10. Частотный анализ и сжатие редких категорий

lot_values, lot_counts = np.unique(logic_fixed['lot_id'], return_counts=True)

lot_share = lot_counts / data.shape[0]
rare_lots = lot_values[lot_share < 0.01]

compressed = logic_fixed.copy()

rare_mask = np.isin(compressed['lot_id'], rare_lots)

compressed['lot_id'] = np.where(
    rare_mask,
    0,
    compressed['lot_id']
).astype('int16')

print('\n10. Частотный анализ категорий')
print('Редкие lot_id:')
print(rare_lots)
print('Количество заменённых на OTHER:', rare_mask.sum())
print('Доля OTHER:', round(rare_mask.mean() * 100, 4), '%')


# Дополнительно по варианту: корреляция rate/occ

corr = np.corrcoef(
    compressed['rate'].astype('float64'),
    compressed['occ'].astype('float64')
)[0, 1]

print('\nКорреляция rate/occ:', round(corr, 4))


# Сохранение финального массива

np.save('final_array.npy', compressed)

print('\nФинальный массив сохранён в final_array.npy')