"""Диапазоны фактически использованных обучающих строк и проверка обоих режимов ввода."""
import numpy as np
import pandas as pd
from schema import FEATURES, ANGLE, RATIO, MODULUS, STRENGTH


def save_ranges(train, direct, winners, nn_art, out):
    rows = []
    for task in (MODULUS, RATIO):
        # Беру фактические границы после фильтрации обучающих строк. У сетей они могут отличаться.
        scalers = ([m['scaler_x'] for m in nn_art['members']] if task == RATIO else
                   [direct[t, winners[t]].steps[0][1] for t in (MODULUS, STRENGTH)])
        for i, feature in enumerate(FEATURES[task]):
            # Пересечение диапазонов оставляет значения, допустимые для всех моделей этой формы.
            low = max(float(s.data_min_[i]) for s in scalers)
            high = min(float(s.data_max_[i]) for s in scalers)
            assert low < high
            values = train[feature]
            # Медиана устойчива к редким значениям. Для угла выбираю самый частый вариант, чтобы не получить 45°.
            default = values.mode().iloc[0] if feature == ANGLE else values.median()
            rows.append(dict(task=task, feature=feature, minimum=low, maximum=high,
                             default=float(np.clip(default, low, high))))
    pd.DataFrame(rows).to_csv(out/'input_ranges.csv', index=False)


def get_limits(root, task):
    # Сохраняю точность чисел при чтении, иначе допустимую границу можно принять за превышение.
    ranges = pd.read_csv(root/'results'/'input_ranges.csv', float_precision="round_trip")
    bounds = ranges[ranges.task == task].set_index("feature")
    if list(bounds.index) != FEATURES[task] or not np.isfinite(bounds[['minimum','maximum','default']]).all().all():
        raise ValueError("Нарушена схема входных диапазонов. Повторите обучение.")
    return bounds


def validate_frame(frame, bounds):
    if frame.empty:
        raise ValueError("Таблица не содержит строк.")
    if not frame.columns.is_unique:
        raise ValueError("Повторяются названия столбцов.")
    missing = [c for c in bounds.index if c not in frame]
    if missing:
        raise ValueError("Отсутствуют столбцы — " + ", ".join(missing))
    # Привожу столбцы к порядку обучения. Текст, пропуски и бесконечности должны остановить расчёт.
    x = frame.loc[:, bounds.index].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Введите конечные числа без пропусков.")
    # Для угла проверки интервала [0, 90] мало. Между крайними значениями вариантов в обучении нет.
    if not x[ANGLE].isin([0,90]).all():
        raise ValueError("Угол нашивки допускает только 0° и 90°.")
    for col, row in bounds.iterrows():
        bad = ~x[col].between(row.minimum, row.maximum)
        if bad.any():
            pos = np.flatnonzero(bad)[0] + 1
            raise ValueError(f"Строка данных {pos}, поле «{col}» вне диапазона обучения "
                             f"[{row.minimum:.8g}, {row.maximum:.8g}]. Расчёт остановлен.")
    return x
