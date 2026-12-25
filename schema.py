"""Единый контракт входов для обучения и приложения."""
RATIO = "Соотношение матрица-наполнитель"
MODULUS = "Модуль упругости при растяжении, ГПа"
STRENGTH = "Прочность при растяжении, МПа"
ANGLE = "Угол нашивки, град"
# Модуль компонента известен заранее. Модуль при растяжении измеряют после изготовления, его исключаю.
NN_FEATURES = [
    "Плотность, кг/м3", "модуль упругости, ГПа", "Количество отвердителя, м.%",
    "Содержание эпоксидных групп,%_2", "Температура вспышки, С_2",
    "Поверхностная плотность, г/м2", "Потребление смолы, г/м2",
    ANGLE, "Шаг нашивки", "Плотность нашивки",
]
# Для прогноза свойств состав известен. В третьей задаче само соотношение становится ответом.
DIRECT_FEATURES = [RATIO, *NN_FEATURES]
FEATURES = {MODULUS: DIRECT_FEATURES, STRENGTH: DIRECT_FEATURES, RATIO: NN_FEATURES}
MODEL_FILES = {MODULUS: "best_regressor_modulus.joblib", STRENGTH: "best_regressor_strength.joblib"}


def check_features(target, columns):
    # Проверяю и состав, и порядок признаков. Перепутанные столбцы тоже испортят прогноз.
    forbidden = {target, MODULUS, STRENGTH}
    if set(columns) & forbidden or list(columns) != FEATURES[target]:
        raise ValueError(f"Недопустимый набор признаков для цели {target}: {columns}")
