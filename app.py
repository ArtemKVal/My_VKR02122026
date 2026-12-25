import logging
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from pathlib import Path

from network import MatrixFillerRecommenderNN, predict_ratio
from schema import ANGLE, FEATURES, MODEL_FILES, MODULUS, RATIO, STRENGTH, check_features

ROOT = Path(__file__).resolve().parent
(ROOT / "logs").mkdir(exist_ok=True)

logger = logging.getLogger("composites_app")
logger.setLevel(logging.INFO)
logger.propagate = False
# При изменении формы Streamlit выполняет файл заново. Добавляю обработчики журнала один раз.
if not logger.handlers:
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(ROOT / "logs/streamlit_app.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)

st.set_page_config(
    page_title="Прогноз свойств и рекомендация соотношения композитов",
    layout="wide",
)



# Загружаю модели один раз на процесс. После переобучения надо перезапустить приложение.
@st.cache_resource
def load_models(model_dir):
    direct = {target: joblib.load(model_dir / filename) for target, filename in MODEL_FILES.items()}
    for target, bundle in direct.items():
        check_features(target, bundle["features"])
    artifacts = joblib.load(model_dir / "nn_artifacts.joblib")
    check_features(RATIO, artifacts["features"])
    weights = torch.load(model_dir / "matrix_filler_nn.pt", map_location="cpu", weights_only=True)
    models = []
    # Для каждого набора весов восстанавливаю ту же сеть и проверяю порядок входов.
    for state, member in zip(weights, artifacts["members"], strict=True):
        check_features(RATIO, member["features"])
        model = MatrixFillerRecommenderNN(len(member["features"]))
        model.load_state_dict(state)
        models.append(model.eval())
    return direct, models, artifacts


def calculate(frame, targets, direct, models, artifacts):
    # Проверка общая для формы и файла. Расчёт начинаю только после проверки всех строк.
    x = validate_frame(frame, get_limits(ROOT, targets[0]))
    result = pd.DataFrame(index=frame.index)
    for target in targets:
        value = (predict_ratio(models, artifacts, x) if target == RATIO
                 else direct[target]["pipeline"].predict(x))
        result[f"Прогноз: {target}"] = value
    logger.info("Выполнен расчёт | цели=%s | строк=%d", targets, len(x))
    return result


from validation import get_limits, validate_frame

def quality(targets, direct):
    # Числа беру из результатов ноутбука, чтобы после обучения не править оценки в интерфейсе вручную.
    table = pd.read_csv(ROOT / "results/comparison.csv")
    intervals = pd.read_csv(ROOT / "results/paired_mse.csv").set_index("Цель")
    for target in targets:
        chosen = direct[target]["model_name"] if target in direct else intervals.loc[target, "Модель"]
        group = table[table["Цель"] == target].set_index("Модель")
        names = [chosen, "Dummy (mean)", "Dummy (median)"]
        score, base, med = group.loc[names, "RMSE"]
        ci = intervals.loc[target]
        # Меньшая ошибка в одном тесте ещё не даёт основания говорить об устойчивом выигрыше.
        detail = ("Ошибка выше, чем у среднего по обучающей выборке." if score > base
                  else "Устойчивого выигрыша перед средним не установлено." if ci["Нижняя 95%"] <= 0 <= ci["Верхняя 95%"]
                  else "Результат требует независимой проверки.")
        st.warning(f"**{target} · {chosen}**  \n"
                   f"RMSE на тесте **{score:.4f}** · среднее (Dummy) **{base:.4f}** · медиана **{med:.4f}** · "
                   f"R² **{group.loc[chosen, 'R2']:.4f}**. {detail}")
        if target == RATIO:
            st.info("Сеть оценивает историческое соотношение. Для выбора оптимального состава нужны испытания.")
    st.caption("Тест содержит 307 образцов. Чем ниже RMSE, тем точнее прогноз в среднем. "
               "Константы рассчитаны по 716 обучающим строкам. Для инженерного применения нужна независимая проверка.")

st.title("Прогноз свойств композиционных материалов")
st.caption("Учебный прототип. Результаты требуют проверки на независимых лабораторных данных.")
task = st.sidebar.radio("Задача", ["Свойства при растяжении", "Соотношение матрица-наполнитель"])
targets = [MODULUS, STRENGTH] if task == "Свойства при растяжении" else [RATIO]
features = FEATURES[targets[0]]
mode = st.sidebar.radio("Режим работы", ["Ручной ввод параметров", "Пакетный расчет по файлу"])
try:
    direct, models, artifacts = load_models(ROOT / "models")
    bounds = get_limits(ROOT, targets[0])
    default_values = bounds["default"].to_dict()
    # Показываю сравнение до ввода параметров, чтобы пользователь сразу видел ограничения модели.
    quality(targets, direct)
except (FileNotFoundError, ValueError, RuntimeError) as exc:
    logger.exception("Ошибка загрузки моделей")
    st.error(f"Ошибка загрузки моделей. Выполните Main.ipynb. {exc}")
    st.stop()

st.caption("Начальные значения — медианы обучающей выборки, для угла — мода. "
           "Ввод ограничен диапазонами подгонки моделей. Для ансамбля взято пересечение диапазонов трёх сетей.")
with st.expander("Допустимые значения"):
    st.dataframe(bounds[["minimum","maximum","default"]].rename(columns={
        "minimum":"Минимум", "maximum":"Максимум", "default":"По умолчанию"}))
if mode == "Ручной ввод параметров":
    # Собираю значения в форму. Запускаю расчёт по кнопке, когда заполнены все поля.
    with st.form("input_parameters"):
        st.subheader("Характеристики компонентов и нашивки")
        columns = st.columns(3)
        row = {}
        for index, feature in enumerate(features):
            with columns[index % 3]:
                row[feature] = (st.selectbox(feature, [0.0, 90.0], index=int(default_values[feature] == 90)) if feature == ANGLE
                                else st.number_input(feature, min_value=float(bounds.loc[feature,"minimum"]),
                                                max_value=float(bounds.loc[feature,"maximum"]),
                                                value=default_values[feature], format="%.6f",
                                                help=f"От {bounds.loc[feature,'minimum']:.8g} до {bounds.loc[feature,'maximum']:.8g}"))
        submitted = st.form_submit_button("Рассчитать", type="primary")
    if submitted:
        try:
            result = calculate(pd.DataFrame([row]), targets, direct, models, artifacts)
            for column, target in zip(result.columns, targets, strict=True):
                st.metric(target, f"{result[column].iloc[0]:.4f}")
        except (ValueError, RuntimeError) as exc:
            logger.exception("Ошибка ручного расчёта")
            st.error(str(exc))
else:
    st.subheader("Пакетный расчёт по CSV или XLSX")
    st.caption("При ошибке исправьте указанное поле и загрузите файл снова. Лишние столбцы игнорируются при расчёте.")
    # В шаблоне сохраняю названия вместе с единицами измерения. В формах 11 и 10 входов соответственно.
    template = pd.DataFrame([{feature: default_values[feature] for feature in features}])
    st.download_button("Скачать шаблон CSV", template.to_csv(index=False).encode("utf-8-sig"),
                       file_name="composites_template.csv", mime="text/csv")
    uploaded = st.file_uploader("Загрузите файл с признаками", type=["csv", "xlsx"])
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
            result = calculate(frame, targets, direct, models, artifacts)
            output = frame.assign(**{column: result[column] for column in result})
            st.dataframe(output.head(20))
            st.download_button("Скачать результаты CSV", output.to_csv(index=False).encode("utf-8-sig"),
                               file_name="predictions_composites.csv", mime="text/csv")
        except Exception as exc:
            logger.exception("Ошибка пакетного расчёта")
            st.error(str(exc))
