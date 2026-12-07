import logging
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

os.makedirs("logs", exist_ok=True)

logger = logging.getLogger("composites_app")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler("logs/streamlit_app.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)

st.set_page_config(
    page_title="Прогноз свойств и рекомендация соотношения композитов",
    layout="wide",
)


class MatrixFillerRecommenderNN(nn.Module):
    def __init__(self, in_features: int = 12, hidden_1: int = 64, hidden_2: int = 32, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@st.cache_resource
def load_models():
    logger.info("Загрузка моделей и артефактов из каталога models/")
    mod_bundle = joblib.load("models/best_regressor_modulus.joblib") if os.path.exists("models/best_regressor_modulus.joblib") else None
    str_bundle = joblib.load("models/best_regressor_strength.joblib") if os.path.exists("models/best_regressor_strength.joblib") else None
    nn_art = joblib.load("models/nn_artifacts.joblib") if os.path.exists("models/nn_artifacts.joblib") else None

    nn_model = None
    if nn_art is not None and os.path.exists("models/matrix_filler_nn.pt"):
        nn_model = MatrixFillerRecommenderNN(in_features=len(nn_art["features"]))
        nn_model.load_state_dict(torch.load("models/matrix_filler_nn.pt", map_location="cpu"))
        nn_model.eval()

    return mod_bundle, str_bundle, nn_model, nn_art


st.title("Информационно-аналитический модуль для композиционных материалов")
st.caption("Прогноз модуля упругости и прочности при растяжении + рекомендация соотношения матрица-наполнитель")

mod_bundle, str_bundle, nn_model, nn_art = load_models()

if mod_bundle is None or str_bundle is None or nn_model is None or nn_art is None:
    logger.warning("Не найдены файлы моделей в каталоге models/")
    st.warning(
        "Файлы обученных моделей в каталоге 'models/' не найдены. "
        "Сначала выполните ячейки подразделов 2.2 и 2.4 в Jupyter Notebook."
    )
    st.stop()

mode = st.sidebar.radio("Режим работы", ["Ручной ввод параметров", "Пакетный расчет по файлу"])

default_values = {
    "Соотношение матрица-наполнитель": 2.91,
    "Плотность, кг/м3": 1977.0,
    "модуль упругости, ГПа": 740.0,
    "Количество отвердителя, м.%": 110.5,
    "Содержание эпоксидных групп,%_2": 22.2,
    "Температура вспышки, С_2": 286.0,
    "Поверхностная плотность, г/м2": 452.0,
    "Потребление смолы, г/м2": 219.0,
    "Угол нашивки, град": 0.0,
    "Шаг нашивки": 6.9,
    "Плотность нашивки": 57.3,
    "Модуль упругости при растяжении, ГПа": 73.3,
    "Прочность при растяжении, МПа": 2460.0,
}

all_ui_features = list(dict.fromkeys(list(mod_bundle["features"]) + list(nn_art["features"])))

if mode == "Ручной ввод параметров":
    st.subheader("Ввод характеристик компонентов, режимов и параметров нашивки")
    input_data = dict(default_values)
    cols_ui = st.columns(3)

    for idx, feat in enumerate(all_ui_features):
        with cols_ui[idx % 3]:
            if feat == "Угол нашивки, град":
                val = st.selectbox(feat, options=[0.0, 90.0], index=0)
            else:
                val = st.number_input(feat, value=float(default_values.get(feat, 0.0)), format="%.4f")
            input_data[feat] = float(val)

    if st.button("Рассчитать прогноз и рекомендацию", type="primary"):
        try:
            x_reg_df = pd.DataFrame([{k: input_data.get(k, default_values.get(k, 0.0)) for k in mod_bundle["features"]}])
            pred_mod = float(mod_bundle["pipeline"].predict(x_reg_df)[0])
            pred_str = float(str_bundle["pipeline"].predict(x_reg_df)[0])

            x_nn_arr = np.array(
                [[input_data.get(k, default_values.get(k, 0.0)) for k in nn_art["features"]]],
                dtype=np.float32,
            )
            x_nn_sc = nn_art["scaler_x"].transform(x_nn_arr).astype(np.float32)
            with torch.no_grad():
                pred_ratio = float(nn_model(torch.from_numpy(x_nn_sc)).numpy()[0, 0])

            logger.info(
                "Ручной расчет выполнен | модуль=%.4f ГПа | прочность=%.2f МПа | рекомендация=%.4f",
                pred_mod,
                pred_str,
                pred_ratio,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Модуль упругости при растяжении, ГПа", f"{pred_mod:.4f}")
            m2.metric("Прочность при растяжении, МПа", f"{pred_str:.2f}")
            m3.metric("Рекомендуемое соотношение матрица-наполнитель", f"{pred_ratio:.4f}")
        except Exception as exc:
            logger.exception("Ошибка при выполнении ручного расчета: %s", exc)
            st.error(f"Ошибка при расчете: {exc}")

else:
    st.subheader("Пакетный расчет по таблице (CSV или XLSX)")
    uploaded = st.file_uploader("Загрузите файл с признаками", type=["csv", "xlsx"])
    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
            required_cols = list(dict.fromkeys(list(mod_bundle["features"]) + list(nn_art["features"])))
            missing_cols = [c for c in required_cols if c not in df_up.columns]
            if missing_cols:
                logger.warning("В загруженном файле %s отсутствуют столбцы: %s", uploaded.name, missing_cols)
                st.error(f"В файле не хватает столбцов: {missing_cols}")
            else:
                x_reg_df = df_up[mod_bundle["features"]]
                df_out = df_up.copy()
                df_out["Прогноз_модуль_упругости_ГПа"] = mod_bundle["pipeline"].predict(x_reg_df)
                df_out["Прогноз_прочность_МПа"] = str_bundle["pipeline"].predict(x_reg_df)

                x_nn_sc = nn_art["scaler_x"].transform(df_up[nn_art["features"]].values.astype(np.float32)).astype(np.float32)
                with torch.no_grad():
                    df_out["Рекомендация_соотношение_матрица_наполнитель"] = nn_model(torch.from_numpy(x_nn_sc)).numpy().ravel()

                logger.info("Пакетный расчет выполнен для файла %s (%d строк)", uploaded.name, len(df_out))
                st.dataframe(df_out.head(20), use_container_width=True)
                csv_bytes = df_out.to_csv(index=False).encode("utf-8-sig")
                st.download_button("Скачать результаты (CSV)", data=csv_bytes, file_name="predictions_composites.csv", mime="text/csv")
        except Exception as exc:
            logger.exception("Ошибка при пакетном расчете файла %s: %s", uploaded.name, exc)
            st.error(f"Ошибка при обработке файла: {exc}")
