"""Подготовка, диагностика и воспроизводимый протокол оценки."""
from copy import deepcopy
from pathlib import Path
import logging

import joblib
import numpy as np
import pandas as pd
from scipy.stats import shapiro
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from network import MatrixFillerRecommenderNN, predict_member, predict_ratio
from schema import ANGLE, FEATURES, MODEL_FILES, RATIO, check_features

# Фиксирую разбиение, чтобы при смене способа соединения сравнивать одни и те же образцы.
SEED = 42
NN_SEEDS = (42, 123, 2026)
NN_NAME = "MLP (ансамбль 3 сидов)"
DUMMIES = {"Dummy (mean)": "mean", "Dummy (median)": "median"}
SCORING = {"MSE": "neg_mean_squared_error", "RMSE": "neg_root_mean_squared_error", "MAE": "neg_mean_absolute_error", "R2": "r2"}
LOG = logging.getLogger(__name__)


def load_data():
    bp = pd.read_excel("X_bp.xlsx", index_col=0)
    nup = pd.read_excel("X_nup.xlsx", index_col=0)
    # Проверяю уникальность индексов. Совпадение индексов ещё не подтверждает, что это один образец.
    data = bp.join(nup, how="inner", validate="one_to_one")
    if not np.isfinite(data.to_numpy(dtype=float)).all() or data.duplicated().any():
        raise ValueError("Исходные таблицы содержат нечисловые, неполные или повторяющиеся строки")
    if set(data[ANGLE].unique()) != {0, 90}:
        raise ValueError("Угол нашивки должен принимать значения 0 или 90 градусов")
    for target, features in FEATURES.items():
        check_features(target, features)
        if not set([target, *features]).issubset(data.columns):
            raise ValueError(f"Не хватает исходных столбцов для {target}")
    return bp, nup, data


def split_data(data):
    # Сразу откладываю 30 %. Даже границы выбросов по этим строкам подбирать нельзя.
    return train_test_split(data, test_size=0.30, random_state=SEED)


def source_diagnostics(bp, nup, train):
    # Сравниваю первые строки с остальными. Доля дробных значений помогает увидеть смену структуры.
    blocks = {"BP 0–22": bp.iloc[:23], "BP 23–1022": bp.iloc[23:],
              "NUP 0–39": nup.iloc[:40], "NUP 40–1039": nup.iloc[40:]}
    rows = []
    for name, block in blocks.items():
        for col, values in block.items():
            first = values.to_numpy()
            n_dec = sum(np.abs(first - np.round(first, 3)) > 1e-8)
            rows.append({"Блок": name, "Переменная": col, "n": len(values),
                         "Уникальные, доля": values.nunique() / len(values),
                         "Свыше 3 знаков, доля": n_dec / len(values),
                         "Shapiro W": shapiro(first).statistic if values.nunique() > 2 else np.nan,
                         "Shapiro p": shapiro(first).pvalue if values.nunique() > 2 else np.nan,
                         "Лаг 1": values.autocorr()})
    mi_rows = []
    rng = np.random.default_rng(SEED)
    for target, features in FEATURES.items():
        x = train[features]
        y = train[target].to_numpy()
        settings = {"discrete_features": [col == ANGLE for col in features], "random_state": SEED}
        mi = mutual_info_regression(x, y, **settings)
        # Перемешиваю ответы, сохраняя зависимости между входами. За одну перестановку беру максимум MI.
        # Так учитываю, что у каждой цели проверяю сразу несколько признаков.
        null_max = [mutual_info_regression(x, rng.permutation(y), **settings).max() for _ in range(99)]
        mi_rows.extend({"Цель": target, "Признак": col, "MI": value,
                        "p maxT (99 перестановок)": (1 + np.sum(np.asarray(null_max) >= value)) / 100}
                       for col, value in zip(features, mi, strict=True))
    info = pd.DataFrame(mi_rows)
    # maxT контролирует семейство входов одной цели. Ещё три семейства учитываем по Бонферрони.
    info["p FWER (32 пары)"] = (info["p maxT (99 перестановок)"] * len(FEATURES)).clip(upper=1)
    return pd.DataFrame(rows), info


def iqr_mask(x):
    # Для угла есть два допустимых значения. Квартильный фильтр здесь не нужен.
    continuous = x.drop(columns=ANGLE)
    quartiles = continuous.quantile([0.25, 0.75])
    q1, q3 = quartiles.iloc[0], quartiles.iloc[1]
    span = 1.5 * (q3 - q1)
    return ((continuous >= q1 - span) & (continuous <= q3 + span)).all(axis=1)


class IQRRegressor(RegressorMixin, BaseEstimator):
    """Фильтрует строки только в fit; сохранённый Pipeline принимает все входы."""
    def __init__(self, pipeline, filter_iqr=True):
        self.pipeline = pipeline
        self.filter_iqr = filter_iqr

    def fit(self, x, y):
        # На каждом фолде границы считаю заново и удаляю одни и те же строки из X и y.
        mask = iqr_mask(x) if self.filter_iqr else pd.Series(True, index=x.index)
        self.pipeline_ = self.pipeline.fit(x.loc[mask], y.loc[mask])
        self.n_fit_ = int(mask.sum())
        return self

    def predict(self, x):
        # На проверке оставляю все строки, включая редкие сочетания признаков.
        return self.pipeline_.predict(x)


# Задаю сетки до просмотра тестовых ошибок. Сравниваю линейные и нелинейные модели.
def candidate_grids():
    return {
        "Ridge": (Ridge(), {"alpha": [0.01, 0.1, 1, 10, 100, 1000]}),
        "Random Forest": (RandomForestRegressor(random_state=SEED),
                          {"n_estimators": [100], "max_depth": [3, 6, None], "min_samples_leaf": [5, 15]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED),
                              {"n_estimators": [30, 80], "max_depth": [1, 2], "learning_rate": [0.03, 0.07]}),
        "ElasticNet": (ElasticNet(max_iter=10000), {"alpha": [0.001, 0.1, 1, 10], "l1_ratio": [0.25, 0.75]}),
        "KNN": (KNeighborsRegressor(), {"n_neighbors": [10, 30, 80], "weights": ["uniform", "distance"]}),
        "SVR": (SVR(), {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.1]}),
    }


def fit_direct(train, splits):
    fitted, fold_rows, parameters, winners = {}, [], [], {}
    for target in MODEL_FILES:
        features = FEATURES[target]
        x, y = train[features], train[target]
        for name, (model, grid) in candidate_grids().items():
            # Масштабирование входит в конвейер. Иначе минимум и максимум могут попасть из проверочного фолда.
            pipeline = make_pipeline(MinMaxScaler(), model)
            prefix = pipeline.steps[-1][0]
            # Для подбора и отчёта использую одни фолды. Такая CV может давать слишком низкую ошибку.
            search = GridSearchCV(
                IQRRegressor(pipeline), {f"pipeline__{prefix}__{k}": v for k, v in grid.items()},
                scoring=SCORING, refit="RMSE", cv=splits, error_score="raise",
            ).fit(x, y)
            fitted[target, name] = search.best_estimator_.pipeline_
            parameters.append({"Цель": target, "Модель": name, "Параметры": search.best_params_,
                               "N fit": search.best_estimator_.n_fit_})
            for fold in range(len(splits)):
                # У sklearn ошибки записаны с минусом. Возвращаю обычный знак, у R² знак оставляю как есть.
                scores = {m: search.cv_results_[f"split{fold}_test_{m}"][search.best_index_] *
                          (1 if m == "R2" else -1) for m in SCORING}
                fold_rows.append({"Цель": target, "Модель": name, "Фолд": fold + 1, **scores})
            LOG.info("%s | %s | CV RMSE %.6f", target, name, -search.best_score_)
        scores = cv_summary(pd.DataFrame(fold_rows))
        # Здесь выбираю среди регрессий. Отдельно проверю, удалось ли обойти константу.
        winners[target] = scores.loc[scores["Цель"].eq(target)].sort_values("CV RMSE").iloc[0]["Модель"]
    return fitted, fold_rows, pd.DataFrame(parameters), winners


def fit_dummies(train, splits):
    fitted, fold_rows = {}, []
    for target, features in FEATURES.items():
        x, y = train[features], train[target]
        for name, strategy in DUMMIES.items():
            # Для CV среднее и медиану пересчитываю внутри каждого фолда. Для теста использую только train.
            model = DummyRegressor(strategy=strategy)
            scores = cross_validate(model, x, y, scoring=SCORING, cv=splits, error_score="raise")
            fitted[target, name] = model.fit(x, y)
            for fold in range(len(splits)):
                fold_rows.append({"Цель": target, "Модель": name, "Фолд": fold + 1,
                                  **{m: scores[f"test_{m}"][fold] * (1 if m == "R2" else -1)
                                     for m in SCORING}})
    return fitted, fold_rows


def fit_member(train, seed):
    features = FEATURES[RATIO]
    # Оставляю 15 % текущей обучающей части для выбора эпохи. Внешний фолд остаётся нетронутым.
    fit, val = train_test_split(train, test_size=0.15, random_state=seed)
    fit = fit.loc[iqr_mask(fit[features])]
    # У каждого запуска свои шкалы входов и ответа. Сохраняю обе вместе с номером запуска.
    scaler_x = MinMaxScaler().fit(fit[features])
    scaler_y = StandardScaler().fit(fit[[RATIO]].to_numpy())
    artifacts = {"features": features, "seed": seed, "scaler_x": scaler_x, "scaler_y": scaler_y,
                 "n_fit": len(fit), "n_val": len(val)}

    # Проверочные данные преобразую по тем же шкалам, повторно fit не вызываю.
    def tensors(data):
        return (torch.as_tensor(scaler_x.transform(data[features]), dtype=torch.float32),
                torch.as_tensor(scaler_y.transform(data[[RATIO]].to_numpy()), dtype=torch.float32))

    torch.manual_seed(seed)
    # Отдельный генератор фиксирует порядок мини-пакетов при повторном обучении.
    train_iter = DataLoader(TensorDataset(*tensors(fit)), batch_size=32, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
    x_val, y_val = tensors(val)
    model = MatrixFillerRecommenderNN(len(features))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    criterion = nn.MSELoss()
    best_loss, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, 121):
        model.train()
        for x_batch, y_batch in train_iter:
            optimizer.zero_grad()
            criterion(model(x_batch), y_batch).backward()
            optimizer.step()
        # На проверке отключаю Dropout, чтобы случайные маски не меняли оценку эпохи.
        model.eval()
        with torch.inference_mode():
            loss = criterion(model(x_val), y_val).item()
        history.append(loss)
        if loss < best_loss - 1e-5:
            # Копирую веса. Обычная ссылка менялась бы вместе с сетью на следующих эпохах.
            best_loss, best_epoch, best_state = loss, epoch, deepcopy(model.state_dict())
        # Останавливаюсь после 12 эпох без улучшения и восстанавливаю лучшую версию.
        if epoch - best_epoch >= 12:
            break
    model.load_state_dict(best_state)
    artifacts["best_epoch"] = best_epoch
    artifacts["history"] = history
    return model.eval(), artifacts


def metrics(y, prediction):
    # Корень из MSE возвращает ошибку в единицы цели, например в ГПа для модуля.
    mse = mean_squared_error(y, prediction)
    return {"MSE": mse, "RMSE": np.sqrt(mse), "MAE": mean_absolute_error(y, prediction),
            "R2": r2_score(y, prediction)}


def fit_network(train, splits):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    # Для каждого фолда обучаю три сети с нуля, иначе возможен перенос информации между фолдами.
    for fold, (fit_idx, val_idx) in enumerate(splits, 1):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        predictions = []
        for seed in NN_SEEDS:
            model, member = fit_member(fit, seed)
            predictions.append(predict_member(model, member, val))
            rows.append({"Цель": RATIO, "Модель": f"MLP (seed {seed})", "Фолд": fold,
                         **metrics(val[RATIO], predictions[-1])})
        rows.append({"Цель": RATIO, "Модель": NN_NAME, "Фолд": fold,
                     **metrics(val[RATIO], np.mean(predictions, axis=0))})
    # Для приложения заново обучаю ансамбль на train. Веса последнего фолда не использую.
    models, members = zip(*(fit_member(train, seed) for seed in NN_SEEDS), strict=True)
    return models, {"features": FEATURES[RATIO], "members": list(members)}, rows


def cv_summary(fold_scores):
    # Усредняю RMSE по фолдам. Корень из усреднённого MSE дал бы другую величину.
    cv = fold_scores.groupby(["Цель", "Модель"], sort=False)
    return cv.agg(**{"CV RMSE": ("RMSE", "mean"), "CV RMSE SD": ("RMSE", "std"),
                     "CV MAE": ("MAE", "mean"), "CV R2": ("R2", "mean")}).reset_index()


def score_study(train, test, fitted, nn_models, nn_art):
    rows, predictions = [], {}
    # Сохраняю прогнозы в исходном порядке строк. Это важно для парного сравнения ошибок.
    for label, frame in {"Train": train, "Test": test}.items():
        for (target, name), model in fitted.items():
            yhat = model.predict(frame[FEATURES[target]])
            predictions[label, target, name] = yhat
            rows.append({"Цель": target, "Модель": name, "Выборка": label, **metrics(frame[target], yhat)})
        for model, member in zip(nn_models, nn_art["members"], strict=True):
            name = f"MLP (seed {member['seed']})"
            yhat = predict_member(model, member, frame)
            rows.append({"Цель": RATIO, "Модель": name, "Выборка": label, **metrics(frame[RATIO], yhat)})
        yhat = predict_ratio(nn_models, nn_art, frame)
        predictions[label, RATIO, NN_NAME] = yhat
        rows.append({"Цель": RATIO, "Модель": NN_NAME, "Выборка": label, **metrics(frame[RATIO], yhat)})
    return pd.DataFrame(rows), predictions


def save_models(fitted, winners, nn_models, nn_art):
    folder = Path("models")
    folder.mkdir(exist_ok=True)
    for target, filename in MODEL_FILES.items():
        name = winners[target]
        check_features(target, FEATURES[target])
        # Вместе с регрессией сохраняю порядок входов и обученное масштабирование.
        joblib.dump({"model_name": name, "features": FEATURES[target], "pipeline": fitted[target, name]},
                    folder / filename)
    check_features(RATIO, nn_art["features"])
    for member in nn_art["members"]:
        check_features(RATIO, member["features"])
    joblib.dump(nn_art, folder / "nn_artifacts.joblib")
    # Архитектура описана в network.py. Здесь нужны только параметры трёх обученных сетей.
    torch.save([model.state_dict() for model in nn_models], folder / "matrix_filler_nn.pt")


def make_splits(train):
    # Материализую список один раз, чтобы все модели получили одинаковые индексы.
    return list(KFold(n_splits=10, shuffle=True, random_state=SEED).split(train))
