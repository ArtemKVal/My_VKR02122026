"""Сравнение двух гипотез о соответствии BP и NUP на одних и тех же строках BP."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from schema import FEATURES, ANGLE, RATIO
from study import (fit_direct, fit_dummies, fit_network, score_study,
                   cv_summary, NN_NAME, make_splits, split_data)


def alternative(bp, nup):
    if len(bp) != 1023 or len(nup) != 1040:
        raise ValueError("Разметка блоков применима только к исходным файлам.")
    # Первые 23 пары оставляю. Пропускаю позиции 23–39 только в NUP и беру следующий блок из 1000 строк.
    positions = np.r_[0:23, 40:1040]
    matched = nup.iloc[positions].copy()
    # Сохраняю исходные номера до замены индекса. По этой таблице можно проверить любую пару.
    mapping = pd.DataFrame({"BP": bp.index, "NUP_INNER": bp.index,
                            "NUP_blocks": matched.index, "position": positions})
    matched.index = bp.index
    data = bp.join(matched, validate="one_to_one")
    assert data.index.equals(bp.index) and np.isfinite(data.to_numpy()).all()
    assert not data.duplicated().any()
    # Пропуск 17 строк сдвигает весь второй блок, поэтому новых соответствий именно 1000.
    assert (mapping.NUP_INNER != mapping.NUP_blocks).sum() == 1000
    return data, mapping


def paired(test, predictions, selected):
    rows = []
    for target, name in selected.items():
        y = test[target].to_numpy()
        # Вычитаю ошибки на одном и том же образце. Отрицательная разность означает выигрыш модели.
        d = (y-predictions["Test", target, name])**2 - (y-predictions["Test", target, "Dummy (mean)"])**2
        # Перевыбираю разности с возвращением. Интервал учитывает разброс теста при фиксированных весах.
        ci = bootstrap((d,), np.mean, method="percentile", n_resamples=5000, rng=42).confidence_interval
        rows.append({"Цель": target, "Модель": name, "ΔMSE": d.mean(),
                     "Нижняя 95%": ci.low, "Верхняя 95%": ci.high})
    return pd.DataFrame(rows)


def run(bp, nup, train, test, splits, comparison, deltas, out=Path("results")):
    alt, mapping = alternative(bp, nup)
    mapping.to_csv(out/"alignment_map.csv", index=False)
    tr, te = split_data(alt)
    # Проверяю совпадение состава и порядка train, test и фолдов для обеих гипотез.
    assert tr.index.equals(train.index) and te.index.equals(test.index)
    assert all(np.array_equal(a,b) for pair, other in zip(splits, make_splits(tr), strict=True)
               for a,b in zip(pair, other, strict=True))
    pd.testing.assert_frame_equal(test[bp.columns], te[bp.columns])
    pd.testing.assert_frame_equal(train[bp.columns], tr[bp.columns])
    # Входы изменились, поэтому заново выбираю параметры и обучаю сети. Основные веса не перезаписываю.
    direct, fr, params, chosen = fit_direct(tr, splits)
    dummy, fd = fit_dummies(tr, splits)
    nets, art, fn = fit_network(tr, splits)
    folds = pd.DataFrame(fr+fd+fn)
    folds.to_csv(out/"alternative_folds.csv", index=False)
    params.to_csv(out/"alternative_grid.csv", index=False)
    metrics, pred = score_study(tr, te, {**direct, **dummy}, nets, art)
    table = cv_summary(folds).merge(metrics[metrics["Выборка"]=="Test"].drop(columns="Выборка"),
                                    on=["Цель","Модель"], validate="one_to_one")
    table.to_csv(out/"alternative_comparison.csv", index=False)
    alt_deltas = paired(te, pred, {**chosen, RATIO: NN_NAME})
    rows = []
    # Оставляю по одной выбранной модели на цель и обе константы для каждой схемы соединения.
    for label, scores, dif in [("INNER",comparison,deltas), ("Блоки",table,alt_deltas)]:
        for record in dif.to_dict("records"):
            group = scores[scores["Цель"]==record["Цель"]].set_index("Модель")
            model, baseline = group.loc[record["Модель"]], group.loc["Dummy (mean)"]
            rows.append({"Соединение":label, **record, "CV RMSE":model["CV RMSE"],
                         "RMSE":model.RMSE, "Dummy (mean)":baseline.RMSE,
                         "Dummy (median)":group.loc["Dummy (median)","RMSE"],
                         "ΔRMSE":model.RMSE-baseline.RMSE, "R2":model.R2})
    result = pd.DataFrame(rows)
    result.to_csv(out/"sensitivity.csv", index=False)
    return result
