"""Сквозные проверки интерфейса и общей валидации ручного и пакетного ввода."""
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from schema import FEATURES, ANGLE, MODULUS, STRENGTH, RATIO
from validation import get_limits, validate_frame

ROOT = Path(__file__).resolve().parent


def run():
    report = []
    # Каждая проверка попадёт отдельной строкой в отчёт, чтобы на защите было видно, что проверялось.
    def check(task, name, condition, detail=""):
        if not condition:
            raise AssertionError(f"{task} — {name}: {detail}")
        report.append({"Задача":task, "Проверка":name, "Статус":"PASS", "Детали":detail or "OK"})

    # Запускаю сам интерфейс Streamlit без браузера. Ошибку загрузки считаю провалом теста.
    a = AppTest.from_file(str(ROOT/"app.py"), default_timeout=180).run()
    if a.exception or a.error:
        raise RuntimeError([v.value for v in [*a.exception,*a.error]])
    # Сверяю текст предупреждений с расчётом из CSV, в том числе после повторного обучения.
    comparison = pd.read_csv(ROOT/"results/comparison.csv")
    chosen = pd.read_csv(ROOT/"results/selected.csv").set_index("Цель")["Модель"]
    # Проверяю обе формы, поскольку у сети нет поля для ввода самого соотношения.
    for i, task in enumerate((MODULUS,RATIO)):
        a.radio[0].set_value(a.radio[0].options[i]).run()
        goals = [MODULUS, STRENGTH] if i==0 else [RATIO]
        bounds = get_limits(ROOT, task)
        check(task, "Состав формы", len(a.number_input)+len(a.selectbox)==11-i and
              {w.label for w in [*a.number_input,*a.selectbox]}==set(FEATURES[task]), str(11-i))
        check(task, "Границы и начальные значения", all(
            np.allclose([w.min,w.max,w.value],bounds.loc[w.label,["minimum","maximum","default"]].astype(float).values)
            for w in a.number_input))
        for goal in goals:
            group = comparison[comparison["Цель"]==goal].set_index("Модель")
            text = " ".join(w.value for w in a.warning if goal in w.value)
            check(goal, "Метрики и предупреждение", chosen[goal] in text and "R²" in text and
                  all(f"{group.loc[name,'RMSE']:.4f}" in text for name in
                      [chosen[goal],"Dummy (mean)","Dummy (median)"]) and
                  ("выше" in text if goal!=STRENGTH else "Устойчивого" in text))
        a.button[0].click().run()
        check(task, "Расчёт", not a.exception and not a.error and len(a.metric)==len(goals)
              and all(np.isfinite(float(m.value)) for m in a.metric), " / ".join(m.value for m in a.metric))
        good = bounds[["default","default"]].T.reset_index(drop=True)
        for fmt in ("csv","xlsx"):
            buffer = BytesIO()
            if fmt=="csv":good.to_csv(buffer,index=False)
            else:good.to_excel(buffer,index=False)
            buffer.seek(0)
            frame = pd.read_csv(buffer) if fmt=="csv" else pd.read_excel(buffer)
            check(task, "Чтение "+fmt, validate_frame(frame,bounds).shape==(2,11-i))
        for field in ("minimum","maximum"):
            check(task, "Допустимая граница "+field, len(validate_frame(bounds[[field]].T,bounds))==1)
        col = good.columns[0]
        for label, bad in [
            ("нет поля",good.drop(columns=col)),("нет строк",good.iloc[:0]),
            ("неверный угол",good.assign(**{ANGLE:45})),("NaN",good.assign(**{col:np.nan})),
            ("бесконечность",good.assign(**{col:np.inf})),
            ("ниже минимума",good.assign(**{col:bounds.loc[col,"minimum"]-1})),
            ("выше максимума",good.assign(**{col:bounds.loc[col,"maximum"]+1}))]:
            try:
                validate_frame(bad,bounds)
            except ValueError as exc:
                check(task,"Отклонён ввод — "+label,True,str(exc))
            else:
                raise AssertionError(label)
        a.radio[1].set_value(a.radio[1].options[1]).run()
        check(task,"Пакетный режим",not a.exception and not a.error and len(a.warning)==len(goals))
        a.radio[1].set_value(a.radio[1].options[0]).run()
    # Итоговый протокол нужен также перед отправкой проекта на GitHub.
    pd.DataFrame(report).to_csv(ROOT/"results/test_app.csv",index=False)
    print(f"PASS: {len(report)} проверок. См. results/test_app.csv")


if __name__=="__main__":
    run()
