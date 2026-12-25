"""Управление локальным сервером и отдельной рабочей копией Git."""
from pathlib import Path
import subprocess as sp
import sys, time, socket, shutil, webbrowser
from urllib.request import urlopen
ROOT = Path(__file__).resolve().parent
SERVER = None
URL = None
REMOTE = "https://github.com/ArtemKVal/My_VKR02122026.git"
REPO = ROOT.parent / "My_VKR02122026-v4-publish"
BRANCH = "vkr-notebook-v4"
FILES = ["Main.ipynb","README.md","app.py","study.py","schema.py","network.py",
         "controls.py","requirements.txt",".gitignore","test_app.py","analysis_extra.py","sensitivity.py","validation.py","requirements-study.txt"]
def start(open_browser=True):
    global SERVER, URL
    # При повторном нажатии возвращаю ссылку на работающий процесс.
    if SERVER is not None and SERVER.poll() is None:
        if open_browser: webbrowser.open(URL)
        return URL
    # Прошу систему выбрать свободный порт. Адрес 127.0.0.1 доступен только на моём компьютере.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    URL=f"http://127.0.0.1:{port}"
    (ROOT/"logs").mkdir(exist_ok=True)
    log=ROOT/"logs/server.log"
    with log.open("ab") as out:
        SERVER=sp.Popen([sys.executable,"-m","streamlit","run","app.py","--server.address=127.0.0.1",
            f"--server.port={port}","--server.headless=true","--browser.gatherUsageStats=false"],
            cwd=ROOT,stdout=out,stderr=sp.STDOUT)
    # Жду ответа самого Streamlit, чтобы не открыть пустую страницу раньше времени.
    for _ in range(120):
        if SERVER.poll() is not None:break
        try:
            with urlopen(URL+"/_stcore/health",timeout=1) as r:
                if r.status==200:
                    if open_browser:webbrowser.open(URL)
                    return URL
        except OSError:time.sleep(.5)
    stop()
    raise RuntimeError(log.read_text(encoding="utf8",errors="replace")[-1500:])
def stop():
    if SERVER is not None and SERVER.poll() is None:
        # Останавливаю только сервер, который запустил из этого ядра.
        SERVER.terminate()
        SERVER.wait(timeout=15)
    print("Сервер остановлен")

RESULT_FILES = ['alignment_map.csv', 'alternative_comparison.csv', 'alternative_folds.csv', 'alternative_grid.csv', 'angles.csv', 'boxplots.png', 'comparison.csv', 'descriptive_train.csv', 'dist0.png', 'dist1.png', 'fact_predict.png', 'fold_scores.csv', 'grid_winners.csv', 'histograms.png', 'importance.png', 'input_ranges.csv', 'iqr_counts.csv', 'metrics.csv', 'mutual_information.csv', 'nn_metrics.csv', 'nn_training.csv', 'nn_validation.png', 'paired_mse.csv', 'pearson.png', 'pearson_targets.csv', 'residuals.csv', 'residuals.png', 'scatter_matrix.png', 'selected.csv', 'sensitivity.csv', 'source_blocks.csv', 'statistics.csv', 'test_app.csv']

# Все команды выполняю в отдельной копии. При ошибке Git дальнейшие действия прерываются.
def git(*args):
    return sp.run(["git",*args],cwd=REPO,check=True,capture_output=True,
                  encoding="utf8", errors="replace", timeout=240).stdout.strip()


# Перед записью сверяю адреса чтения и отправки и проверяю имя ветки.
def verify():
    if (not (REPO/".git").is_dir() or git("remote","get-url","origin") != REMOTE
        or git("remote","get-url","--push","origin") != REMOTE
        or git("branch","--show-current") != BRANCH or BRANCH in {"main","master"}):
        raise RuntimeError("Проверьте адрес origin и ветку в отдельной копии.")


# Формирую явный список. Таблицы Excel, локальные логи и настройки окружения сюда не входят.
def manifest():
    import csv
    paths = list(FILES)
    paths += ["models/"+f for f in ("best_regressor_modulus.joblib","best_regressor_strength.joblib",
                                    "nn_artifacts.joblib","matrix_filler_nn.pt")]
    paths += ["results/"+name for name in RESULT_FILES]
    missing = [p for p in paths if not (ROOT/p).is_file() or (ROOT/p).stat().st_size==0]
    if missing:
        raise FileNotFoundError("Не хватает файлов. Выполните Main.ipynb. " + ", ".join(missing))
    with (ROOT/"results/test_app.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        if not rows or not all(r["Статус"]=="PASS" for r in rows):
            raise RuntimeError("Сначала выполните проверку приложения.")
    return paths


def prepare():
    paths = manifest()
    if not shutil.which("git"):
        raise RuntimeError("Установите Git и перезапустите Jupyter.")
    # Для первого запуска клонирую репозиторий. При повторном использую ту же копию.
    if not REPO.exists():
        sp.run(["git","clone",REMOTE,str(REPO)],check=True,capture_output=True,
               encoding="utf8",errors="replace",timeout=240)
        if git("branch","-r","--list","origin/"+BRANCH):
            git("switch","--track","origin/"+BRANCH)
        else:
            git("switch","-c",BRANCH)
    verify()
    if git("status","--porcelain"):
        raise RuntimeError("В копии уже есть изменения. Проверьте их перед созданием коммита.\n"+git("status","--short"))
    git("fetch","origin")
    if git("branch","-r","--list","origin/"+BRANCH):
        # Разрешаю только продвижение по общей истории. При расхождении Git остановится.
        git("merge","--ff-only","origin/"+BRANCH)
    for name in paths:
        dst = REPO/name
        if not dst.resolve().is_relative_to(REPO.resolve()) or dst.is_symlink():
            raise ValueError(name)
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/name,dst)
    # Перед коммитом вывожу сводку, чтобы проверить имена и количество изменённых файлов.
    git("add","--",*paths)
    print(git("diff","--cached","--stat") or "Файлы уже совпадают с локальным коммитом.")


def commit(message="ВКР. Проверка выравнивания, сравнение с константами и тесты приложения"):
    verify()
    # Сверяю подготовленные файлы со списком проекта ещё раз непосредственно перед коммитом.
    staged=set(git("diff","--cached","--name-only").splitlines())
    if not staged:
        print("Нет новых изменений.",git("log","-1","--oneline"))
        return
    if not staged.issubset(manifest()) or git("diff","--name-only"):
        raise RuntimeError("Состав изменений не совпадает с проверенным списком.")
    # Если Git ещё не настроен, подставляю автора только для текущего коммита.
    opts=[]
    for key, fallback in [("user.name","Artem Koltovskoi"),("user.email","vkr@localhost")]:
        result=sp.run(["git","config","--get",key],cwd=REPO,capture_output=True)
        if not result.stdout.strip():
            opts.extend(["-c",key+"="+fallback])
    print(git(*opts,"commit","-m",message))
    print(git("log","-1","--oneline"))


def push():
    verify()
    if git("status","--porcelain"):
        raise RuntimeError("Сначала завершите изменения.")
    for name in manifest():
        if name == "Main.ipynb":
            continue  # Jupyter автоматически обновляет метаданные виджетов после нажатия кнопок
        # Сравниваю содержимое с коммитом с учётом правил Git для переносов строк.
        if git("rev-parse","HEAD:"+name) != git("hash-object","--path="+name,str(ROOT/name)):
            raise RuntimeError("После коммита изменился файл "+name+". Повторите подготовку.")
    import json
    # Проверяю исходный текст ячеек отдельно от состояния кнопок, которое меняется при работе Jupyter.
    def sources(n):
        return [(c["cell_type"],"".join(c["source"])) for c in n["cells"]]
    if sources(json.loads((ROOT/"Main.ipynb").read_text(encoding="utf-8")))!=sources(json.loads((REPO/"Main.ipynb").read_text(encoding="utf-8"))):
        raise RuntimeError("После коммита изменились ячейки. Повторите подготовку.")
    ref="refs/heads/"+BRANCH
    # Отправляю только выбранную ветку без force. После отправки сверяю номер коммита на сервере.
    git("push","-u","origin","HEAD:"+ref)
    head=git("rev-parse","HEAD")
    if git("ls-remote","--heads","origin",ref).split()[0]!=head:
        raise RuntimeError("Удалённый коммит не подтверждён. Проверьте ветку.")
    print("Сверен коммит",head)
    url=REMOTE.removesuffix(".git")+"/tree/"+BRANCH
    print(url)
    return url


def github_panel():
    import ipywidgets as w
    from IPython.display import display, HTML
    from html import escape
    out=w.Output()
    consent=w.Checkbox(value=False,description="Подтверждаю отправку в "+BRANCH,indent=False,
                       layout=w.Layout(width="360px"))
    # Обычный Run All только рисует панель. Для публикации нужно подтвердить действие и нажать кнопку.
    def send():
        if not consent.value:
            print("Подтвердите отправку в отдельную ветку.")
            return
        consent.value=False
        url=push()
        display(HTML(f'<a href="{escape(url)}" target="_blank">Открыть ветку на GitHub</a>'))
    # Общий обработчик блокирует кнопку на время работы и показывает ответ Git под панелью.
    def action(label, func, style=""):
        b=w.Button(description=label,button_style=style,layout=w.Layout(width="190px"))
        def handler(_):
            with out:
                out.clear_output(wait=True)
                b.disabled=True
                try:
                    func()
                except sp.CalledProcessError as e:
                    print("Git не завершил операцию.", e.stderr or e.stdout or str(e))
                except Exception as e:
                    print(str(e))
                finally:
                    b.disabled=False
        b.on_click(handler)
        return b
    display(w.VBox([w.HTML("<b>GitHub</b> &nbsp; ArtemKVal/My_VKR02122026 &nbsp; "+BRANCH),
        w.HBox([action("1. Подготовить",prepare),action("2. Создать коммит",commit)]),
        consent,action("3. Отправить",send,"success"),out]))
