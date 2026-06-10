import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


VARIANT_NUMBER = 43

df_raw = None
df_work = None
current_chart = "line"

fig = Figure(figsize=(9, 5.5), dpi=100)
canvas = None
root = None
status_label = None

lot_var = None
metric_var = None
agg_var = None
show_count_var = None


sns.set_theme(style="whitegrid")

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False


METRIC_NAMES = {
    "Занятость парковки, %": "occ",
    "Тариф, ₽/ч": "rate",
    "Количество въездов": "entry",
    "Количество нарушений": "viol",
    "Примерная выручка": "income_est",
    "Нарушения на один въезд": "viol_per_entry"
}

METRIC_LABELS = {
    "occ": "Занятость парковки, %",
    "rate": "Тариф, ₽/ч",
    "entry": "Количество въездов",
    "viol": "Количество нарушений",
    "income_est": "Примерная выручка",
    "viol_per_entry": "Нарушения на один въезд"
}

AGG_NAMES = {
    "Среднее значение": "mean",
    "Медиана": "median",
    "Сумма": "sum",
    "Максимум": "max"
}


def load_data():
    try:
        df = pd.read_csv("data.csv")
    except FileNotFoundError:
        messagebox.showerror("Ошибка", "Файл data.csv не найден")
        return None

    print("Файл data.csv загружен")
    print("Количество строк:", len(df))
    print("Столбцы:", list(df.columns))

    return df


def make_rate_level(series):
    result = pd.Series(index=series.index, dtype="object")
    unique_count = series.nunique(dropna=True)

    if unique_count < 2:
        result[:] = "Одинаковый тариф"
        return result

    if unique_count == 2:
        labels = ["Низкий тариф", "Высокий тариф"]
        q = 2
    else:
        labels = ["Низкий тариф", "Средний тариф", "Высокий тариф"]
        q = 3

    ranked = series.rank(method="first")

    try:
        return pd.qcut(ranked, q=q, labels=labels).astype(str)
    except Exception:
        median_value = series.median()
        values = np.where(series <= median_value, "Низкий тариф", "Высокий тариф")
        return pd.Series(values, index=series.index)


def preprocess_data():
    global df_raw

    df = df_raw.copy()

    required_cols = ["ts", "lot_id", "occ", "rate", "viol", "entry"]

    for col in required_cols:
        if col not in df.columns:
            messagebox.showerror("Ошибка", f"В данных нет столбца {col}")
            return pd.DataFrame()

    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df["lot_id"] = pd.to_numeric(df["lot_id"], errors="coerce")
    df["occ"] = pd.to_numeric(df["occ"], errors="coerce")
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df["viol"] = pd.to_numeric(df["viol"], errors="coerce")
    df["entry"] = pd.to_numeric(df["entry"], errors="coerce")

    df = df.dropna(
        subset=["ts", "lot_id", "occ", "rate", "viol", "entry"]
    ).copy()

    df["occ"] = df["occ"].clip(0, 100)
    df["rate"] = np.where(df["rate"] < 0, 0, df["rate"])

    entry_p99 = df["entry"].quantile(0.99)
    df["entry"] = df["entry"].clip(0, entry_p99)

    df["datetime"] = pd.to_datetime(df["ts"], unit="s", errors="coerce")
    df = df.dropna(subset=["datetime"]).copy()

    df["hour"] = df["datetime"].dt.hour
    df["day_name"] = df["datetime"].dt.day_name()

    df["occ_level"] = pd.cut(
        df["occ"],
        bins=[-1, 40, 80, 100],
        labels=["Низкая", "Средняя", "Высокая"]
    )

    df["rate_level"] = make_rate_level(df["rate"])

    df["income_est"] = df["rate"] * df["entry"]

    df["viol_per_entry"] = np.where(
        df["entry"] > 0,
        df["viol"] / df["entry"],
        0
    )

    df["viol_per_entry"] = (
        df["viol_per_entry"]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )

    df["lot_id"] = df["lot_id"].astype("int64")
    df["occ_level"] = df["occ_level"].astype("category")
    df["rate_level"] = df["rate_level"].astype("category")
    df["day_name"] = df["day_name"].astype("category")

    return df


def get_filtered_data():
    df = df_work.copy()
    selected_lot = lot_var.get()

    if selected_lot != "Все":
        df = df.loc[df["lot_id"] == int(selected_lot)].copy()

    return df


def clear_figure():
    fig.clear()


def get_metric():
    return METRIC_NAMES[metric_var.get()]


def get_metric_label():
    return METRIC_LABELS[get_metric()]


def get_agg_func():
    return AGG_NAMES[agg_var.get()]


def get_show_count():
    try:
        value = int(show_count_var.get())

        if value <= 0:
            return 20

        return value
    except Exception:
        return 20


def update_status(text):
    status_label.config(text=text)


def make_time_data(df, metric, agg_func, show_count):
    temp = df.copy()
    temp = temp.set_index("datetime")

    result = (
        temp.resample("1h")[metric]
        .agg(agg_func)
        .dropna()
        .reset_index()
        .tail(show_count)
        .copy()
    )

    result["time_text"] = result["datetime"].dt.strftime("%d.%m %H:%M")

    return result


def format_time_axis(ax, data_len):
    labels = ax.get_xticklabels()

    if data_len <= 10:
        step = 1
        rotation = 35
    elif data_len <= 20:
        step = 1
        rotation = 45
    elif data_len <= 40:
        step = 2
        rotation = 55
    elif data_len <= 70:
        step = 4
        rotation = 60
    elif data_len <= 120:
        step = 6
        rotation = 65
    elif data_len <= 250:
        step = 10
        rotation = 70
    elif data_len <= 500:
        step = 20
        rotation = 75
    else:
        step = max(1, data_len // 20)
        rotation = 75

    for i, label in enumerate(labels):
        if i % step != 0:
            label.set_visible(False)

    ax.tick_params(axis="x", rotation=rotation)


def set_positive_y_axis(ax, values):
    max_value = values.max()

    if max_value > 0:
        ax.set_ylim(0, max_value * 1.15)
    else:
        ax.set_ylim(0, 1)


def plot_line():
    global current_chart

    current_chart = "line"

    df = get_filtered_data()

    if df.empty:
        messagebox.showwarning("Нет данных", "После фильтрации данных не осталось")
        return

    clear_figure()

    metric = get_metric()
    metric_label = get_metric_label()
    agg_func = get_agg_func()
    show_count = get_show_count()

    line_data = make_time_data(df, metric, agg_func, show_count)

    ax = fig.add_subplot(111)

    if len(line_data) <= 60:
        marker_value = "o"
        line_width = 2
    else:
        marker_value = None
        line_width = 1.6

    sns.lineplot(
        data=line_data,
        x="time_text",
        y=metric,
        marker=marker_value,
        linewidth=line_width,
        ax=ax
    )

    selected_lot = lot_var.get()

    if selected_lot == "Все":
        ax.set_title(f"Динамика по времени: {metric_label}")
    else:
        ax.set_title(f"Динамика парковки {selected_lot}: {metric_label}")

    ax.set_xlabel("Время")
    ax.set_ylabel(metric_label)

    format_time_axis(ax, len(line_data))

    fig.tight_layout()
    canvas.draw_idle()

    update_status(f"Линейный график | показано точек: {len(line_data)}")


def plot_bar():
    global current_chart

    current_chart = "bar"

    df = get_filtered_data()

    if df.empty:
        messagebox.showwarning("Нет данных", "После фильтрации данных не осталось")
        return

    clear_figure()

    metric = get_metric()
    metric_label = get_metric_label()
    agg_func = get_agg_func()
    show_count = get_show_count()

    bar_data = make_time_data(df, metric, agg_func, show_count)

    ax = fig.add_subplot(111)

    if len(bar_data) <= 500:
        sns.barplot(
            data=bar_data,
            x="time_text",
            y=metric,
            ax=ax
        )

        if len(bar_data) <= 25:
            for container in ax.containers:
                ax.bar_label(
                    container,
                    fmt="%.2f",
                    fontsize=8,
                    rotation=90,
                    padding=3
                )

        chart_type_text = "столбчатый график"

    else:
        sns.lineplot(
            data=bar_data,
            x="time_text",
            y=metric,
            marker=None,
            linewidth=1.5,
            ax=ax
        )

        chart_type_text = "линейная замена столбцов"

    selected_lot = lot_var.get()

    if selected_lot == "Все":
        ax.set_title(f"Динамика по времени: {metric_label}")
    else:
        ax.set_title(f"Динамика парковки {selected_lot}: {metric_label}")

    ax.set_xlabel("Время")
    ax.set_ylabel(metric_label)

    format_time_axis(ax, len(bar_data))
    set_positive_y_axis(ax, bar_data[metric])

    fig.tight_layout()
    canvas.draw_idle()

    update_status(f"{chart_type_text} | показано интервалов: {len(bar_data)}")


def plot_scatter():
    global current_chart

    current_chart = "scatter"

    df = get_filtered_data()

    if df.empty:
        messagebox.showwarning("Нет данных", "После фильтрации данных не осталось")
        return

    clear_figure()

    show_count = get_show_count()
    selected_lot = lot_var.get()

    scatter_data = (
        df.sort_values("datetime")
        .tail(show_count)
        .copy()
    )

    scatter_data["Уровень тарифа"] = make_rate_level(scatter_data["rate"])
    scatter_data["Размер точки"] = scatter_data["viol"] + 1

    if selected_lot == "Все":
        scatter_data["Подпись"] = scatter_data["lot_id"].astype(str)
    else:
        scatter_data["Подпись"] = scatter_data["datetime"].dt.strftime("%H:%M")

    ax = fig.add_subplot(111)

    sns.scatterplot(
        data=scatter_data,
        x="entry",
        y="occ",
        hue="Уровень тарифа",
        size="Размер точки",
        sizes=(60, 350),
        alpha=0.85,
        ax=ax
    )

    if selected_lot == "Все":
        ax.set_title("Связь количества въездов и занятости по последним замерам")
    else:
        ax.set_title(f"Связь количества въездов и занятости для парковки {selected_lot}")

    ax.set_xlabel("Количество въездов")
    ax.set_ylabel("Занятость парковки, %")

    if len(scatter_data) <= 40:
        for _, row in scatter_data.iterrows():
            ax.text(
                row["entry"],
                row["occ"],
                row["Подпись"],
                fontsize=8,
                alpha=0.9
            )

    x_min = scatter_data["entry"].min()
    x_max = scatter_data["entry"].max()
    y_min = scatter_data["occ"].min()
    y_max = scatter_data["occ"].max()

    if x_max != x_min:
        x_padding = (x_max - x_min) * 0.1
        ax.set_xlim(x_min - x_padding, x_max + x_padding)
    else:
        ax.set_xlim(x_min - 1, x_max + 1)

    if y_max != y_min:
        y_padding = (y_max - y_min) * 0.15
        ax.set_ylim(y_min - y_padding, y_max + y_padding)
    else:
        ax.set_ylim(y_min - 1, y_max + 1)

    ax.grid(True)

    handles, labels = ax.get_legend_handles_labels()

    new_labels = []
    for label in labels:
        if label == "Размер точки":
            new_labels.append("Количество нарушений")
        else:
            new_labels.append(label)

    ax.legend(handles, new_labels, title="Пояснение", loc="best")

    fig.tight_layout()
    canvas.draw_idle()

    update_status(f"Точечный график | показано точек: {len(scatter_data)}")


def plot_heatmap():
    global current_chart

    current_chart = "heatmap"

    df = get_filtered_data()

    if df.empty:
        messagebox.showwarning("Нет данных", "После фильтрации данных не осталось")
        return

    clear_figure()

    numeric_cols = [
        "occ",
        "rate",
        "viol",
        "entry",
        "income_est",
        "viol_per_entry",
        "hour"
    ]

    corr = df[numeric_cols].corr()

    corr = corr.rename(
        index={
            "occ": "Занятость",
            "rate": "Тариф",
            "viol": "Нарушения",
            "entry": "Въезды",
            "income_est": "Выручка",
            "viol_per_entry": "Наруш./въезд",
            "hour": "Час"
        },
        columns={
            "occ": "Занятость",
            "rate": "Тариф",
            "viol": "Нарушения",
            "entry": "Въезды",
            "income_est": "Выручка",
            "viol_per_entry": "Наруш./въезд",
            "hour": "Час"
        }
    )

    ax = fig.add_subplot(111)

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    ax.set_title("Тепловая карта корреляции")

    fig.tight_layout()
    canvas.draw_idle()

    update_status(f"Тепловая карта | строк после фильтра: {len(df)}")


def refresh_data():
    global df_work

    df_work = preprocess_data()

    if df_work.empty:
        messagebox.showerror("Ошибка", "Рабочий DataFrame пустой")
        return

    if current_chart == "line":
        plot_line()
    elif current_chart == "bar":
        plot_bar()
    elif current_chart == "scatter":
        plot_scatter()
    elif current_chart == "heatmap":
        plot_heatmap()


def export_plot():
    filepath = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[
            ("PNG", "*.png"),
            ("PDF", "*.pdf")
        ]
    )

    if filepath:
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        messagebox.showinfo("Экспорт", "График сохранён")


def reset_filters():
    lot_var.set("Все")
    metric_var.set("Занятость парковки, %")
    agg_var.set("Среднее значение")
    show_count_var.set("20")
    refresh_data()


def create_gui():
    global root
    global canvas
    global status_label
    global lot_var
    global metric_var
    global agg_var
    global show_count_var

    root = tk.Tk()
    root.title(f"Дашборд: Вариант {VARIANT_NUMBER} — Парковки/Сенсоры")
    root.geometry("1150x760")
    root.configure(bg="#f0f2f5")

    title_label = tk.Label(
        root,
        text="Интерактивный дашборд: Парковки/Сенсоры",
        font=("Arial", 16, "bold"),
        bg="#f0f2f5"
    )
    title_label.pack(pady=8)

    ctrl_frame = tk.Frame(root, bg="#f0f2f5")
    ctrl_frame.pack(fill=tk.X, padx=10, pady=5)

    tk.Label(ctrl_frame, text="Парковка:", bg="#f0f2f5").pack(side=tk.LEFT, padx=3)

    lot_var = tk.StringVar(value="Все")
    lot_values = ["Все"] + [str(x) for x in sorted(df_work["lot_id"].unique())]

    lot_combo = ttk.Combobox(
        ctrl_frame,
        textvariable=lot_var,
        values=lot_values,
        width=10,
        state="readonly"
    )
    lot_combo.pack(side=tk.LEFT, padx=3)

    tk.Label(ctrl_frame, text="Метрика:", bg="#f0f2f5").pack(side=tk.LEFT, padx=3)

    metric_var = tk.StringVar(value="Занятость парковки, %")

    metric_combo = ttk.Combobox(
        ctrl_frame,
        textvariable=metric_var,
        values=list(METRIC_NAMES.keys()),
        width=25,
        state="readonly"
    )
    metric_combo.pack(side=tk.LEFT, padx=3)

    tk.Label(ctrl_frame, text="Агрегация:", bg="#f0f2f5").pack(side=tk.LEFT, padx=3)

    agg_var = tk.StringVar(value="Среднее значение")

    agg_combo = ttk.Combobox(
        ctrl_frame,
        textvariable=agg_var,
        values=list(AGG_NAMES.keys()),
        width=18,
        state="readonly"
    )
    agg_combo.pack(side=tk.LEFT, padx=3)

    tk.Label(ctrl_frame, text="Показать:", bg="#f0f2f5").pack(side=tk.LEFT, padx=3)

    show_count_var = tk.StringVar(value="20")

    show_count_spin = tk.Spinbox(
        ctrl_frame,
        from_=5,
        to=1000,
        increment=5,
        textvariable=show_count_var,
        width=7
    )
    show_count_spin.pack(side=tk.LEFT, padx=3)

    btn_frame = tk.Frame(root, bg="#f0f2f5")
    btn_frame.pack(fill=tk.X, padx=10, pady=5)

    tk.Button(btn_frame, text="Линейный", command=plot_line, width=14).pack(side=tk.LEFT, padx=4)
    tk.Button(btn_frame, text="Столбчатый", command=plot_bar, width=14).pack(side=tk.LEFT, padx=4)
    tk.Button(btn_frame, text="Точечный", command=plot_scatter, width=14).pack(side=tk.LEFT, padx=4)
    tk.Button(btn_frame, text="Тепловая карта", command=plot_heatmap, width=14).pack(side=tk.LEFT, padx=4)

    tk.Button(btn_frame, text="Обновить", command=refresh_data, width=14).pack(side=tk.RIGHT, padx=4)
    tk.Button(btn_frame, text="Экспорт", command=export_plot, width=14).pack(side=tk.RIGHT, padx=4)
    tk.Button(btn_frame, text="Сброс", command=reset_filters, width=14).pack(side=tk.RIGHT, padx=4)

    info_label = tk.Label(
        root,
        text="Столбчатый график переходит в линию только если элементов больше 500. Подписи времени прореживаются автоматически.",
        bg="#f0f2f5"
    )
    info_label.pack(pady=3)

    plot_frame = tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=1)
    plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    canvas = FigureCanvasTkAgg(fig, master=plot_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    toolbar = NavigationToolbar2Tk(canvas, plot_frame)
    toolbar.update()
    toolbar.pack(side=tk.TOP, fill=tk.X)

    status_label = tk.Label(
        root,
        text="Готово",
        anchor="w",
        bg="#e8e8e8"
    )
    status_label.pack(fill=tk.X, side=tk.BOTTOM)

    plot_line()

    root.mainloop()


df_raw = load_data()

if df_raw is not None:
    df_work = preprocess_data()

    if df_work.empty:
        print("Ошибка: после предобработки данные пустые")
    else:
        create_gui()