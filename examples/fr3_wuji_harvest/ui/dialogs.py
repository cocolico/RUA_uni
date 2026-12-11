"""Secondary views for launch options, service maintenance and recorded episodes."""

import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from monitor import history, read_json
from processes import BASE, MODES, NAMES
from widgets import FONT, GREEN, INK, SUB, WHITE, button, label

PREFS = BASE / "preferences.json"
PATHS = {
    "GGUF": ("Qwen4 模型", "QWEN_GGUF"),
    "MMPROJ": ("视觉投影", "QWEN_MMPROJ"),
    "CHECKPOINT": ("Pi05 权重目录", "TOMATO_CHECKPOINT"),
}


def defaults():
    return {
        "record": os.getenv("HARVEST_RECORD", ""),
        "mode": MODES[0],
        "limit": 50,
        "cameras": False,
        "preview": True,
        "boxes": True,
        "fixed": True,
        **{key: os.getenv(env, "") for key, (_, env) in PATHS.items()},
    }


def settings():
    values = defaults()
    values.update(
        {
            k: v
            for k, v in read_json(PREFS).items()
            if k in values and type(v) is type(values[k])
        }
    )
    if values["mode"] not in MODES or not 1 <= values["limit"] <= 50:
        return defaults()
    return values


def window(app, title):
    top = tk.Toplevel(app.root, bg=WHITE)
    top.title(title)
    top.transient(app.root)
    top.bind("<Escape>", lambda _: top.destroy())
    top.grab_set()
    return top


def advanced(app):
    top = window(app, "高级设置")
    panel = tk.Frame(top, bg=WHITE, padx=23, pady=18)
    panel.pack(fill="both", expand=True)
    panel.columnconfigure(1, weight=1)
    label(panel, "任务与模型", 13, bold=True).grid(row=0, column=0, sticky="w")
    values = {
        k: (tk.BooleanVar if type(v) is bool else tk.StringVar)(value=v)
        for k, v in app.prefs.items()
    }

    def choose(k):
        if k == "CHECKPOINT":
            path = filedialog.askdirectory(parent=top)
        else:
            path = filedialog.askopenfilename(
                parent=top,
                filetypes=[
                    ("模型或录制", "*.npz" if k == "record" else "*.gguf"),
                    ("全部", "*"),
                ],
            )
        if path:
            values[k].set(path)

    for i, (key, title) in enumerate(
        [("record", "录制文件")] + [(k, n) for k, (n, _) in PATHS.items()], 1
    ):
        label(panel, title, 10, SUB).grid(row=i, column=0, sticky="w", padx=(0, 12))
        entry = ttk.Entry(panel, textvariable=values[key], font=(FONT, 10), width=57)
        entry.grid(row=i, column=1, sticky="ew", pady=6, ipady=4)
        entry.xview_moveto(1)
        button(panel, "选择", lambda k=key: choose(k), pady=3).grid(
            row=i, column=2, padx=(7, 0)
        )
    label(panel, "策略模式", 10, SUB).grid(row=5, column=0, sticky="w")
    row = tk.Frame(panel, bg=WHITE)
    row.grid(row=5, column=1, columnspan=2, sticky="ew", pady=6)
    ttk.Combobox(
        row,
        values=MODES,
        textvariable=values["mode"],
        state="readonly",
        font=(FONT, 10),
        width=18,
    ).pack(side="left")
    label(row, "每段最多执行", 10, SUB).pack(side="left", padx=(22, 6))
    ttk.Spinbox(
        row, from_=1, to=50, textvariable=values["limit"], width=4, font=(FONT, 10)
    ).pack(side="left")
    label(row, " 步  /  50", 10, SUB).pack(side="left")
    options = tk.Frame(panel, bg=WHITE)
    options.grid(row=6, column=0, columnspan=3, sticky="w")
    for k, title in [
        ("fixed", "固定回放验证"),
        ("cameras", "工位启动相机"),
        ("preview", "显示三路画面"),
        ("boxes", "显示目标框"),
    ]:
        tk.Checkbutton(
            options,
            text=title,
            bg=WHITE,
            fg=INK,
            activebackground=WHITE,
            font=(FONT, 10),
            variable=values[k],
        ).pack(side="left", padx=(0, 9))
    label(
        panel,
        "固定验证使用 2 步。自定义任务按上限截取 Pi05 预测，模型始终输出 50 步。",
        9,
        SUB,
    ).grid(row=7, column=0, columnspan=3, sticky="w", pady=(4, 11))

    def manage(op):
        top.destroy()
        if op == "all":
            app.stop(True)
        else:
            app.start(op)

    ttk.Separator(panel).grid(row=8, column=0, columnspan=3, sticky="ew")
    label(panel, "服务与诊断", 12, bold=True).grid(row=9, column=0, sticky="w", pady=8)
    label(panel, "服务操作使用已保存配置。更换权重前请关闭全部服务。", 9, SUB).grid(
        row=9, column=1, columnspan=2, sticky="w"
    )
    for i, name in enumerate(("planner", "policy", "actor"), 10):
        label(panel, NAMES[name], 10, bold=True).grid(row=i, column=0, sticky="w")
        row = tk.Frame(panel, bg=WHITE)
        row.grid(row=i, column=1, columnspan=2, sticky="w", pady=3)
        label(row, app.states[name], 9, GREEN, width=12).pack(side="left")
        active = app.supervisor.active(name)
        for op, title, disabled in [
            (name, "启动", active),
            ("restart_" + name, "重启", not active),
            ("stop_" + name, "关闭", not active),
        ]:
            button(
                row,
                title,
                lambda cmd=op: manage(cmd),
                pady=3,
                state="disabled"
                if disabled or app.supervisor.active("env")
                else "normal",
            ).pack(side="left", padx=4)
    row = tk.Frame(panel, bg=WHITE)
    row.grid(row=13, columnspan=3, sticky="w", pady=(10, 4))
    for op, title in [
        ("models", "预热模型"),
        (
            "close_env" if app.supervisor.active("env") else "env",
            "关闭环境" if app.supervisor.active("env") else "启动环境",
        ),
        ("check", "工位检查"),
        ("test", "离线测试"),
        ("all", "关闭全部服务"),
    ]:
        button(
            row,
            title,
            lambda cmd=op: manage(cmd),
            "danger" if op == "all" else "plain",
            pady=4,
        ).pack(side="left", padx=(0, 6))

    def save():
        new = {k: v.get() for k, v in values.items()}
        try:
            new["limit"] = int(new["limit"])
            if not 1 <= new["limit"] <= 50:
                raise ValueError
        except ValueError:
            return messagebox.showerror(
                "参数错误", "动作上限应为 1 到 50 的整数。", parent=top
            )
        if any(new[k] != app.prefs[k] for k in PATHS) and any(
            app.supervisor.active(n) for n in ("policy", "actor", "planner", "env")
        ):
            return messagebox.showwarning(
                "服务运行中", "更换模型前请先关闭全部服务。", parent=top
            )
        if app.supervisor.active("env") and new != app.prefs:
            return messagebox.showwarning(
                "环境运行中", "请先关闭当前环境。", parent=top
            )
        try:
            tmp = PREFS.with_suffix(".tmp")
            tmp.write_text(json.dumps(new, ensure_ascii=False, indent=2))
            tmp.replace(PREFS)
        except OSError as exc:
            return messagebox.showerror("设置保存失败", str(exc), parent=top)
        app.prefs = new
        app.apply_settings()
        top.destroy()
        return None

    bottom = tk.Frame(panel, bg=WHITE)
    bottom.grid(row=14, columnspan=3, sticky="ew", pady=(14, 0))
    button(bottom, "保存设置", save, "primary").pack(side="right")
    button(bottom, "取消", top.destroy, "text").pack(side="right", padx=8)
    button(
        bottom,
        "恢复默认值",
        lambda: [values[k].set(v) for k, v in defaults().items()],
        "text",
    ).pack(side="left")


def show_history(app):
    top = window(app, "历史记录")
    top.geometry("790x475")
    panel = tk.Frame(top, bg=WHITE, padx=18, pady=15)
    panel.pack(fill="both", expand=True)
    label(panel, "历史任务", 13, bold=True).pack(anchor="w")
    label(
        panel,
        "双击进入只读回放。可按工具调用逐步查看画面、结果和本轮保存的代码。",
        10,
        SUB,
    ).pack(anchor="w", pady=(3, 13))
    tree = ttk.Treeview(
        panel,
        columns=("date", "kind", "mode", "status"),
        show="headings",
        selectmode="browse",
    )
    for key, title, w in zip(
        tree["columns"],
        ("运行时间", "环境", "策略模式", "任务结果"),
        (188, 112, 158, 115),
        strict=True,
    ):
        tree.heading(key, text=title, anchor="w")
        tree.column(key, width=w, anchor="w")
    bottom = tk.Frame(panel, bg=WHITE)
    bottom.pack(side="bottom", fill="x", pady=(14, 0))
    scroll = ttk.Scrollbar(panel, command=tree.yview)
    scroll.pack(side="right", fill="y")
    tree.configure(yscrollcommand=scroll.set)
    tree.pack(fill="both", expand=True)
    paths = {}
    for path, desc in history(BASE):
        item = tree.insert("", "end", values=desc)
        paths[item] = path
    if paths:
        tree.selection_set(next(iter(paths)))
    else:
        label(bottom, "尚无任务记录", 10, SUB).pack(side="left")

    def select(open_folder=False):
        if tree.selection():
            path = paths[tree.selection()[0]]
            if open_folder:
                app.open_dir(path)
            else:
                top.destroy()
                app.replay(path)

    tree.bind("<Double-Button-1>", lambda _: select())
    button(bottom, "查看回放", select, "primary").pack(side="right")
    button(bottom, "打开目录", lambda: select(True)).pack(side="right", padx=8)
    button(bottom, "关闭", top.destroy, "text").pack(side="right")
