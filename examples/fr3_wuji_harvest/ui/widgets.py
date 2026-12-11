"""Tk presentation of station snapshots and agent activity."""

import re
import tkinter as tk
from tkinter import ttk

from monitor import CAMERAS, TOOLS
from PIL import Image, ImageTk

BG = "#eef2f5"
WHITE = "#ffffff"
INK = "#172d3c"
NAVY = "#112a3a"
SUB = "#526979"
LINE = "#dce4e9"
GREEN = "#007966"
MINT = "#dff5ed"
RED = "#ba3935"
GOLD = "#996000"
FONT = "Noto Sans CJK SC"
MONO = "DejaVu Sans Mono"


def label(parent, text="", size=10, fg=INK, bold=False, **opts):
    return tk.Label(
        parent,
        text=text,
        font=(FONT, size, "bold" if bold else "normal"),
        bg=opts.pop("bg", parent["bg"]),
        fg=fg,
        anchor="w",
        bd=0,
        **opts,
    )


def button(parent, title, cmd, style="plain", **kw):
    bg, fg = {
        "plain": ("#edf2f5", INK),
        "primary": (GREEN, WHITE),
        "danger": ("#fff0ee", RED),
        "nav": ("#203e50", "#eaf5fa"),
        "text": (WHITE, GREEN),
    }[style]
    return tk.Button(
        parent,
        text=title,
        command=cmd,
        relief="flat",
        overrelief="flat",
        font=(FONT, kw.pop("size", 10), "bold"),
        highlightthickness=0,
        bd=0,
        bg=bg,
        fg=fg,
        activebackground="#ccebe4",
        activeforeground=INK,
        disabledforeground="#82939f",
        cursor="hand2",
        padx=kw.pop("padx", 13),
        pady=kw.pop("pady", 6),
        **kw,
    )


def card(parent, **opts):
    return tk.Frame(
        parent, bg=WHITE, highlightbackground=LINE, highlightthickness=1, **opts
    )


def logo(parent):
    c = tk.Canvas(parent, width=39, height=38, highlightthickness=0, bg=NAVY)
    c.create_oval(3, 9, 34, 36, fill="#fc7660", outline="")
    c.create_polygon(
        18,
        12,
        7,
        6,
        16,
        7,
        20,
        0,
        22,
        7,
        33,
        7,
        25,
        12,
        27,
        17,
        18,
        13,
        12,
        18,
        fill="#69deb0",
    )
    c.create_oval(9, 16, 13, 20, fill="#ffe8d7", outline="")
    return c


class Cameras:
    def __init__(self, parent):
        self.panel = tk.Frame(parent, bg=BG)
        self.panel.rowconfigure(0, weight=1)
        self.surfaces = {}
        self.refs = {}
        self.images = {}
        self.boxes = []
        self.selected = None
        self.fruit = ""
        self.visible = True
        self.annotation = True
        for i, (key, title) in enumerate(
            zip(CAMERAS, ("头部相机", "左腕相机", "右腕相机"), strict=True)
        ):
            self.panel.columnconfigure(i, weight=1, uniform="cam")
            cell = card(self.panel)
            cell.grid(
                row=0,
                column=i,
                sticky="nsew",
                padx=(0 if i == 0 else 6, 0 if i == 2 else 6),
            )
            top = tk.Frame(cell, bg=WHITE, padx=12, pady=7)
            top.pack(fill="x")
            label(top, title, 10, bold=True).pack(side="left")
            label(top, f"CAM  0{i}", 9, SUB).pack(side="right")
            c = tk.Canvas(cell, bg="#192f3c", height=1, width=1, highlightthickness=0)
            c.pack(fill="both", expand=True)
            self.surfaces[key] = c
            c.bind("<Configure>", lambda _, k=key: self.draw(k))
            c.bind("<Double-Button-1>", lambda _, k=key, t=title: self.zoom(k, t))

    def set(self, images, boxes=None, selected=None, fruit=""):
        self.images = images
        self.boxes = boxes or []
        self.selected = selected
        self.fruit = fruit
        for key in CAMERAS:
            self.draw(key)

    def zoom(self, key, title):
        if not self.visible or key not in self.images:
            return
        top = tk.Toplevel(self.panel)
        top.title(title + "  ·  当前快照")
        top.geometry("920x680")
        canvas = tk.Canvas(top, bg=NAVY, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        state = (self.images[key], list(self.boxes), self.selected, self.fruit)
        canvas.bind("<Configure>", lambda _: self.render(canvas, key, *state))
        top.bind("<Escape>", lambda _: top.destroy())

    def draw(self, key):
        c = self.surfaces[key]
        self.render(
            c,
            key,
            self.images.get(key) if self.visible else None,
            self.boxes,
            self.selected,
            self.fruit,
        )

    def render(self, c, key, image, boxes, selected, fruit):
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        if not image or min(w, h) < 3:
            c.create_text(
                w / 2,
                h / 2,
                text="等待画面" if self.visible else "预览已关闭",
                fill="#a3bac6",
                font=(FONT, 11),
            )
            return
        scale = min(w / image.width, h / image.height)
        sw, sh = max(1, int(scale * image.width)), max(1, int(scale * image.height))
        x, y = (w - sw) // 2, (h - sh) // 2
        c.photo = ImageTk.PhotoImage(image.resize((sw, sh), Image.Resampling.BILINEAR))
        c.create_image(x, y, image=c.photo, anchor="nw")
        if key != "cam0" or not self.annotation:
            return
        for b in boxes:
            a, t, r, d = [i / 1000 for i in b]
            left, top, right, bottom = x + a * sw, y + t * sh, x + r * sw, y + d * sh
            pad = 3
            color = "#34ffb8" if b == selected else "#ffd35b"
            c.create_rectangle(
                left - pad,
                top - pad,
                right + pad,
                bottom + pad,
                outline=color,
                width=2 if b == selected else 1,
            )
            if b == selected:
                c.create_rectangle(
                    left - 3, top - 22, left + 32, top - 3, fill=color, outline=""
                )
                c.create_text(
                    left + 14, top - 12, text=fruit, fill=NAVY, font=(MONO, 9, "bold")
                )


class Feed:
    def __init__(self, parent):
        self.panel = card(parent)
        head = tk.Frame(self.panel, bg=WHITE, padx=14, pady=9)
        head.pack(fill="x")
        label(head, "Agent 执行过程", 11, bold=True).pack(side="left")
        self.live = label(head, "等待任务", 9, GREEN, True)
        self.live.pack(side="right")
        self.text = tk.Text(
            self.panel,
            bd=0,
            highlightthickness=0,
            bg=WHITE,
            wrap="none",
            width=1,
            height=1,
            padx=14,
            pady=3,
            spacing1=3,
            spacing3=4,
            font=(FONT, 10),
            cursor="arrow",
            state="disabled",
        )
        scroll = ttk.Scrollbar(self.panel, command=self.text.yview)
        scroll.pack(side="right", fill="y")
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(fill="both", expand=True)
        for tag, color in {
            "ok": GREEN,
            "warn": GOLD,
            "error": RED,
            "active": "#2175c7",
            "note": SUB,
        }.items():
            self.text.tag_configure(tag, foreground=color)
        self.text.tag_configure("clock", font=(MONO, 9), foreground="#728692")
        self.text.tag_configure("tool", font=(MONO, 9), foreground=SUB)

    def show(self, notes, view):
        w = self.text
        w.configure(state="normal")
        w.delete("1.0", "end")
        for stamp, msg, tag in notes:
            w.insert("end", stamp + "   ", "clock")
            w.insert("end", "●  " + msg + "\n", tag)
        for stamp, name, detail, style in view.lines:
            w.insert("end", stamp + "   ", "clock")
            w.insert("end", "●  ", style)
            w.insert("end", TOOLS[name] + "   ")
            w.insert("end", name + "   ", "tool")
            w.insert("end", detail + "\n", style)
        w.configure(state="disabled")
        w.see("end")
        self.live.configure(
            text=view.current
            or (f"{len(view.lines)} 次调用" if view.lines else "等待调用")
        )


class Code:
    def __init__(self, parent, open_dir):
        self.panel = tk.Frame(parent, bg=NAVY)
        head = tk.Frame(self.panel, bg="#1a3849", padx=14, pady=7)
        head.pack(fill="x")
        label(head, "策略代码", 11, "#f1f8ff", True).pack(side="left")
        self.name = label(head, "Code as Policy", 9, "#9ec7d6")
        self.name.pack(side="left", padx=12)
        button(head, "打开目录  ↗", open_dir, "nav", size=9, pady=2).pack(side="right")
        self.text = tk.Text(
            self.panel,
            bg=NAVY,
            fg="#dbeaf2",
            wrap="none",
            bd=0,
            highlightthickness=0,
            insertbackground=WHITE,
            selectbackground="#346883",
            height=1,
            width=1,
            padx=14,
            pady=10,
            font=(MONO, 10),
            spacing3=3,
            state="disabled",
        )
        for axis, side, fill in (("x", "bottom", "x"), ("y", "right", "y")):
            scroll = ttk.Scrollbar(
                self.panel,
                orient="horizontal" if axis == "x" else "vertical",
                command=getattr(self.text, axis + "view"),
            )
            scroll.pack(side=side, fill=fill)
            self.text.configure(**{axis + "scrollcommand": scroll.set})
        self.text.pack(fill="both", expand=True)
        for key, color in [
            ("word", "#d1b6ff"),
            ("call", "#6de5bb"),
            ("comment", "#91afbf"),
            ("string", "#ffcc91"),
        ]:
            self.text.tag_configure(key, foreground=color)
        self.last = None

    def show(self, filename, code, mode):
        key = (filename, code, mode)
        if key == self.last:
            return
        self.last = key
        direct = mode == "tool_calling"
        self.name.configure(
            text=filename or ("Tool Calling" if direct else "Code as Policy")
        )
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", "end")
        if not code:
            t.insert(
                "end",
                "直接调用工具，本轮不生成策略脚本。"
                if direct
                else "等待 Agent 写入 Python 程序…",
                "comment",
            )
        else:
            t.insert("end", code)
            for i, line in enumerate(code.splitlines()[:2500], 1):
                for m in re.finditer(
                    r"""(?P<comment>\#.*)|(?P<string>"[^"]*"|'[^']*')|(?P<word>\b(?:from|import|with|as|if|else|for|in|def|try|except|return|class|while|break|raise)\b)|(?P<call>\b\w+(?=\())""",
                    line,
                ):
                    t.tag_add(m.lastgroup, f"{i}.{m.start()}", f"{i}.{m.end()}")
        t.configure(state="disabled")
