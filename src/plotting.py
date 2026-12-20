"""
纯 Pillow 绘图辅助模块（无需 matplotlib）。
提供简单的折线图和柱状图绘制，支持中文标签。

用法:
    from plotting import line_chart, bar_chart
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 颜色表（RGB）
COLORS = {
    "black": (30, 30, 30),
    "red": (214, 39, 40),
    "blue": (31, 119, 180),
    "green": (44, 160, 44),
    "orange": (255, 127, 14),
    "purple": (148, 103, 189),
    "gray": (127, 127, 127),
    "darkred": (140, 20, 20),
    "navy": (20, 40, 140),
}


def _font(size):
    for p in [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "msyh.ttc"),
              os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "simhei.ttf"),
              os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "simsun.ttc")]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _nice_ticks(lo, hi, n=5):
    """生成 nice 刻度。"""
    if not np.isfinite(lo) or not np.isfinite(hi):
        return np.linspace(0, 1, n)
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    raw = span / max(1, n - 1)
    mag = 10 ** np.floor(np.log10(raw)) if raw > 0 else 1.0
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if span / step <= n:
            break
    start = np.floor(lo / step) * step
    stop = np.ceil(hi / step) * step
    ticks = np.arange(start, stop + step * 0.5, step)
    return ticks


def _fmt(v):
    if abs(v) >= 1000 or abs(v) < 0.01 and v != 0:
        return f"{v:.2e}"
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v))}"
    return f"{v:.2f}"


class Chart:
    """简单折线图。"""

    def __init__(self, width=1100, height=680, left=95, right=40, top=70,
                 bottom=80):
        self.W, self.H = width, height
        self.left, self.right = left, right
        self.top, self.bottom = top, bottom
        self.img = Image.new("RGB", (width, height), (255, 255, 255))
        self.draw = ImageDraw.Draw(self.img)
        self.plot_w = width - left - right
        self.plot_h = height - top - bottom
        self._legend = []

    def axes(self, xlabel, ylabel, xlim, ylim, title=None):
        L, T = self.left, self.top
        R, B = L + self.plot_w, T + self.plot_h
        self.x0, self.x1 = float(xlim[0]), float(xlim[1])
        self.y0, self.y1 = float(ylim[0]), float(ylim[1])

        # 标题
        if title:
            f = _font(24)
            tw = self.draw.textlength(title, font=f)
            self.draw.text(((self.W - tw) / 2, 18), title, font=f,
                           fill=(20, 20, 20))

        # 网格与刻度
        xt = _nice_ticks(self.x0, self.x1, 6)
        yt = _nice_ticks(self.y0, self.y1, 6)
        f = _font(17)
        for xv in xt:
            if xv < self.x0 - 1e-9 or xv > self.x1 + 1e-9:
                continue
            px = self.mapx(xv)
            self.draw.line([(px, T), (px, B)], fill=(225, 225, 225), width=1)
            s = _fmt(xv)
            sw = self.draw.textlength(s, font=f)
            self.draw.text((px - sw / 2, B + 8), s, font=f,
                           fill=(40, 40, 40))
        for yv in yt:
            if yv < self.y0 - 1e-9 or yv > self.y1 + 1e-9:
                continue
            py = self.mapy(yv)
            self.draw.line([(L, py), (R, py)], fill=(225, 225, 225), width=1)
            s = _fmt(yv)
            sw = self.draw.textlength(s, font=f)
            self.draw.text((L - sw - 10, py - 9), s, font=f,
                           fill=(40, 40, 40))

        # 坐标轴
        self.draw.line([(L, T), (L, B)], fill=(20, 20, 20), width=2)
        self.draw.line([(L, B), (R, B)], fill=(20, 20, 20), width=2)

        # 轴标签
        f2 = _font(19)
        xw = self.draw.textlength(xlabel, font=f2)
        self.draw.text((L + self.plot_w / 2 - xw / 2, self.H - 40), xlabel,
                       font=f2, fill=(20, 20, 20))
        ylab_img = Image.new("RGB", (300, 30), (255, 255, 255))
        yd = ImageDraw.Draw(ylab_img)
        yd.text((0, 0), ylabel, font=f2, fill=(20, 20, 20))
        ylab_rot = ylab_img.rotate(90, expand=True)
        self.img.paste(ylab_rot, (8, int(T + self.plot_h / 2 - 150)))

    def mapx(self, v):
        return self.left + (v - self.x0) / (self.x1 - self.x0) * self.plot_w

    def mapy(self, v):
        return self.top + self.plot_h - (v - self.y0) / (self.y1 - self.y0) * self.plot_h

    def series(self, x, y, color="blue", label=None, width=2):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        pts = [(self.mapx(xi), self.mapy(yi)) for xi, yi in zip(x, y)]
        if len(pts) >= 2:
            self.draw.line(pts, fill=COLORS.get(color, color), width=width,
                           joint="curve")
        self._legend.append((label, COLORS.get(color, color))) if label else None

    def hline(self, yv, color="gray", label=None):
        py = self.mapy(yv)
        self.draw.line([(self.left, py), (self.left + self.plot_w, py)],
                       fill=COLORS.get(color, color), width=1)
        if label:
            self._legend.append((label, COLORS.get(color, color)))

    def vline(self, xv, color="gray", label=None):
        px = self.mapx(xv)
        self.draw.line([(px, self.top), (px, self.top + self.plot_h)],
                       fill=COLORS.get(color, color), width=1)
        if label:
            self._legend.append((label, COLORS.get(color, color)))

    def _draw_legend(self):
        if not getattr(self, "_legend", None):
            return
        f = _font(16)
        items = self._legend
        lh = 24
        x = self.left + self.plot_w - 190
        y = self.top + 10
        h = lh * len(items) + 8
        self.draw.rectangle([x - 8, y - 6, x + 185, y + h],
                            fill=(255, 255, 255), outline=(180, 180, 180))
        for i, (label, color) in enumerate(items):
            yy = y + i * lh
            self.draw.line([(x, yy + 8), (x + 28, yy + 8)], fill=color, width=3)
            self.draw.text((x + 36, yy), label, font=f, fill=(30, 30, 30))

    def save(self, path):
        self._draw_legend()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.img.save(path)


def line_chart(path, title, xlabel, ylabel, series, xlim=None, ylim=None,
               hlines=None, vlines=None, width=1100, height=680):
    """
    series: list of dict(name, x, y, color='blue', width=2)
    hlines: list of dict(y, color='gray', label=None)
    vlines: list of dict(x, color='gray', label=None)
    """
    allx = np.concatenate([np.asarray(s["x"], float) for s in series])
    ally = np.concatenate([np.asarray(s["y"], float) for s in series])
    if xlim is None:
        xlim = (float(np.min(allx)), float(np.max(allx)))
    if ylim is None:
        ymin, ymax = float(np.min(ally)), float(np.max(ally))
        pad = 0.08 * (ymax - ymin + 1e-9)
        ylim = (min(0.0, ymin - pad), ymax + pad)
    c = Chart(width, height)
    c.axes(xlabel, ylabel, xlim, ylim, title=title)
    if hlines:
        for hl in hlines:
            c.hline(hl["y"], hl.get("color", "gray"), hl.get("label"))
    if vlines:
        for vl in vlines:
            c.vline(vl["x"], vl.get("color", "gray"), vl.get("label"))
    for s in series:
        c.series(s["x"], s["y"], s.get("color", "blue"),
                 s.get("name"), s.get("width", 2))
    c.save(path)
    return path


def bar_chart(path, title, labels, values, colors=None, ylabel="",
              width=900, height=620):
    colors = colors or ["blue"] * len(values)
    ymax = max(values) * 1.15 if values else 1.0
    c = Chart(width, height)
    c.axes("", ylabel, (0, len(values)), (0, ymax), title=title)
    # 清除 x 轴的数值刻度标签，改用类别标签
    c.draw.rectangle(
        [c.left - 5, c.top + c.plot_h + 2,
         c.left + c.plot_w + 5, c.top + c.plot_h + 40],
        fill=(255, 255, 255))
    # 覆盖 x 轴标签
    f = _font(17)
    bw = c.plot_w / max(1, len(values))
    for i, (lab, val, col) in enumerate(zip(labels, values, colors)):
        x1 = c.left + i * bw + bw * 0.18
        x2 = c.left + (i + 1) * bw - bw * 0.18
        ytop = c.mapy(val)
        c.draw.rectangle([x1, ytop, x2, c.top + c.plot_h],
                         fill=COLORS.get(col, col))
        sw = c.draw.textlength(lab, font=f)
        c.draw.text((x1 + (x2 - x1) / 2 - sw / 2,
                     c.top + c.plot_h + 8), lab, font=f, fill=(30, 30, 30))
        s = _fmt(val)
        sw = c.draw.textlength(s, font=f)
        c.draw.text((x1 + (x2 - x1) / 2 - sw / 2, ytop - 24), s, font=f,
                    fill=(20, 20, 20))
    c.save(path)
    return path
