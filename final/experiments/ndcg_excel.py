"""Build the Excel workbook of sorted per-query nDCG@10 curves from ndcg_export.py's file.

    python3 ndcg_excel.py <in.npz> <out.xlsx>      (any Python with numpy and openpyxl; no project code)
"""
import sys

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as col

z = np.load(sys.argv[1], allow_pickle=False)
RW = [str(x) for x in z["rewriters"]]
NAMES = [str(x) for x in z["score_names"]]
QIDS = [str(x) for x in z["query_ids"]]
NQ = len(QIDS)
LABEL = {"7b": "Qwen2.5-7B", "lab": "Qwen4", "dense": "Qwen3.8-27B", "glimmer": "Muse Glimmer"}
MODEL = {"clap_fusion_w10": "CLAP Fusion", "clap_msa_w10": "CLAP Music/Speech", "peav_large_w30": "PE-AV",
         "Qwen2-Audio-7B-Instruct_v1": "Qwen2-Audio", "audio-flamingo-3-hf_v1": "Audio Flamingo 3"}
FAMILY = {"audio_rewrite": "只用短描述", "audio_rewrite_post": "短描述加貼文", "adapter": "adapter",
          "caption_post": "caption 對貼文", "caption_rewrite": "caption 對短描述", "log_duration": "音檔長度"}


def nice(name):
    for sep in "@:":
        if sep in name:
            fam, model = name.split(sep, 1)
            return f"{MODEL.get(model, model)}｜{FAMILY.get(fam, fam)}"
    return FAMILY.get(name, name)


FONT = "Arial"
HEAD = PatternFill("solid", fgColor="1F3864")
thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)


def head(ws, row, c, text, width=None):
    cell = ws.cell(row=row, column=c, value=text)
    cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
    cell.fill, cell.border = HEAD, BORDER
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    if width:
        ws.column_dimensions[col(c)].width = width


def put(ws, row, c, value, fmt=None, bold=False):
    cell = ws.cell(row=row, column=c, value=value)
    cell.font = Font(name=FONT, size=10, bold=bold)
    cell.border = BORDER
    cell.alignment = Alignment(horizontal="left" if isinstance(value, str) and not value.startswith("=") else "center", vertical="center")
    if fmt:
        cell.number_format = fmt
    return cell


def chart(ws, title, cols, anchor, first, last):
    ch = LineChart()
    ch.title, ch.height, ch.width = title, 8.5, 17
    ch.y_axis.title, ch.x_axis.title = "nDCG@10", "題目的名次（照這個分數的 nDCG 由高到低排）"
    ch.y_axis.scaling.min, ch.y_axis.scaling.max, ch.y_axis.majorUnit = 0, 1, 0.2
    ch.roundedCorners = False
    ch.x_axis.delete = ch.y_axis.delete = False
    ch.x_axis.tickLblSkip = ch.x_axis.tickMarkSkip = 20
    for c in cols:
        ch.add_data(Reference(ws, min_col=c, min_row=first - 1, max_row=last), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=first, max_row=last))
    for s in ch.series:
        s.smooth = False
        s.marker.symbol = "none"
    if ch.legend is not None:
        ch.legend.position, ch.legend.overlay = "b", False
    for t in (ch.title, ch.x_axis.title, ch.y_axis.title):
        if t is not None:
            t.overlay = False
    ws.add_chart(ch, anchor)


wb = Workbook()
ws0 = wb.active
ws0.title = "總表"
sheets = {}
FIRST, LAST = 3, 2 + NQ                       # data rows of the sorted-curve sheets

# ---- one sheet per rewriter: every score's nDCG sorted from high to low ---------------------------------
for rw in RW:
    ws = wb.create_sheet(f"排序_{rw}")
    sheets[rw] = ws
    ws.cell(row=1, column=1, value=f"改寫模型 {LABEL.get(rw, rw)}：每一欄是一個分數單獨排序時，{NQ} 題訓練題的 nDCG@10，由高到低排（每一欄各自排序，同一列不是同一題）").font = Font(name=FONT, bold=True, size=11)
    head(ws, 2, 1, "名次", 7)
    series = [(nice(n), z[f"alone_{rw}"][j]) for j, n in enumerate(NAMES)] + [(f"排序器（{LABEL.get(rw, rw)} 的 14 個分數）", z[f"ranker_{rw}"])]
    for c, (name, v) in enumerate(series, 2):
        head(ws, 2, c, name, 15)
        for i, x in enumerate(np.sort(v)[::-1]):
            ws.cell(row=FIRST + i, column=c, value=round(float(x), 4)).number_format = "0.000"
    for i in range(NQ):
        ws.cell(row=FIRST + i, column=1, value=i + 1)
    ws.row_dimensions[2].height = 44
    ws.freeze_panes = "B3"
    groups = [("CLAP Fusion 的三個分數", [2, 3, 4]), ("CLAP Music/Speech 的三個分數", [5, 6, 7]), ("PE-AV 的三個分數", [8, 9, 10]),
              ("四個 caption 分數", [11, 12, 13, 14]), ("14 個分數合起來的排序器", [16])]
    for k, (title, cols) in enumerate(groups):
        chart(ws, f"{LABEL.get(rw, rw)}：{title}", cols, f"{col(19 + (k % 2) * 11)}{3 + (k // 2) * 18}", FIRST, LAST)

# ---- rankers together ------------------------------------------------------------------------------------
wr = wb.create_sheet("排序_排序器")
wr.cell(row=1, column=1, value="每個改寫模型各自的排序器，以及幾個排序器取平均：nDCG@10 由高到低排（每一欄各自排序）").font = Font(name=FONT, bold=True, size=11)
head(wr, 2, 1, "名次", 7)
rank_series = [(f"排序器 {LABEL.get(rw, rw)}", z[f"ranker_{rw}"]) for rw in RW] + [(f"{k} 個排序器平均", z[f"avg{k}"]) for k in range(2, len(RW) + 1)]
for c, (name, v) in enumerate(rank_series, 2):
    head(wr, 2, c, name, 16)
    for i, x in enumerate(np.sort(v)[::-1]):
        wr.cell(row=FIRST + i, column=c, value=round(float(x), 4)).number_format = "0.000"
for i in range(NQ):
    wr.cell(row=FIRST + i, column=1, value=i + 1)
wr.row_dimensions[2].height = 34
wr.freeze_panes = "B3"
chart(wr, "各個排序器和平均", list(range(2, 2 + len(rank_series))), f"{col(4 + len(rank_series))}3", FIRST, LAST)

# ---- per query, not sorted -----------------------------------------------------------------------------
wq = wb.create_sheet("逐題")
wq.cell(row=1, column=1, value="每一列是同一題（沒有排序）。可以用篩選找出某個分數是 0、另一個分數很高的題目").font = Font(name=FONT, bold=True, size=11)
cols_q = [("題目編號", QIDS), ("相關音檔數", z["n_relevant"].tolist()), ("人評過的音檔數", z["n_judged"].tolist())]
for rw in RW:
    cols_q += [(f"{rw}｜{nice(n)}", z[f"alone_{rw}"][j]) for j, n in enumerate(NAMES)] + [(f"{rw}｜排序器", z[f"ranker_{rw}"])]
cols_q += [(f"{k} 個排序器平均", z[f"avg{k}"]) for k in range(2, len(RW) + 1)]
for c, (name, v) in enumerate(cols_q, 1):
    head(wq, 2, c, name, 14)
    for i, x in enumerate(v):
        cell = wq.cell(row=3 + i, column=c, value=x if isinstance(x, (str, int)) else round(float(x), 4))
        if c > 3:
            cell.number_format = "0.000"
wq.row_dimensions[2].height = 58
wq.freeze_panes = "D3"
wq.auto_filter.ref = f"A2:{col(len(cols_q))}{2 + NQ}"

# ---- summary: formulas over the sorted sheets ---------------------------------------------------------
ws0["A1"] = "IRIE Task 1：每個分數單獨排序的 nDCG@10（訓練題，沒有排序器），四個改寫模型各一套"
ws0["A1"].font = Font(name=FONT, bold=True, size=14)
ws0["A2"] = f"{NQ} 題訓練題。平均、0 分題數、滿分題數、中位數都是從各個「排序_」分頁算出來的公式。分數 3 個不受改寫模型影響：caption 對貼文（2 個）和音檔長度。"
ws0["A2"].font = Font(name=FONT, size=10)
r = 4
ws0.column_dimensions["A"].width = 34
for rw in RW:
    ws0.cell(row=r, column=1, value=f"改寫模型：{LABEL.get(rw, rw)}").font = Font(name=FONT, bold=True, size=12)
    r += 1
    for c, t in enumerate(["分數", "平均 nDCG@10", "0 分的題數", "滿分的題數", "中位數", "大於 0 的題目的平均"], 1):
        head(ws0, r, c, t, 34 if c == 1 else 15)
    sh = f"'排序_{rw}'"
    names = [nice(n) for n in NAMES] + ["排序器（14 個分數合起來）"]
    for j, name in enumerate(names):
        r += 1
        c_ = col(2 + j) if j < len(NAMES) else col(16)
        rng = f"{sh}!{c_}{FIRST}:{c_}{LAST}"
        put(ws0, r, 1, name, bold=(j == len(NAMES)))
        put(ws0, r, 2, f"=AVERAGE({rng})", "0.0000")
        put(ws0, r, 3, f"=COUNTIF({rng},0)", "0")
        put(ws0, r, 4, f"=COUNTIF({rng},\">=0.9999\")", "0")
        put(ws0, r, 5, f"=MEDIAN({rng})", "0.000")
        put(ws0, r, 6, f"=IFERROR(AVERAGEIF({rng},\">0\"),0)", "0.000")
    r += 2
ws0.cell(row=r, column=1, value="幾個排序器取平均").font = Font(name=FONT, bold=True, size=12)
r += 1
for c, t in enumerate(["系統", "平均 nDCG@10", "0 分的題數", "滿分的題數", "中位數", "大於 0 的題目的平均"], 1):
    head(ws0, r, c, t)
for j, (name, _) in enumerate(rank_series):
    r += 1
    c_ = col(2 + j)
    rng = f"'排序_排序器'!{c_}{FIRST}:{c_}{LAST}"
    put(ws0, r, 1, name)
    put(ws0, r, 2, f"=AVERAGE({rng})", "0.0000")
    put(ws0, r, 3, f"=COUNTIF({rng},0)", "0")
    put(ws0, r, 4, f"=COUNTIF({rng},\">=0.9999\")", "0")
    put(ws0, r, 5, f"=MEDIAN({rng})", "0.000")
    put(ws0, r, 6, f"=IFERROR(AVERAGEIF({rng},\">0\"),0)", "0.000")
wb.save(sys.argv[2])
print("saved", sys.argv[2])
