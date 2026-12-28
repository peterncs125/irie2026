"""Case studies for one single score: a listening page for a few TRAINING queries.

    uv run python case_study.py <output_folder> [--tag clap_fusion_w10] [--mode rewrite] [--per-group 3] [--top 20]

For one audio-text model and one query text (mode "rewrite" = the 7B short description alone, the plainest
of that model's three scores) every training query is ranked by that score only, with no ranker. Three
queries with the highest nDCG@10, three in the middle and three that scored 0 are put on one HTML page:
the post, the short description, the top clips with their similarity, the grade people gave, and two
players per clip (the 10 s the model found most similar, and the whole clip). Relevant clips that did not
reach the top are listed too, with the rank they got.

Training queries only: test queries have no labels and may not be inspected by hand. The page is for the
person running it; it is written to a folder (index.html + audio/) and zipped.
"""
import argparse
import html
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml

from src.common.eval import ndcg_at_10
from src.common.paths import CACHE, ROOT
from src.task1 import data
from src.task1.experts.caption_audio import load_captions
from src.task1.experts.rank import embed_queries
from src.task1.learning.features import FeatureBuilder
from src.task1.query.rewrite import load_rewrites
from src.task1.query.text import clean

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tag", default="clap_fusion_w10")
ap.add_argument("--mode", default="rewrite", choices=["rewrite", "rewrite+title_query", "title_query"])
ap.add_argument("--per-group", type=int, default=3)
ap.add_argument("--groups", default="high,middle,zero")
ap.add_argument("--plan", default="simple", choices=["simple", "types"])
ap.add_argument("--top", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--chart-top", type=int, default=50)
ap.add_argument("--min-relevant", type=int, default=1)
ap.add_argument("--max-full-mb", type=float, default=15.0)
args = ap.parse_args()
OUT = Path(args.out)
(OUT / "audio").mkdir(parents=True, exist_ok=True)
MEDIA = r"\b(?:movie|film|game|show|series|song|trailer|cartoon|anime|episode)s?\b"   # as in analysis/breakdown.py

cfg = yaml.safe_load((ROOT / "configs/audio_final.yaml").read_text())
RW = cfg["rewrite_tag"]
WIN_S = int(re.search(r"_w(\d+)$", args.tag).group(1))
clip_ids = data.load_corpus().sound_id.tolist()
qrels = data.load_qrels()
train = data.load_queries("train")
train = train[train.query_id.isin(qrels)].reset_index(drop=True)
rewrites = load_rewrites(RW)
index = FeatureBuilder(cfg)._index(args.tag)
matrix, starts = index.matrix.astype(np.float32), np.asarray(index.starts)
counts = np.diff(np.append(starts, matrix.shape[0]))
inside = (np.arange(matrix.shape[0]) - np.repeat(starts, counts)).astype(np.int32)
embs = embed_queries(train, args.mode, args.tag, RW)


def score_query(qid):
    """Clip scores exactly as the system computes this score, and the window to listen to for each clip."""
    sims = np.asarray(embs[qid], dtype=np.float32) @ matrix.T                 # (text pieces, windows)
    scores = np.maximum.reduceat(sims, starts, axis=1).mean(axis=0)          # best window per piece, averaged
    mean = sims.mean(axis=0)
    best = np.maximum.reduceat(mean, starts)
    hit = np.where(mean >= np.repeat(best, counts), inside, np.iinfo(np.int32).max)
    return scores, np.minimum.reduceat(hit, starts)                          # window = best on average over the pieces


S, W, per = {}, {}, {}
for r in train.itertuples():
    S[r.query_id], W[r.query_id] = score_query(r.query_id)
    per[r.query_id] = ndcg_at_10([clip_ids[c] for c in np.argsort(-S[r.query_id])[:10]], qrels[r.query_id])
n_relevant = {q: sum(g >= 1 for g in qrels[q].values()) for q in per}
order = sorted((q for q in per if n_relevant[q] >= args.min_relevant), key=lambda q: -per[q])   # only the simple plan uses this filter
values = np.array([per[q] for q in per])          # all training queries, for the numbers shown on the page
rng = np.random.default_rng(args.seed)
n = args.per_group
high = order[:n]
zeros = [q for q in order if per[q] == 0]
all_zeros = [q for q in per if per[q] == 0]
low = [zeros[i] for i in sorted(rng.choice(len(zeros), size=min(n, len(zeros)), replace=False))] if zeros else order[-n:]
nonzero = [q for q in order if per[q] > 0 and q not in high]
mid_value = float(np.median([per[q] for q in nonzero])) if nonzero else 0.0
mid = sorted(nonzero, key=lambda q: abs(per[q] - mid_value))[:n]
chosen = [("high", q) for q in high] + [("middle", q) for q in sorted(mid, key=lambda q: -per[q])] + [("zero", q) for q in low]
chosen = [(g, q) for g, q in chosen if g in args.groups.split(",")]
print(f"{len(per)} training queries; mean nDCG@10 of this score alone = {values.mean():.4f}; "
      f"queries at 0: {len(all_zeros)}; at 1: {int((values == 1).sum())}; queries with at least {args.min_relevant} relevant clips: {len(order)}", flush=True)

# ---- the other stored scores of the same queries (for "who found it" and for picking cases by type) ----
pos = {s_: i for i, s_ in enumerate(clip_ids)}
OTHER = {}
store = CACHE / "scores" / "base_7b.npz"
if store.exists():
    z = np.load(store, allow_pickle=False)
    names, row_of = [str(x) for x in z["names"]], {str(q): i for i, q in enumerate(z["train_ids"])}
    want = {"短描述加貼文": f"audio_rewrite_post@{args.tag}", "adapter": f"adapter@{args.tag}",
            "AF3 caption 對貼文": "caption_post:audio-flamingo-3-hf_v1", "Qwen2-Audio caption 對貼文": "caption_post:Qwen2-Audio-7B-Instruct_v1"}
    for label, name in want.items():
        if name in names:
            m = z["train"][names.index(name)]
            OTHER[label] = {q: m[row_of[str(q)]] for q in per if str(q) in row_of}
ND = {label: {q: ndcg_at_10([clip_ids[c] for c in np.argsort(-v[q])[:10]], qrels[q]) for q in v} for label, v in OTHER.items()}


def rel_ranks(q, scores):
    order_ = np.argsort(-scores)
    rank_of = np.empty(len(clip_ids), dtype=int)
    rank_of[order_] = np.arange(1, len(clip_ids) + 1)
    return sorted(int(rank_of[pos[s_]]) for s_, g in qrels[q].items() if g >= 1 and s_ in pos)


TEXT = {r.query_id: clean(f"{r.title}. {r.query}").lower() for r in train.itertuples()}
is_media = {q: bool(re.search(MEDIA, t)) for q, t in TEXT.items()}
is_link = {r.query_id: bool(re.search(r"http|www\.", f"{r.title} {r.query}".lower())) for r in train.itertuples()}   # clean() removes links, so look at the raw text
RR = {q: rel_ranks(q, S[q]) for q in per}
TYPES = {}                                    # type -> (title, why it is here, candidates best first)
if args.plan == "types":
    rnd = lambda qs: [qs[i] for i in rng.permutation(len(qs))]
    zero = [q for q in per if per[q] == 0 and RR[q]]
    clear = lambda q: not is_media[q] and not is_link[q]
    TYPES["成功的例子"] = ("這個分數排得最好的題目（相關音檔越多的越優先）", sorted((q for q in per if per[q] >= 0.99), key=lambda q: -len(RR[q])) or order)
    TYPES["指名電影、遊戲、歌曲，而且 0 分"] = ("同學記錄：指名類的分數只有一半。貼文含 movie、game、song 這類字（關鍵字比對，可能誤判）", rnd([q for q in zero if is_media[q]]))
    TYPES["貼文有連結，而且 0 分"] = ("要聽的聲音在連結裡，文字本身可能沒描述", rnd([q for q in zero if is_link[q]]))
    TYPES["描述看起來清楚卻 0 分，相關音檔排得很後面"] = ("沒有指名、沒有連結，但相關音檔的名次中位數最差。可能是模型聽不出來，也可能是評審接受了描述找不到的替代品",
                                                        sorted((q for q in zero if clear(q)), key=lambda q: -float(np.median(RR[q]))))
    TYPES["差一點：相關音檔排在 11 到 30 名"] = ("0 分，但最好的相關音檔只差一點進前 10 名。看前 10 名是什麼擠掉了它",
                                               sorted((q for q in zero if 11 <= RR[q][0] <= 30), key=lambda q: RR[q][0]))
    TYPES["模型很有把握卻 0 分"] = ("描述清楚、第 1 名的相似度特別高，但前 10 名沒有一個被評為相關。聽聽前幾名是不是其實符合、只是沒人評過",
                                    sorted((q for q in zero if clear(q)), key=lambda q: -float(S[q].max())))
    if "短描述加貼文" in ND:
        d = {q: ND["短描述加貼文"][q] - per[q] for q in per}
        TYPES["加上貼文後好很多"] = ("只用短描述時分數低，把貼文也給模型讀就變好：短描述可能漏了貼文裡的重點", sorted(d, key=lambda q: -d[q]))
        TYPES["加上貼文後反而變差"] = ("短描述單獨比較好：貼文裡有干擾模型的內容", sorted(d, key=lambda q: d[q]))
    if "AF3 caption 對貼文" in ND:
        d = {q: ND["AF3 caption 對貼文"][q] - per[q] for q in per}
        TYPES["caption 找得到、聲音模型找不到"] = ("文字比對（貼文對 Audio Flamingo 3 的 caption）的分數比這個聲音分數高最多", sorted(d, key=lambda q: -d[q]))
        TYPES["聲音模型找得到、caption 找不到"] = ("同學記錄：很多 caption 太籠統。這題聲音分數高、caption 分數低，看相關音檔的 caption 寫了什麼", sorted(d, key=lambda q: d[q]))
    chosen, used = [], set()
    for t, (_, cands) in TYPES.items():
        took = 0
        for q in cands:
            if q not in used and took < n:
                chosen.append((t, q))
                used.add(q)
                took += 1
        print(f"type '{t}': {len(cands)} candidates, {took} taken", flush=True)
CAPS = {}
for cap_tag, cap_label in (("audio-flamingo-3-hf_v1", "AF3"), ("Qwen2-Audio-7B-Instruct_v1", "Qwen2-Audio")):
    try:
        CAPS[cap_label] = load_captions(clip_ids, cap_tag)
    except Exception as e:                      # the page still works without captions
        print(f"captions of {cap_label} not shown: {type(e).__name__}", flush=True)


def cut(sid, window):
    """mp3 of the chosen window; returns the file name inside audio/."""
    name = f"{sid}_w{window}.mp3"
    if not (OUT / "audio" / name).exists():
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(window * WIN_S), "-t", str(WIN_S), "-i", str(data.audio_path(sid)),
               "-ac", "1", "-b:a", "64k", str(OUT / "audio" / name)]
        if subprocess.run(cmd, capture_output=True).returncode != 0 or not (OUT / "audio" / name).exists():
            return None
    return name


def full(sid):
    src = data.audio_path(sid)
    mb = src.stat().st_size / 1e6
    if mb > args.max_full_mb:
        return None, mb
    name = f"{sid}.mp3"
    if not (OUT / "audio" / name).exists():
        shutil.copy(src, OUT / "audio" / name)
    return name, mb


def player(name):
    return f'<audio controls preload="none" src="audio/{html.escape(name)}"></audio>' if name else "&mdash;"


GRADE = {2: ("2", "#15803D"), 1: ("1", "#65A30D"), 0: ("0", "#B91C1C")}
CW, CH, ML, MB, MT = 1040, 250, 56, 38, 16            # chart size and margins


def frame(K, y_ticks, y_of, y_title):
    """Axes shared by both charts: x = rank 1..K."""
    x_of = lambda r: ML + (r - 0.5) * (CW - ML - 10) / K
    out = [f'<svg viewBox="0 0 {CW} {CH}" width="100%" style="max-width:{CW}px;background:#fff">',
           f'<line x1="{ML}" y1="{CH - MB}" x2="{CW - 10}" y2="{CH - MB}" stroke="#111"/><line x1="{ML}" y1="{MT}" x2="{ML}" y2="{CH - MB}" stroke="#111"/>']
    for v, label in y_ticks:
        out.append(f'<line x1="{ML}" y1="{y_of(v):.1f}" x2="{CW - 10}" y2="{y_of(v):.1f}" stroke="#E5E7EB"/>'
                   f'<text x="{ML - 6}" y="{y_of(v) + 4:.1f}" font-size="12" text-anchor="end">{label}</text>')
    for r in [1] + list(range(5, K + 1, 5)):
        out.append(f'<text x="{x_of(r):.1f}" y="{CH - MB + 15}" font-size="11" text-anchor="middle">{r}</text>')
    out.append(f'<text x="{(ML + CW) / 2}" y="{CH - 4}" font-size="12" text-anchor="middle">照這個相似度排的名次（1 = 最像）</text>'
               f'<text x="14" y="{(MT + CH - MB) / 2}" font-size="12" text-anchor="middle" transform="rotate(-90 14 {(MT + CH - MB) / 2})">{y_title}</text>')
    return out, x_of


def steps(values, x_of, y_of, K, color, width, dash=""):
    half = (CW - ML - 10) / K / 2
    pts = []
    for r, v in enumerate(values, 1):
        pts += [f"{x_of(r) - half:.1f},{y_of(v):.1f}", f"{x_of(r) + half:.1f},{y_of(v):.1f}"]
    return f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="{width}" {dash}/>'


def charts(qid, top):
    """Two charts over the first K ranks: grade (actual against ideal), and similarity."""
    K = min(args.chart_top, len(top))
    grades = [qrels[qid].get(clip_ids[c]) for c in top[:K]]
    actual = [g if g is not None else 0 for g in grades]
    ideal = (sorted((g for g in qrels[qid].values() if g >= 1), reverse=True) + [0] * K)[:K]
    y_g = lambda v: CH - MB - v * (CH - MB - MT) / 2.2
    a, x_of = frame(K, [(0, "0"), (1, "1"), (2, "2")], y_g, "人標的等級")
    w = (CW - ML - 10) / K
    for r, g in enumerate(grades, 1):
        if g is not None and g >= 1:
            a.append(f'<rect x="{x_of(r) - w / 2 + 1:.1f}" y="{y_g(g):.1f}" width="{w - 2:.1f}" height="{y_g(0) - y_g(g):.1f}" fill="#FCA5A5"/>')
        elif g == 0:
            a.append(f'<text x="{x_of(r):.1f}" y="{y_g(0) - 4:.1f}" font-size="11" text-anchor="middle" fill="#B91C1C">x</text>')
    a += [steps(ideal, x_of, y_g, K, "#111", 2, 'stroke-dasharray="6 4"'), steps(actual, x_of, y_g, K, "#DC2626", 2.5), "</svg>"]
    sims = [float(S[qid][c]) for c in top[:K]]
    lo, hi = min(sims), max(sims)
    pad = (hi - lo) * 0.1 or 0.01
    y_s = lambda v: CH - MB - (v - (lo - pad)) * (CH - MB - MT) / (hi - lo + 2 * pad)
    ticks = [(lo + (hi - lo) * i / 4, f"{lo + (hi - lo) * i / 4:.3f}") for i in range(5)]
    b, x_of = frame(K, ticks, y_s, "相似度")
    b.append(f'<polyline points="{" ".join(f"{x_of(r):.1f},{y_s(v):.1f}" for r, v in enumerate(sims, 1))}" fill="none" stroke="#2563EB" stroke-width="2"/>')
    for r, (v, g) in enumerate(zip(sims, grades), 1):
        if g is not None:
            b.append(f'<circle cx="{x_of(r):.1f}" cy="{y_s(v):.1f}" r="6" fill="{GRADE[g][1]}" stroke="#fff" stroke-width="1.5"/>')
        else:
            b.append(f'<circle cx="{x_of(r):.1f}" cy="{y_s(v):.1f}" r="2.5" fill="#2563EB"/>')
    b.append("</svg>")
    return ("<h3>圖 1：每個名次的等級</h3><p><span style='color:#DC2626'>&#9632; 紅色實線和長條</span>：模型排在那個名次的音檔，人標的等級"
            "（沒人評過的算 0；紅色小叉 = 人評過、給 0 分）。<b>- - 黑色虛線</b>：理想的順序，相關的全部排最前面。"
            f"畫到第 {K} 名。</p>" + "".join(a) +
            "<h3>圖 2：每個名次的相似度</h3><p>藍線：那個名次的音檔的相似度。大圓點是人評過的音檔："
            "<span style='color:#15803D'>&#9679; 2 分</span>、<span style='color:#65A30D'>&#9679; 1 分</span>、"
            "<span style='color:#B91C1C'>&#9679; 0 分</span>。小藍點：沒人評過。</p>" + "".join(b))


def cap_cell(sid):
    out = []
    for label, caps in CAPS.items():
        text = " / ".join(str(x) for x in caps.get(sid, []))
        if text:
            out.append(f"<b>{label}</b>: {html.escape(text[:400])}")
    return "<br>".join(out) or "&mdash;"


def row(rank, c, qid):
    sid = clip_ids[c]
    g = qrels[qid].get(sid)
    label, color = GRADE.get(g, ("沒人評過", "#6B7280")) if g is not None else ("沒人評過", "#6B7280")
    w = int(W[qid][c])
    part, (whole, mb) = cut(sid, w), full(sid)
    n_win = int(counts[c])
    whole_cell = player(whole) if whole else f"太長，沒有放進來（{mb:.0f} MB）"
    return (f"<tr><td>{rank}</td><td>{S[qid][c]:.3f}</td><td style='color:{color};font-weight:bold'>{label}</td>"
            f"<td>{w * WIN_S}&ndash;{(w + 1) * WIN_S} 秒<br><small>第 {w + 1} 窗，共 {n_win} 窗</small></td>"
            f"<td>{player(part)}</td><td>{whole_cell}</td><td class='cap'>{cap_cell(sid)}</td><td><small>{html.escape(str(sid))}</small></td></tr>")


HEAD = ("<tr><th>名次</th><th>相似度</th><th>人標的等級</th><th>最像的片段</th>"
        "<th>聽：那一段</th><th>聽：整段</th><th>模型寫的 caption</th><th>音檔編號</th></tr>")


def who_found(qid):
    """Ranks of the relevant clips under this score and under the other stored scores of the same model."""
    cols = {"這個分數": S[qid]}
    cols.update({label: v[qid] for label, v in OTHER.items() if qid in v})
    rank_of = {}
    for label, v in cols.items():
        o = np.argsort(-v)
        r = np.empty(len(clip_ids), dtype=int)
        r[o] = np.arange(1, len(clip_ids) + 1)
        rank_of[label] = r
    rel = sorted(((g, s_) for s_, g in qrels[qid].items() if g >= 1 and s_ in pos), key=lambda t: rank_of["這個分數"][pos[t[1]]])
    nd = {"這個分數": per[qid], **{label: ND[label][qid] for label in OTHER if qid in ND[label]}}
    out = ["<h3>相關的音檔，各個分數把它排第幾名</h3><table><tr><th>音檔</th><th>等級</th>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"]
    for g, s_ in rel:
        cells = "".join(f"<td style='background:{'#DCFCE7' if rank_of[c][pos[s_]] <= 10 else '#fff'}'>{rank_of[c][pos[s_]]}</td>" for c in cols)
        out.append(f"<tr><td><small>{html.escape(str(s_))}</small></td><td>{g}</td>{cells}</tr>")
    out.append("<tr><th colspan='2'>這題的 nDCG@10</th>" + "".join(f"<th>{nd[c]:.3f}</th>" for c in cols) + "</tr></table>"
               "<p><small>綠底 = 排進前 10 名。「這個分數」是本頁用來排序的分數；其他欄是同一題的其他分數，用來看是誰找得到。</small></p>")
    return "".join(out)


blocks, summary = [], []
for k, (group, qid) in enumerate(chosen, 1):
    r = train[train.query_id == qid].iloc[0]
    tags = [t for t, hit in (("指名電影、遊戲、歌曲（關鍵字）", is_media[qid]), ("有連結", is_link[qid])) if hit]
    top = np.argsort(-S[qid])
    ranks = np.empty(len(clip_ids), dtype=int)
    ranks[top] = np.arange(1, len(clip_ids) + 1)
    rel = sorted((int(ranks[pos[s_]]), pos[s_]) for s_, g in qrels[qid].items() if g >= 1 and s_ in pos)
    missed = [(rk, c) for rk, c in rel if rk > args.top]
    rw = rewrites.get(qid, rewrites.get(str(qid), []))
    rw = rw if isinstance(rw, list) else [str(rw)]
    n_rel = len(rel)
    why = f"<p style='background:#FFF7ED;padding:8px 12px;border-left:4px solid #D9480F'><b>為什麼挑這題：</b>{TYPES[group][0]}</p>" if group in TYPES else ""
    blocks.append(
        f"<h2 id='q{k}'>個案 {k} &middot; {html.escape(group)} &middot; nDCG@10 = {per[qid]:.3f}</h2>{why}"
        f"<p><b>標題：</b>{html.escape(str(r.title))}</p><p><b>貼文：</b>{html.escape(str(r.query))}</p>"
        f"<p><b>7B 短描述：</b></p><ul>{''.join(f'<li>{html.escape(str(x))}</li>' for x in rw)}</ul>"
        f"<p><b>標籤：</b>{'、'.join(tags) or '無'} &nbsp;|&nbsp; <b>人評為相關的音檔：</b>{n_rel} 個"
        f"（2 分 {sum(g == 2 for g in qrels[qid].values())} 個，1 分 {sum(g == 1 for g in qrels[qid].values())} 個）；"
        f"排進前 {args.top} 名的有 {n_rel - len(missed)} 個；全部相關音檔的名次：{'、'.join(str(rk) for rk, _ in rel)}</p>"
        + who_found(qid) + charts(qid, top) +
        f"<h3>這個分數排出的前 {args.top} 名</h3><table>{HEAD}{''.join(row(i + 1, c, qid) for i, c in enumerate(top[:args.top]))}</table>"
        + (f"<h3>沒排進前 {args.top} 名的相關音檔</h3><table>{HEAD}{''.join(row(rk, c, qid) for rk, c in missed)}</table>" if missed else
           f"<p><i>相關的音檔全部都在前 {args.top} 名裡。</i></p>"))
    summary.append(f"<tr><td><a href='#q{k}'>個案 {k}</a></td><td style='text-align:left'>{html.escape(group)}</td><td>{per[qid]:.3f}</td><td>{n_rel}</td>"
                   f"<td>{n_rel - len(missed)}</td><td>{'、'.join(tags) or '&mdash;'}</td></tr>")
    print(f"case {k}: {group}, nDCG@10 {per[qid]:.3f}, relevant clips {n_rel}, in top {args.top}: {n_rel - len(missed)}", flush=True)

if args.plan == "types":
    how = ("依失敗類型自動挑題，每一類 %d 題，同一題不重複。各類的挑法寫在每個個案上方的橘色框裡。類型是程式照數字分的，只是候選；"
           "真正的原因要聽過才知道。" % n)
else:
    how = (f"挑法（只從至少有 {args.min_relevant} 個相關音檔的題目裡挑，共 {len(order)} 題）：分數最高的 {n} 題；最接近「大於 0 的題目的中位數」（{mid_value:.3f}）的 {n} 題；從 0 分的題目裡隨機抽 {n} 題（亂數種子 {args.seed}）。")
page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Task 1 個案研究：{args.tag}，{args.mode}</title>
<style>body{{font-family:Arial,'Microsoft JhengHei',sans-serif;max-width:1250px;margin:24px auto;padding:0 16px;line-height:1.5}}
table{{border-collapse:collapse;width:100%;margin:8px 0 28px}}td,th{{border:1px solid #D1D5DB;padding:5px 8px;text-align:center;vertical-align:middle}}
th{{background:#1F3864;color:#fff}}h2{{margin-top:44px;border-top:3px solid #1F3864;padding-top:14px}}audio{{width:210px;height:32px}}
td.cap{{text-align:left;font-size:12px;max-width:330px}}</style></head><body>
<h1>Task 1 個案研究</h1>
<p>用來排序的分數：<b>{args.tag}</b>，題目文字 = <b>{args.mode}</b>（rewrite = 只用 7B 短描述），單獨使用，沒有排序器。只有訓練題。
這個分數在 {len(per)} 題訓練題上的平均 nDCG@10：<b>{values.mean():.4f}</b>；其中 {len(all_zeros)} 題是 0 分。</p>
<p>{how}</p>
<p>相似度 = 文字向量和音檔最像一窗的餘弦相似度（短描述每一句各取最像的一窗，再平均）。「沒人評過」= 這個音檔對這一題沒有人標過；算分時當 0，
但聽起來可能其實符合。<b>播放器沒有長度（0:00）代表網頁是在 zip 裡直接打開的，請先解壓縮。</b></p>
<table><tr><th>個案</th><th>類型</th><th>nDCG@10</th><th>相關音檔數</th><th>其中進前 {args.top} 名</th><th>標籤</th></tr>{''.join(summary)}</table>
{''.join(blocks)}</body></html>"""
(OUT / "index.html").write_text(page, encoding="utf-8")
(OUT / "cases.json").write_text(json.dumps([dict(case=i + 1, group=g, query_id=str(q), ndcg=round(float(per[q]), 4)) for i, (g, q) in enumerate(chosen)],
                                            indent=1, ensure_ascii=False), encoding="utf-8")
size = sum(f.stat().st_size for f in (OUT / "audio").iterdir()) / 1e6
print(f"page written: {OUT / 'index.html'}; {len(chosen)} cases, {len(list((OUT / 'audio').iterdir()))} audio files, {size:.0f} MB", flush=True)
