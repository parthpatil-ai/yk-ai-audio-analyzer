"""
Demo UI for the shop audit project.

Record with the mic (or upload a recording) -> transcript with SHOPKEEPER / CUSTOMER
-> customer visits -> stock check -> verdict.

Run:
    pip install gradio pandas
    python app.py            # opens http://127.0.0.1:7860

Needs in the same folder: phase1_transcribe.py, phase2_stock_check.py, shop.db
Env vars:
    ANTHROPIC_API_KEY   required (phase 2)
    HF_TOKEN            optional: without it there is no speaker separation
    SHOP_DB             default shop.db
    STORE_ID            default STORE01
    SHOP_NAME           default Kiran Store (header greeting)
"""

try:  # load keys from a .env file if present
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


import html
import os
import re
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import pandas as pd

import phase1_transcribe as p1
import phase2_stock_check as p2

DB = os.environ.get("SHOP_DB", "shop.db")
STORE = os.environ.get("STORE_ID", "STORE01")
SHOP_NAME = os.environ.get("SHOP_NAME", "Kiran Store")  # shown in the header greeting
LOW_STOCK = 2  # at or below this count a product is shown as "Low"

# verdict -> (short label, status kind, icon, meaning)
# status kinds map to the colours in CSS: critical / serious / warning / good / neutral
VERDICTS = {
    "SELLER_NOT_INTERESTED": ("Seller not interested", "critical", "✕",
                              "Said not available, but it WAS in stock"),
    "SELLER_WRONG_INFO": ("Wrong stock info", "critical", "✕",
                          "Said available, but stock is 0"),
    "ALTERNATIVE_OFFERED_BUT_ITEM_IN_STOCK": ("Pushed alternative", "serious", "!",
                                              "Pushed another item though the asked item was in stock"),
    "LOST_OTHER_REASON": ("Lost - other reason", "warning", "!",
                          "Available, customer did not buy (price / thinking)"),
    "NOT_ENOUGH_STOCK": ("Not enough stock", "warning", "!",
                         "Some stock, but less than the customer wanted - seller could have offered it"),
    "GENUINE_OUT_OF_STOCK": ("Genuinely out of stock", "neutral", "○",
                             "Really out of stock - not the seller's fault"),
    "NEEDS_REVIEW": ("Needs review", "neutral", "?",
                     "Product not in the catalogue, or the shopkeeper's answer was unclear - check by hand"),
    "SALE_DONE": ("Sale done", "good", "✓", "Sale completed"),
}
FLAGGED = ("SELLER_NOT_INTERESTED", "SELLER_WRONG_INFO", "ALTERNATIVE_OFFERED_BUT_ITEM_IN_STOCK")

DEFAULT_WHISPER = "large-v3-turbo"


def _preload_models():
    """Load the speech + speaker models in the background as soon as the app starts,
    so the first 'Analyse recording' click doesn't wait ~20 s for loading."""
    try:
        p1.preload(DEFAULT_WHISPER)
        print("Models ready.")
    except Exception as e:  # not fatal: they will load on first use instead
        print(f"Model preload skipped: {e}")


# ---------------------------------------------------------------- phase 1

def transcribe_audio(audio_path, shop_sample, language, model_size):
    # p1.whisper() loads the chosen model and reloads it if the size changes
    lang = None if language == "auto" else language
    args = SimpleNamespace(whisper_model=model_size, language=lang,
                           max_speakers=6, match_threshold=0.5)

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        p1.ffmpeg("-i", audio_path, "-ac", "1", "-ar", "16000", str(wav))

        if os.environ.get("HF_TOKEN"):
            shop_print = None
            if shop_sample:
                sw = Path(tmp) / "sample.wav"
                p1.ffmpeg("-i", shop_sample, "-ac", "1", "-ar", "16000", str(sw))
                shop_print = p1.voice_print(sw)
            lines = p1.label_chunk_one_mic(wav, 1, args, shop_print)
        else:
            # no speaker separation: the LLM will work out who is who from the content
            lines = p1.transcribe(wav, model_size, lang)
            for l in lines:
                l["speaker"] = "SPEAKER"
    return p1.fmt(lines, 0)


# ---------------------------------------------------------------- phase 2

def optional_cols(conn):
    """SQL for products.unit / price / category, or NULL when the database has no such column."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(products)")}
    return tuple(f"p.{c}" if c in cols else "NULL" for c in ("unit", "price", "category"))


def analyse_transcript(transcript):
    """Returns a DataFrame with one row per product asked (empty if nothing found).
    All the logic (extraction, matching, stock check, verdict, reason) lives in phase 2."""
    conn = sqlite3.connect(DB)
    try:
        results = p2.analyse(transcript, conn, STORE)
    finally:
        conn.close()
    rows = []
    for r in results:
        rows.append({
            "Visit": r["visit"],
            "Time": f"{r['start_time']} - {r['end_time']}",
            "Customer asked": r["asked_as"],
            "Qty asked": r["qty_asked"],
            "Matched product": r["product"] or "not found",
            "Product": r["short"],
            "Match": r["match_conf"] if r["product_ids"] else None,
            "Stock": r["stock"],
            "Unit": r["unit"],
            "Price": r["price"],
            "Value": r["value"],
            "Shopkeeper said": r["evidence"],
            "Said at": r["evidence_time"],
            "Verdict": r["verdict"],
            "Why": r["reason"],
            "Summary": r["summary"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- HTML rendering

def esc(v):
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else html.escape(str(v))


def status_html(msg, kind="info"):
    if not msg:
        return ""
    icon = {"info": '<span class="spinner"></span>', "error": "✕", "ok": "✓", "hint": "i"}[kind]
    return f'<div class="status status-{kind}"><span class="status-icon">{icon}</span>{esc(msg)}</div>'


def pill(verdict):
    label, kind, icon, meaning = VERDICTS.get(verdict, (verdict, "neutral", "?", ""))
    return (f'<span class="pill pill-{kind}" title="{esc(meaning)}">'
            f'<span class="pill-icon">{icon}</span>{esc(label)}</span>')


def tile(label, value, kind, icon, note=""):
    note = f'<div class="tile-note">{esc(note)}</div>' if note else ""
    return (f'<div class="tile tile-{kind}"><div class="tile-label">'
            f'<span class="tile-icon">{icon}</span>{esc(label)}</div>'
            f'<div class="tile-value">{value:,}</div>{note}</div>')


# ---------------------------------------------------------------- story view (results)

# the seller could have sold these: item was in stock but the seller said no / pushed something else
TURNED_AWAY = ("SELLER_NOT_INTERESTED", "ALTERNATIVE_OFFERED_BUT_ITEM_IN_STOCK")
KIND_ORDER = ["critical", "serious", "warning", "neutral", "good"]
LINE_RE = re.compile(r"^\s*\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*([^:\]]{1,40}):\s*(.*)$")
PUNCT_RE = re.compile(r"[\"'“”‘’.,!?;:()\[\]…\-–—|/]+")


def kind_of(verdict):
    return VERDICTS.get(verdict, ("", "neutral"))[1]


def secs(t):
    try:
        parts = [int(x) for x in str(t).strip().split(":")]
    except ValueError:
        return None
    total = 0
    for p in parts:
        total = total * 60 + p
    return total


def clock(s):
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def words(s):
    return PUNCT_RE.sub(" ", str(s or "").lower()).split()


def parse_transcript(text):
    """'[00:00:05] SHOPKEEPER: nahi hai' lines -> list of {t, speaker, text}."""
    lines = []
    for raw in (text or "").splitlines():
        m = LINE_RE.match(raw)
        if m:
            lines.append({"t": secs(m[1]), "speaker": m[2].strip(), "text": m[3].strip()})
        elif raw.strip():
            if lines:
                lines[-1]["text"] += " " + raw.strip()
            else:
                lines.append({"t": None, "speaker": "", "text": raw.strip()})
    return lines


def is_seller(speaker):
    return "SHOP" in speaker.upper() or "SELLER" in speaker.upper()


def row_window(r):
    start, _, end = str(r["Time"]).partition(" - ")
    return secs(start), secs(end)


def evidence_line(lines, r):
    """Index of the transcript line that holds the shopkeeper's answer for this row, or None."""
    said_at = secs(r.get("Said at")) if r.get("Said at") else None
    if said_at is not None:  # Claude gave the timestamp of the shopkeeper's line: use it
        exact = [i for i, l in enumerate(lines) if l["t"] == said_at]
        if exact:
            return next((i for i in exact if is_seller(lines[i]["speaker"])), exact[0])
    start, end = row_window(r)
    in_window = [i for i, l in enumerate(lines)
                 if start is None or end is None or l["t"] is None or start - 2 <= l["t"] <= end + 2]
    ev = set(words(r["Shopkeeper said"]))
    best, best_score = None, 0.0
    for i in in_window:
        lw = words(lines[i]["text"])
        if not lw or not ev:
            continue
        score = sum(w in ev for w in lw) / len(lw) + (0.2 if is_seller(lines[i]["speaker"]) else 0)
        if score > best_score:
            best, best_score = i, score
    if best is not None and best_score >= 0.6:
        return best
    sellers = [i for i in in_window if is_seller(lines[i]["speaker"])]
    return sellers[-1] if sellers and start is not None else None


def qty_text(r):
    q = r["Stock"]
    if q is None or pd.isna(q):
        return ""
    unit = r.get("Unit") or ""
    return f"{float(q):g} {unit}".strip()


def value_text(r):
    v = r.get("Value")
    return "" if v is None or pd.isna(v) else rupees(v)


def fact_text(r):
    """One line: what the database says about this item."""
    v = r["Verdict"]
    label = VERDICTS.get(v, (v,))[0]
    if r["Matched product"] == "not found":
        return f"{label}: “{r['Customer asked']}” is not in the catalogue - check by hand"
    bits = [f"{label}", f"stock record: {qty_text(r)} of {r['Matched product']}"]
    if r.get("Qty asked"):
        bits.append(f"asked {r['Qty asked']}")
    if v in TURNED_AWAY + ("LOST_OTHER_REASON", "SALE_DONE") and value_text(r):
        bits.append(value_text(r))
    return " · ".join(bits)


def short_name(r):
    name = r.get("Product") or (r["Matched product"] if r["Matched product"] != "not found" else None)
    name = str(name or r["Customer asked"] or "?")
    return name if len(name) <= 22 else name[:21] + "…"


def story_header_html(df, transcript):
    """Headline + one-line explanation + timeline strip. Goes above the conversation."""
    if df is None or df.empty:
        return ""
    lines = parse_transcript(transcript)
    times = [l["t"] for l in lines if l["t"] is not None]
    visits, items = df["Visit"].nunique(), len(df)
    c = Counter(df["Verdict"])
    turned = sum(c[v] for v in TURNED_AWAY)
    flagged = sum(c[v] for v in FLAGGED)
    sold = c["SALE_DONE"]

    who = f"{visits} customer{'s' if visits != 1 else ''}"
    if turned:
        title = f"{who}, {turned} sale{'s' if turned != 1 else ''} turned away by the seller"
    elif flagged:
        title = f"{who}, {flagged} wrong stock answer{'s' if flagged != 1 else ''}"
    elif sold:
        title = f"{who}, {sold} sale{'s' if sold != 1 else ''} done, no seller mistakes"
    else:
        title = f"{who}, no seller mistakes found"

    first = next((r for _, r in df.iterrows() if r["Verdict"] in FLAGGED), None)
    if first is not None:
        sub = esc(first["Why"])
        if flagged > 1:
            sub += f" <b>{flagged - 1} more</b> below."
    elif c["NOT_ENOUGH_STOCK"]:
        sub = esc(next(r["Why"] for _, r in df.iterrows() if r["Verdict"] == "NOT_ENOUGH_STOCK"))
    elif c["GENUINE_OUT_OF_STOCK"]:
        sub = "Every item the shopkeeper said was unavailable was really out of stock."
    else:
        sub = "Nothing the shopkeeper said contradicts the stock records."
    review = c["NEEDS_REVIEW"]
    if review:
        sub += f" {review} item{'s' if review != 1 else ''} need{'s' if review == 1 else ''} a manual check."

    span = f" · {clock(min(times))}–{clock(max(times))}" if times else ""
    meta = f"TRANSCRIPT{span} · {visits} VISIT{'S' if visits != 1 else ''} · {items} ITEM{'S' if items != 1 else ''} · {STORE}"

    # timeline: one tag per item, placed by the time the customer asked
    starts = [row_window(r)[0] for _, r in df.iterrows()]
    known = [s for s in starts + times if s is not None]
    lo, hi = (min(known), max(known)) if known else (0, 0)
    tags = []
    for n, ((_, r), s) in enumerate(zip(df.iterrows(), starts)):
        pos = 2 + 80 * ((s - lo) / (hi - lo)) if s is not None and hi > lo else 2 + 80 * n / max(1, items - 1)
        label, kind, icon, _ = VERDICTS.get(r["Verdict"], ("", "neutral", "?", ""))
        when = clock(s) if s is not None else ""
        tags.append(f'<div class="tl-tag tl-{"top" if n % 2 == 0 else "bottom"} tag-{kind}" '
                    f'style="left:{pos:.1f}%" title="{esc(label)}">'
                    f'<span class="tag-icon">{icon}</span>{esc(short_name(r))}'
                    f'<span class="tl-when">{esc(when)}</span></div>'
                    f'<div class="tl-dot dot-{kind}" style="left:{pos:.1f}%"></div>')
    return (f'<div class="story-head"><div class="story-meta">{esc(meta)}</div>'
            f'<h2 class="story-title">{esc(title)}</h2><p class="story-sub">{sub}</p></div>'
            f'<div class="timeline"><div class="tl-line"></div>{"".join(tags)}</div>')


def conversation_html(df, lines):
    notes = {}
    for _, r in df.iterrows():
        i = evidence_line(lines, r)
        if i is not None:
            notes.setdefault(i, []).append(r)
    out = []
    for i, l in enumerate(lines):
        side = "right" if is_seller(l["speaker"]) else "left"
        rows = notes.get(i, [])
        kinds = [kind_of(r["Verdict"]) for r in rows]
        worst = min(kinds, key=KIND_ORDER.index) if kinds else ""
        note_html = "".join(
            f'<div class="msg-note note-{kind_of(r["Verdict"])}">'
            f'<span class="tag-icon">{VERDICTS.get(r["Verdict"], ("", "", "?"))[2]}</span>'
            f'{esc(fact_text(r))}</div>' for r in rows)
        who = l["speaker"].replace("_", " ") if l["speaker"] else ""
        when = clock(l["t"]) if l["t"] is not None else ""
        out.append(f'<div class="msg msg-{side}"><span class="msg-time">{esc(when)}</span>'
                   f'<div class="bubble{" bubble-" + worst if worst else ""}">'
                   f'<div class="msg-who">{esc(who)}</div>{esc(l["text"])}{note_html}</div></div>')
    return "".join(out)


def verdict_panel_html(df):
    c = Counter(kind_of(v) for v in df["Verdict"])
    turned = df[df["Verdict"].isin(TURNED_AWAY)]
    value = turned["Value"].dropna().sum() if "Value" in df else 0
    priced = turned["Value"].notna().all() if len(turned) else True
    amount = rupees(value) if priced or value else "-"
    seg = "".join(f'<div class="vbar-{k}" style="flex:{c[k]}"></div>' for k in KIND_ORDER if c[k])
    legend_names = {"critical": "seller at fault", "serious": "pushed other", "warning": "lost / not enough",
                    "neutral": "out / review", "good": "sold"}
    legend = "".join(f"<span>{c[k]} {legend_names[k]}</span>" for k in KIND_ORDER if c[k])
    cards = []
    # most serious first, then in the order they happened
    ordered = sorted(df.iterrows(), key=lambda x: (KIND_ORDER.index(kind_of(x[1]["Verdict"])), x[0]))
    for _, r in ordered:
        label, kind, icon, meaning = VERDICTS.get(r["Verdict"], (r["Verdict"], "neutral", "?", ""))
        product = r["Matched product"] if r["Matched product"] != "not found" else f"“{r['Customer asked']}”"
        val = value_text(r) if r["Verdict"] in TURNED_AWAY + ("LOST_OTHER_REASON", "SALE_DONE") else ""
        facts = [f"<b>{esc(product)}</b>"]
        if qty_text(r):
            facts.append(f"{esc(qty_text(r))} in stock")
        if r.get("Qty asked"):
            facts.append(f"asked {esc(r['Qty asked'])}")
        if val:
            facts.append(esc(val))
        when = clock(secs(r["Said at"])) if r.get("Said at") and secs(r["Said at"]) is not None else ""
        cards.append(
            f'<div class="vcard"><div class="vcard-icon icon-{kind}">{icon}</div><div>'
            f'<div class="vcard-title">{esc(label)}'
            f'{f" <span class=vcard-when>{esc(when)}</span>" if when else ""}</div>'
            f'<div class="vcard-text">{" · ".join(facts)}</div>'
            f'<div class="vcard-why">{esc(r["Why"]) or esc(meaning)}</div>'
            f'<div class="vcard-asked">Customer asked: “{esc(r["Customer asked"])}”</div></div></div>')
    return (f'<div class="vpanel"><div class="vpanel-label">Sales the seller turned away</div>'
            f'<div class="vpanel-value">{amount}</div>'
            f'<div class="vbar">{seg}</div><div class="vlegend">{legend}</div></div>'
            + "".join(cards))


def kpis_html(df, transcript=""):
    return story_header_html(df, transcript)


def results_html(df, transcript=""):
    if df is None or df.empty:
        return details_table_html(df)
    lines = parse_transcript(transcript)
    convo = (conversation_html(df, lines) if lines else
             '<div class="muted">No transcript lines to show.</div>')
    return (f'<div class="story"><div class="story-main"><h3 class="story-h">What was said</h3>{convo}</div>'
            f'<aside class="story-side"><h3 class="story-h">Verdict</h3>{verdict_panel_html(df)}</aside></div>'
            f'<details class="more"><summary>All details (table)</summary>{details_table_html(df)}</details>')


def details_table_html(df):
    if df is None:
        return ('<div class="empty"><div class="empty-icon">' + MIC_ICON + '</div>'
                '<div class="empty-title">No analysis yet</div>'
                '<div class="empty-text">Record or upload a counter conversation and click '
                '<b>Analyse recording</b>, or load the sample text to try it out.</div></div>')
    if df.empty:
        return ('<div class="empty"><div class="empty-icon">' + CHAT_ICON + '</div>'
                '<div class="empty-title">No buying conversation found</div>'
                '<div class="empty-text">The recording did not contain a customer asking for a '
                'product. Try a longer recording.</div></div>')
    rows = []
    for _, r in df.iterrows():
        stock_cell = (f'<span class="num">{esc(qty_text(r))}</span>' if qty_text(r)
                      else '<span class="muted">-</span>')
        value_cell = (f'<span class="num">{esc(value_text(r))}</span>' if value_text(r)
                      else '<span class="muted">-</span>')
        found = r["Matched product"] != "not found"
        product = esc(r["Matched product"]) if found else '<span class="muted">not found</span>'
        m = r.get("Match")
        match_cell = (f"<div class='time'>match {float(m):.0%}</div>"
                      if m is not None and not pd.isna(m) else "")
        rows.append(
            f"<tr><td><div class='visit'>#{esc(r['Visit'])}</div>"
            f"<div class='time'>{esc(r['Time'])}</div></td>"
            f"<td>{esc(r['Customer asked'])}"
            f"{'<div class=time>' + esc(r['Qty asked']) + '</div>' if r.get('Qty asked') else ''}</td>"
            f"<td>{product}{match_cell}</td>"
            f"<td class='right'>{stock_cell}</td>"
            f"<td class='right'>{value_cell}</td>"
            f"<td class='quote'>{esc(r['Shopkeeper said'])}</td>"
            f"<td>{pill(r['Verdict'])}<div class='summary'>{esc(r['Why'])}</div></td></tr>")
    return ("<div class='table-wrap'><table class='nice'><thead><tr>"
            "<th>Visit</th><th>Customer asked</th><th>Matched product</th>"
            "<th class='right'>Stock</th><th class='right'>Value</th><th>Shopkeeper said</th><th>Verdict</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def csv_file(df):
    if df is None or df.empty:
        return gr.update(visible=False)
    path = Path(tempfile.gettempdir()) / f"shop_audit_{datetime.now():%Y%m%d_%H%M%S}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows Hindi
    return gr.update(value=str(path), visible=True)


def rupees(amount):
    """160 -> '₹160', 74999 -> '₹74,999', 125000 -> '₹1,25,000' (Indian grouping)."""
    paise = round(float(amount) * 100)
    whole, frac = divmod(paise, 100)
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        s = ",".join([head] + groups + [tail])
    return f"₹{s}" + (f".{frac:02d}" if frac else "")


def stock_view():
    """Stock tab: summary cards, a restock list, then one 'shelf' card per category."""
    conn = sqlite3.connect(DB)
    unit, price, category = optional_cols(conn)
    df = pd.read_sql_query(
        f"SELECT p.product_id AS id, p.brand, p.name, p.variant, "
        f"{unit} AS unit, {price} AS price, {category} AS category, "
        f"COALESCE(s.quantity, 0) AS qty FROM products p "
        f"LEFT JOIN stock s ON s.product_id = p.product_id AND s.store_id = ? "
        f"ORDER BY p.product_id", conn, params=(STORE,))
    conn.close()
    df["category"] = df["category"].fillna("").astype(str).str.strip().replace("", "Other")
    df["unit"] = df["unit"].fillna("").astype(str).str.strip()

    out = int((df["qty"] <= 0).sum())
    low = int(((df["qty"] > 0) & (df["qty"] <= LOW_STOCK)).sum())
    ok = len(df) - out - low
    tiles = '<div class="tiles">' + "".join([
        tile("Products · सामान", len(df), "neutral", "▤", f"on {df['category'].nunique()} shelves"),
        # count products, not units: kg, litres and pieces can't be added together
        tile("In stock · उपलब्ध", ok, "good", "✓", f"more than {LOW_STOCK} left"),
        tile("Running low · कम", low, "warning", "!", f"{LOW_STOCK} or fewer left"),
        tile("Out of stock · ख़त्म", out, "critical", "✕", "order these first"),
    ]) + "</div>"

    # same name twice (e.g. two Galaxy S24 variants): add the variant so the chips can be told apart
    dup = df["name"].duplicated(keep=False)
    df["label"] = df["name"].where(~dup, df["name"] + " " + df["variant"].fillna("").astype(str)).str.strip()
    need = df[df["qty"] <= LOW_STOCK].sort_values("qty")
    restock = ""
    if len(need):
        chips = "".join(
            f'<span class="restock-chip {"chip-out" if r["qty"] <= 0 else "chip-low"}">'
            f'{esc(r["label"])} · {"out" if r["qty"] <= 0 else esc(qty_label(r["qty"], r["unit"]))}</span>'
            for _, r in need.iterrows())
        restock = (f'<div class="restock"><div class="restock-title">Maal mangwao · Restock list</div>'
                   f'<div class="restock-chips">{chips}</div></div>')

    shelves = []
    for cat, items in df.groupby("category", sort=False):
        top = max(float(items["qty"].max()), 1.0)
        n_out = int((items["qty"] <= 0).sum())
        rows = []
        for _, r in items.iterrows():
            q = float(r["qty"])
            state = "out" if q <= 0 else "low" if q <= LOW_STOCK else "ok"
            brand = "" if str(r["brand"]).lower() == "loose" else (r["brand"] or "")
            meta = " · ".join(x for x in (brand, r["variant"]) if x and str(x) != "nan")
            price_txt = ""
            if r["price"] is not None and not pd.isna(r["price"]):
                price_txt = rupees(r["price"]) + (f" / {r['unit']}" if r["unit"] else "")
            q_txt = {"out": "Out · ख़त्म", "low": f"{qty_label(q, r['unit'])} · low"}.get(
                state, qty_label(q, r["unit"]))
            width = 0 if q <= 0 else max(4, round(100 * q / top))
            rows.append(
                f'<div class="shelf-item"><div class="shelf-row">'
                f'<span class="shelf-name">{esc(r["name"])}</span>'
                f'<span class="shelf-qty q-{state}">{esc(q_txt)}</span></div>'
                f'<div class="shelf-row shelf-meta"><span>{esc(meta)}</span><span>{esc(price_txt)}</span></div>'
                f'<div class="meter meter-{state}"><div class="meter-fill" style="width:{width}%"></div></div>'
                f'</div>')
        badge = f'<span class="shelf-badge">{n_out} out</span>' if n_out else ""
        shelves.append(f'<div class="shelf"><div class="shelf-head"><span class="shelf-title">{esc(cat)}</span>'
                       f'<span class="shelf-count">{len(items)} item{"s" if len(items) != 1 else ""} {badge}</span></div>{"".join(rows)}</div>')
    note = (f'<div class="shelf-note">Bar = stock left, compared with the fullest item on the same shelf. '
            f'Low = {LOW_STOCK} or fewer.</div>')
    return tiles + restock + note + '<div class="shelf-grid">' + "".join(shelves) + "</div>"


def qty_label(q, unit):
    q = float(q)
    num = f"{q:g}"
    return f"{num} {unit}".strip()


def pill_raw(label, kind, icon):
    return f'<span class="pill pill-{kind}"><span class="pill-icon">{icon}</span>{esc(label)}</span>'


def verdict_guide_html():
    rows = "".join(f"<tr><td>{pill(v)}</td><td>{esc(m)}</td></tr>"
                   for v, (_, _, _, m) in VERDICTS.items())
    return ("<div class='table-wrap'><table class='nice'><thead><tr><th>Verdict</th>"
            "<th>What it means</th></tr></thead><tbody>" + rows + "</tbody></table></div>")


# ---------------------------------------------------------------- actions

def run_all(audio, shop_sample, language, model_size):
    """Outputs: transcript, status, kpis, results, csv download"""
    if not audio:
        yield "", status_html("Record or upload audio first.", "hint"), "", results_html(None), gr.update(visible=False)
        return
    yield ("", status_html("Transcribing and identifying speakers…"),
           "", results_html(None), gr.update(visible=False))
    try:
        transcript = transcribe_audio(audio, shop_sample, language, model_size)
    except Exception as e:
        yield "", status_html(f"Transcription failed: {e}", "error"), "", results_html(None), gr.update(visible=False)
        return
    if not transcript.strip():
        yield "", status_html("No speech was heard in the recording.", "hint"), "", results_html(None), gr.update(visible=False)
        return
    yield (transcript, status_html("Understanding the conversation and checking stock…"),
           "", results_html(None), gr.update(visible=False))
    yield (transcript, *analyse_outputs(transcript))


def analyse_outputs(transcript):
    """Outputs: status, kpis, results, csv download"""
    if not transcript or not transcript.strip():
        return status_html("Nothing to analyse - the transcript is empty.", "hint"), "", results_html(None), gr.update(visible=False)
    try:
        df = analyse_transcript(transcript)
    except Exception as e:
        return status_html(f"Analysis failed: {e}", "error"), "", results_html(None), gr.update(visible=False)
    if df.empty:
        return status_html("Done - no buying conversation found.", "ok"), "", results_html(df), gr.update(visible=False)
    flagged = sum(df["Verdict"].isin(FLAGGED))
    msg = (f"Done - {len(df)} item(s) checked, {flagged} flagged for the seller."
           if flagged else f"Done - {len(df)} item(s) checked, nothing flagged.")
    return status_html(msg, "ok"), kpis_html(df, transcript), results_html(df, transcript), csv_file(df)


def analyse_text(transcript):
    yield status_html("Understanding the conversation and checking stock…"), "", results_html(None), gr.update(visible=False)
    yield analyse_outputs(transcript)


# ---------------------------------------------------------------- UI

SAMPLE = """[00:00:05] CUSTOMER_1A: bhaiya Samsung S24 hai kya 128 wala
[00:00:08] SHOPKEEPER: nahi hai abhi
[00:00:10] CUSTOMER_1A: achha theek hai
[00:02:30] CUSTOMER_1B: Philips ka air fryer dikhao
[00:02:35] SHOPKEEPER: haan hai, 8999 ka hai
[00:02:50] CUSTOMER_1B: thoda mehenga hai, sochke batata hoon
[00:04:10] CUSTOMER_1C: Redmi Note 13 Pro milega?
[00:04:13] SHOPKEEPER: ek minute dekhta hoon... nahi, khatam ho gaya, Thursday tak aayega"""

THEME = gr.themes.Soft(
    primary_hue="green",
    secondary_hue="orange",
    neutral_hue="stone",
    radius_size="lg",
).set(
    # "Kiran Store Fresh": warm cream ground, white cards, deep green + saffron
    body_background_fill="#FBF7EF",
    body_text_color="#1F2A1F",
    body_text_color_subdued="#5B6457",
    background_fill_primary="#FFFFFF",
    background_fill_secondary="#F6F1E6",
    block_background_fill="#FFFFFF",
    block_border_color="#E8E0CF",
    border_color_primary="#E8E0CF",
    block_radius="20px",
    block_shadow="none",
    input_background_fill="#FFFFFF",
    color_accent="#1F6F43",
    color_accent_soft="#DDEFE3",
    button_primary_background_fill="#C2410C",
    button_primary_background_fill_hover="#9A3412",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#FFFFFF",
    button_secondary_background_fill_hover="#EEF6F0",
    button_secondary_border_color="#1F6F43",
    button_secondary_text_color="#1F6F43",
)

# fonts are set here (not in the theme) - Mukta covers both Latin and Hindi (Devanagari)
HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Mukta:wght@400;500;600;700;800&display=swap" '
        'rel="stylesheet">'
        # the cream theme is a light design: always open in light mode, even if the PC is set to dark
        '<script>(function(){var u=new URL(window.location.href);'
        'if(u.searchParams.get("__theme")!=="light"){u.searchParams.set("__theme","light");'
        'window.location.replace(u.href);}})();</script>')

CSS = """
:root, .gradio-container { --font: 'Mukta', 'Nirmala UI', 'Noto Sans Devanagari', system-ui, sans-serif !important; }
.gradio-container { max-width: 1320px !important; margin: 0 auto !important; }
footer { display: none !important; }

/* palette + status colours (status is always shown with an icon + label, never colour alone) */
:root { --green:#1F6F43; --green-deep:#14502F; --green-soft:#DDEFE3; --saffron:#C2410C;
  --saffron-soft:#FDEBD3; --red-soft:#FDE4E1; --amber-soft:#FEF0C7; --line:#E8E0CF;
  --good:#1F6F43; --warning:#E8891C; --serious:#C2410C; --critical:#B42318; --neutral:#6B7280; }

/* ---------- header ---------- */
.hero { display:flex; flex-wrap:wrap; align-items:center; gap:16px 18px; padding: 8px 2px 4px; }
.logo { width:56px; height:56px; flex:none; border-radius:18px; display:grid; place-items:center; background: var(--green); }
.hero-text { flex: 1 1 360px; min-width: 0; }
.hero h1 { margin:0 !important; font-size:32px !important; font-weight:800 !important; line-height:1.1 !important;
  color: var(--body-text-color) !important; }
.hero-sub { margin-top:4px; font-size:16px; color: var(--body-text-color-subdued); }
.hero-desc { margin: 10px 0 0 !important; font-size:15.5px; color: var(--body-text-color-subdued) !important; max-width: 820px; }
.hero-desc b { color: var(--body-text-color); }
.chips { display:flex; flex-wrap:wrap; gap:8px; }
.chip { display:inline-flex; align-items:center; gap:7px; font-size:13.5px; padding:6px 12px; border-radius:999px;
  color: var(--body-text-color); background: var(--block-background-fill); border:1px solid var(--border-color-primary); }
.chip b { font-weight:700; }
.chip-dot { width:8px; height:8px; border-radius:50%; background: var(--good); }
.chip.off .chip-dot { background: #A8A29E; }

/* ---------- section headings ---------- */
.step { display:flex; align-items:center; gap:10px; margin: 2px 0 6px; }
.step-num { width:30px; height:30px; border-radius:10px; display:grid; place-items:center; font-weight:800;
  font-size:15px; color:#fff; background: var(--green); }
.step-title { font-weight:800; font-size:19px; color: var(--body-text-color); }
.step-sub { font-size:14.5px; color: var(--body-text-color-subdued); margin: -2px 0 8px 40px; }

/* ---------- status line ---------- */
.status { display:flex; align-items:center; gap:10px; padding:12px 16px; border-radius:14px; font-size:15px;
  color: var(--body-text-color); border:1px solid var(--border-color-primary); background: var(--block-background-fill); }
.status-icon { width:22px; height:22px; flex:none; border-radius:50%; display:grid; place-items:center;
  font-size:12px; font-weight:800; color:#fff; }
.status-ok    { background: rgba(31,111,67,.07); }  .status-ok .status-icon { background: var(--good); }
.status-error { background: rgba(180,35,24,.07); }  .status-error .status-icon { background: var(--critical); }
.status-hint .status-icon { background: var(--neutral); }
.spinner { width:18px; height:18px; border-radius:50%; border:2.5px solid rgba(31,111,67,.25);
  border-top-color: var(--green); animation: spin .8s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }

/* ---------- stat cards ---------- */
.tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:14px; margin: 4px 0 16px; }
.tile { padding:20px 22px; border-radius:22px; border:1px solid var(--border-color-primary); background: var(--block-background-fill); }
.tile-good { background: var(--green-soft); border-color: transparent; }
.tile-warning { background: var(--amber-soft); border-color: transparent; }
.tile-serious, .tile-critical { background: var(--red-soft); border-color: transparent; }
.tile-label { display:flex; align-items:center; gap:8px; font-size:15px; font-weight:700; color: var(--body-text-color); }
.tile-icon { width:20px; height:20px; border-radius:7px; display:grid; place-items:center; font-size:11px;
  font-weight:800; color:#fff; background: var(--neutral); }
.tile-good .tile-icon { background: var(--good); } .tile-warning .tile-icon { background: var(--warning); color:#1F2A1F; }
.tile-serious .tile-icon { background: var(--serious); } .tile-critical .tile-icon { background: var(--critical); }
.tile-value { font-size:44px; font-weight:800; line-height:1.1; margin-top:6px; color: var(--body-text-color);
  font-variant-numeric: tabular-nums; }
.tile-good .tile-value { color: var(--green-deep); } .tile-critical .tile-value { color: var(--critical); }
.tile-note { font-size:14px; color: var(--body-text-color-subdued); }

/* ---------- verdict pills ---------- */
.pill { display:inline-flex; align-items:center; gap:6px; padding:4px 11px 4px 5px; border-radius:999px;
  font-size:13px; font-weight:700; white-space:nowrap; color: var(--body-text-color);
  background: rgba(107,114,128,.12); border:1px solid rgba(107,114,128,.28); }
.pill-icon { width:18px; height:18px; border-radius:50%; display:grid; place-items:center; font-size:10px;
  font-weight:800; color:#fff; background: var(--neutral); }
.pill-good     { background: rgba(31,111,67,.10);  border-color: rgba(31,111,67,.35); }
.pill-good .pill-icon { background: var(--good); }
.pill-warning  { background: rgba(232,137,28,.13); border-color: rgba(232,137,28,.45); }
.pill-warning .pill-icon { background: var(--warning); color:#1F2A1F; }
.pill-serious  { background: rgba(194,65,12,.10); border-color: rgba(194,65,12,.40); }
.pill-serious .pill-icon { background: var(--serious); }
.pill-critical { background: rgba(180,35,24,.09);  border-color: rgba(180,35,24,.38); }
.pill-critical .pill-icon { background: var(--critical); }

/* ---------- tables ---------- */
.table-wrap { overflow-x:auto; border-radius:20px; border:1px solid var(--border-color-primary);
  background: var(--block-background-fill); }
table.nice { width:100%; border-collapse:collapse; font-size:15px; margin:0 !important; border:none !important; }
table.nice th, table.nice td { border:none !important; }
table.nice th { text-align:left; font-size:13px; font-weight:700; letter-spacing:.03em;
  color: var(--body-text-color-subdued); padding:12px 16px; background: var(--background-fill-secondary);
  border-bottom:1px solid var(--border-color-primary) !important; }
table.nice td { padding:12px 16px; vertical-align:top; color: var(--body-text-color);
  border-bottom:1px solid var(--border-color-primary) !important; }
table.nice tr:last-child td { border-bottom:none !important; }
table.nice tbody tr:hover td { background: rgba(31,111,67,.04); }
table.nice .right { text-align:right; }
.num { font-variant-numeric: tabular-nums; font-weight:700; }
.muted { color: var(--body-text-color-subdued); }
.mono { font-family: ui-monospace, Consolas, monospace; font-size:12.5px; }
.visit { font-weight:700; }
.time { font-size:12.5px; color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; white-space:nowrap; }
.quote { font-style:italic; color: var(--body-text-color-subdued) !important; max-width:280px; }
.summary { font-size:13px; color: var(--body-text-color-subdued); margin-top:6px; max-width:320px; line-height:1.4; }

/* ---------- empty state ---------- */
.empty { text-align:center; padding:40px 20px; border-radius:22px; border:2px dashed var(--border-color-primary);
  background: var(--block-background-fill); }
.empty-icon { width:52px; height:52px; margin:0 auto; border-radius:16px; display:grid; place-items:center;
  background: var(--green-soft); color: var(--green); }
.empty-title { font-weight:800; font-size:18px; margin-top:10px; color: var(--body-text-color); }
.empty-text { font-size:15px; color: var(--body-text-color-subdued); margin-top:4px; }

/* ---------- stock tab: shelves ---------- */
.restock { padding:16px 20px; border-radius:20px; background: var(--saffron-soft); margin-bottom:14px; }
.restock-title { font-weight:800; font-size:16px; color:#7A3F00; }
.restock-chips { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
.restock-chip { padding:4px 12px; border-radius:999px; font-size:14px; font-weight:600; background:#FFFFFF;
  border:1px solid #F3C99B; color:#1F2A1F; }
.restock-chip.chip-out { border-color:#F3B8B0; color: var(--critical); }
.shelf-note { font-size:14px; color: var(--body-text-color-subdued); margin: 0 0 10px 2px; }
.shelf-grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap:16px; }
.shelf { padding:20px; border-radius:22px; border:1px solid var(--border-color-primary); background: var(--block-background-fill);
  display:flex; flex-direction:column; gap:14px; }
.shelf-head { display:flex; justify-content:space-between; align-items:baseline; gap:8px; }
.shelf-title { font-size:19px; font-weight:800; color: var(--body-text-color); }
.shelf-count { font-size:13.5px; color: var(--body-text-color-subdued); white-space:nowrap; }
.shelf-badge { margin-left:6px; padding:1px 8px; border-radius:999px; font-weight:700; background: var(--red-soft); color: var(--critical); }
.shelf-row { display:flex; justify-content:space-between; gap:10px; font-size:15.5px; color: var(--body-text-color); }
.shelf-name { font-weight:600; }
.shelf-meta { font-size:13.5px; color: var(--body-text-color-subdued); margin-top:1px; }
.shelf-qty { font-weight:800; white-space:nowrap; font-variant-numeric: tabular-nums; }
.q-low { color:#A65A00; } .q-out { color: var(--critical); }
.meter { height:8px; border-radius:4px; background:#EFE8DA; margin-top:6px; overflow:hidden; }
.meter-fill { height:100%; border-radius:4px; background: var(--green); }
.meter-low .meter-fill { background: var(--warning); }
.meter-out { background:#F6D8D3; }

/* ---------- story view (audit results) ---------- */
.story-head { margin: 6px 0 4px; }
.story-meta { font: 500 12.5px ui-monospace, Consolas, monospace; letter-spacing:.05em; color: var(--body-text-color-subdued); }
.story-title { margin: 8px 0 0 !important; font-size: 34px !important; font-weight: 800 !important;
  line-height: 1.15 !important; color: var(--body-text-color) !important; }
.story-sub { margin: 8px 0 0 !important; font-size: 17px; line-height: 1.5; max-width: 820px;
  color: var(--body-text-color-subdued) !important; }
.story-sub b { color: var(--body-text-color); }

.timeline { position: relative; height: 104px; margin: 18px 0 8px; padding: 0 12px; border-radius: 20px;
  background: var(--background-fill-secondary); }
.tl-line { position: absolute; left: 16px; right: 16px; top: 51px; height: 2px; background: var(--border-color-primary); }
.tl-dot { position: absolute; top: 46px; width: 12px; height: 12px; margin-left: 10px; border-radius: 50%;
  background: var(--neutral); box-shadow: 0 0 0 3px var(--background-fill-secondary); }
.tl-tag { position: absolute; display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
  padding: 3px 10px 3px 4px; border-radius: 999px; font-size: 13.5px; font-weight: 700;
  color: var(--body-text-color); background: var(--block-background-fill); border: 1px solid var(--border-color-primary); }
.tl-top { top: 12px; } .tl-bottom { top: 68px; }
.tl-when { font: 500 11px ui-monospace, Consolas, monospace; color: var(--body-text-color-subdued); }
.tag-icon { width: 18px; height: 18px; flex: none; border-radius: 50%; display: inline-grid; place-items: center;
  font-size: 10px; font-weight: 800; color: #fff; background: var(--neutral); }

.story { display: flex; flex-wrap: wrap; gap: 28px; align-items: flex-start; margin-top: 10px; }
.story-main { flex: 999 1 520px; min-width: 0; display: flex; flex-direction: column; gap: 12px; }
.story-side { flex: 1 1 340px; display: flex; flex-direction: column; gap: 12px; }
.story-h { margin: 0 0 4px !important; font-size: 20px !important; font-weight: 800 !important; color: var(--body-text-color) !important; }

.msg { display: flex; gap: 12px; align-items: flex-start; }
.msg-right { flex-direction: row-reverse; }
.msg-time { width: 46px; flex: none; padding-top: 12px; font: 500 12px ui-monospace, Consolas, monospace;
  color: var(--body-text-color-subdued); }
.msg-right .msg-time { text-align: right; }
.bubble { max-width: 72%; padding: 11px 16px; font-size: 16px; line-height: 1.45; color: var(--body-text-color);
  border-radius: 18px 18px 18px 4px; background: var(--block-background-fill); border: 1.5px solid var(--border-color-primary); }
.msg-right .bubble { border-radius: 18px 18px 4px 18px; background: rgba(31,111,67,.07); border-color: transparent; }
.msg-who { font-size: 12px; font-weight: 800; letter-spacing: .04em; text-transform: uppercase;
  color: var(--body-text-color-subdued); margin-bottom: 2px; }
.msg-note { display: flex; align-items: flex-start; gap: 8px; margin-top: 8px; padding-top: 8px;
  border-top: 1px dashed var(--border-color-primary); font-size: 14px; font-weight: 700; }
.msg-note .tag-icon { margin-top: 1px; }

.vpanel { padding: 22px 24px; border-radius: 22px; background: var(--saffron-soft); }
.vpanel-label { font-size: 16px; font-weight: 700; color: #8A4B00; }
.vpanel-value { font-size: 50px; font-weight: 800; line-height: 1.1; margin-top: 4px; color: #7A3F00;
  font-variant-numeric: tabular-nums; }
.vbar { display: flex; gap: 2px; height: 10px; border-radius: 5px; overflow: hidden; margin-top: 14px; }
.vlegend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 13px; color: #6B4A20; margin-top: 8px; }
.vcard { display: flex; gap: 14px; align-items: flex-start; padding: 16px 18px; border-radius: 20px;
  border: 1px solid var(--border-color-primary); background: var(--block-background-fill); }
.vcard-icon { width: 36px; height: 36px; flex: none; border-radius: 12px; display: grid; place-items: center;
  font-weight: 800; color: #fff; background: var(--neutral); }
.vcard-title { font-weight: 800; font-size: 16px; color: var(--body-text-color); }
.vcard-text { font-size: 14px; line-height: 1.45; margin-top: 2px; color: var(--body-text-color-subdued); }
.vcard-text b { color: var(--body-text-color); font-weight: 600; }
.vcard-when { margin-left: 6px; font: 500 12px ui-monospace, Consolas, monospace; color: var(--body-text-color-subdued); }
.vcard-why { font-size: 14.5px; line-height: 1.45; margin-top: 6px; color: var(--body-text-color); }
.vcard-asked { font-size: 13px; font-style: italic; margin-top: 4px; color: var(--body-text-color-subdued); }

/* verdict colours for the story view */
.msg .bubble-critical { background: rgba(180,35,24,.06); border-color: rgba(180,35,24,.40); }
.msg .bubble-serious  { background: rgba(194,65,12,.07); border-color: rgba(194,65,12,.42); }
.msg .bubble-warning  { background: rgba(232,137,28,.08); border-color: rgba(232,137,28,.50); }
.msg .bubble-good     { background: rgba(31,111,67,.08);  border-color: rgba(31,111,67,.40); }
.tag-critical { border-color: rgba(180,35,24,.45); } .tag-serious { border-color: rgba(194,65,12,.45); }
.tag-warning { border-color: rgba(232,137,28,.55); } .tag-good { border-color: rgba(31,111,67,.45); }
.tag-critical .tag-icon, .note-critical .tag-icon, .icon-critical, .dot-critical, .vbar-critical { background: var(--critical); }
.tag-serious .tag-icon,  .note-serious .tag-icon,  .icon-serious,  .dot-serious,  .vbar-serious  { background: var(--serious); }
.tag-warning .tag-icon,  .note-warning .tag-icon,  .icon-warning,  .dot-warning,  .vbar-warning  { background: var(--warning); color: #1F2A1F; }
.tag-good .tag-icon,     .note-good .tag-icon,     .icon-good,     .dot-good,     .vbar-good     { background: var(--good); }
.vbar-neutral { background: #A8A29E; }
.note-critical { color: #B42318; } .note-serious { color: #9A3412; } .note-warning { color: #8A5300; }
.note-good { color: #14502F; } .note-neutral { color: var(--body-text-color-subdued); }

.more { margin-top: 18px; }
.more summary { cursor: pointer; font-weight: 700; font-size: 15px; padding: 8px 0; color: var(--green); }

/* ---------- dark mode: keep the warm tints readable ---------- */
.dark .tile-good, .dark .tile-warning, .dark .tile-serious, .dark .tile-critical { background: var(--block-background-fill);
  border-color: var(--border-color-primary); }
.dark .tile-good .tile-value { color: #6EE7A0; } .dark .tile-critical .tile-value { color: #FF8A80; }
.dark .vpanel, .dark .restock { background: rgba(194,65,12,.18); }
.dark .vpanel-label, .dark .vpanel-value, .dark .vlegend, .dark .restock-title { color: #FDBA74; }
.dark .restock-chip { background: transparent; color: var(--body-text-color); }
.dark .meter { background: rgba(255,255,255,.1); } .dark .meter-out { background: rgba(255,120,100,.25); }
.dark .q-low { color: #F5C451; } .dark .q-out, .dark .restock-chip.chip-out { color: #FF8A80; }
.dark .note-critical { color: #FF8A80; } .dark .note-serious { color: #F6A77F; }
.dark .note-warning { color: #F5C451; } .dark .note-good { color: #6EE7A0; }

/* ---------- misc ---------- */
.card { padding: 18px !important; border-radius:22px !important; background: var(--block-background-fill) !important;
  border: 1px solid var(--border-color-primary) !important; }
/* Gradio puts elem_classes on two nested group divs: style only the outer one */
.card > .card { padding: 0 !important; border: 0 !important; border-radius: 0 !important; }
.card .styler { background: var(--block-background-fill) !important; }
#transcript textarea { font-family: ui-monospace, Consolas, "Nirmala UI", monospace; font-size:13.5px; line-height:1.6; }
.download-btn { max-width: 260px; }
.foot { text-align:center; font-size:13.5px; color: var(--body-text-color-subdued); padding: 12px 0 4px; }
"""


STORE_ICON = ('<svg aria-hidden="true" width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#FBF7EF" '
              'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l1.5-5h15L21 9"></path>'
              '<path d="M3 9h18v2a3 3 0 0 1-6 0 3 3 0 0 1-6 0 3 3 0 0 1-6 0z"></path><path d="M5 13v7h14v-7"></path>'
              '<path d="M10 20v-4h4v4"></path></svg>')
MIC_ICON = ('<svg aria-hidden="true" width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2" stroke-linecap="round"><rect x="9" y="3" width="6" height="12" rx="3"></rect>'
            '<path d="M5 11a7 7 0 0 0 14 0M12 18v3"></path></svg>')
CHAT_ICON = ('<svg aria-hidden="true" width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
             'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"></path></svg>')


def header_html():
    """Rebuilt on every page load (gr.HTML gets the function), so the date stays current."""
    hf = bool(os.environ.get("HF_TOKEN"))
    d = datetime.now()
    return f"""
<div class="hero">
  <div class="logo">{STORE_ICON}</div>
  <div class="hero-text">
    <h1>Namaste, {esc(SHOP_NAME)}</h1>
    <div class="hero-sub">नमस्ते · Shop Sales Audit · {d:%A}, {d.day} {d:%B} · {esc(STORE)}</div>
  </div>
  <div class="chips">
    <span class="chip"><span class="chip-dot"></span>Database <b>{esc(Path(DB).name)}</b></span>
    <span class="chip {'' if hf else 'off'}"><span class="chip-dot"></span>Speaker separation <b>{'on' if hf else 'off'}</b></span>
    <span class="chip"><span class="chip-dot"></span>AI analysis <b>Claude</b></span>
  </div>
</div>
<p class="hero-desc">Record a counter conversation: see what each customer asked for, check it against
   live stock, and find out whether a lost sale was <b>really out of stock</b> or the
   <b>seller was not interested</b>.</p>"""


def step(num, title, sub=""):
    s = f'<div class="step-sub">{esc(sub)}</div>' if sub else ""
    return f'<div class="step"><div class="step-num">{num}</div><div class="step-title">{esc(title)}</div></div>{s}'


with gr.Blocks(title="Shop Sales Audit") as demo:
    gr.HTML(header_html)

    with gr.Tabs():
        with gr.Tab("Analyse", id="analyse"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    with gr.Group(elem_classes="card"):
                        gr.HTML(step(1, "Capture the conversation",
                                     "Record at the counter with the mic, or upload a recording."))
                        audio = gr.Audio(sources=["microphone", "upload"], type="filepath",
                                         show_label=False)
                        with gr.Accordion("Settings", open=False):
                            language = gr.Dropdown(["hi", "en", "auto"], value="hi",
                                                   label="Language",
                                                   info="hi = Hindi / Hinglish")
                            model_size = gr.Dropdown(["large-v3-turbo", "large-v3", "medium", "small"],
                                                     value="large-v3-turbo", label="Speech model",
                                                     info="Smaller = faster, less accurate")
                            shop_sample = gr.Audio(sources=["microphone", "upload"], type="filepath",
                                                   label="Shopkeeper voice sample (30-60 sec, optional)")
                        run_btn = gr.Button("Analyse recording", variant="primary", size="lg")

                with gr.Column(scale=6):
                    with gr.Group(elem_classes="card"):
                        gr.HTML(step(2, "Transcript",
                                     "Fix any wrong words, then re-analyse without re-recording."))
                        transcript = gr.Textbox(show_label=False, lines=12, max_lines=20,
                                                placeholder="The transcript appears here after analysis…",
                                                elem_id="transcript")
                        with gr.Row():
                            reanalyse_btn = gr.Button("Analyse this text", variant="secondary")
                            sample_btn = gr.Button("Load sample text", variant="secondary")

            status = gr.HTML()
            gr.HTML(step(3, "Audit results"))
            kpis = gr.HTML()
            results = gr.HTML(results_html(None))
            download = gr.DownloadButton("Download results (CSV)", visible=False,
                                         variant="secondary", size="sm",
                                         elem_classes="download-btn")

            outs = [status, kpis, results, download]
            run_btn.click(run_all, [audio, shop_sample, language, model_size], [transcript, *outs])
            reanalyse_btn.click(analyse_text, transcript, outs)
            sample_btn.click(lambda: SAMPLE, None, transcript)

        with gr.Tab("Stock", id="stock"):
            gr.HTML(step("▤", "Dukaan ki shelf · Stock by category",
                         f"Read live from {Path(DB).name} for store {STORE}."))
            stock = gr.HTML()
            gr.Button("Refresh", variant="secondary", size="sm").click(stock_view, None, stock)
            demo.load(stock_view, None, stock)

        with gr.Tab("Verdict guide", id="guide"):
            gr.HTML(step("?", "How verdicts are decided",
                         "What the shopkeeper said is compared with the stock in the database."))
            gr.HTML(verdict_guide_html())

    gr.HTML('<div class="foot">Recordings are processed on this computer; only the transcript '
            'text is sent to Claude for analysis.</div>')

if __name__ == "__main__":
    import threading
    threading.Thread(target=_preload_models, daemon=True).start()
    demo.launch(theme=THEME, css=CSS, head=HEAD)
