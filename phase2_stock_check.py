"""
Phase 2: Was it really out of stock, or was the seller not interested?

Reads the transcripts made in phase 1 (transcripts/*.txt). Each transcript is a shop
counter recording: 1 SHOPKEEPER + many customers. For each transcript:
  1. Claude splits it into separate customer interactions and, for every product asked,
     extracts what the shopkeeper said (with the exact line + timestamp), how much the
     customer wanted, whether it was bought, and which catalogue product(s) it is.
     The shop's catalogue is sent with the transcript so products are matched by id.
  2. Products Claude could not match by id are fuzzy-matched (Claude picks if unsure).
  3. Stock is checked in the database: summed over all matching variants, and compared
     with the quantity the customer asked for.
  4. Rules decide the verdict:

     bought                                              -> SALE_DONE
     product not found in catalogue / answer unclear     -> NEEDS_REVIEW
     said NOT available (or pushed another item) + enough stock -> SELLER_NOT_INTERESTED
                                                        (or ALTERNATIVE_OFFERED_BUT_ITEM_IN_STOCK)
     said NOT available + some stock, less than asked    -> NOT_ENOUGH_STOCK
     said NOT available + no stock                       -> GENUINE_OUT_OF_STOCK
     said available     + no stock                       -> SELLER_WRONG_INFO
     said available, not bought                          -> LOST_OTHER_REASON (price / customer)

  Every result carries a one-line "reason" that explains the verdict in plain words.

Usage:
    python phase2_stock_check.py --db shop.db --store STORE01
    python phase2_stock_check.py --db shop.db --store STORE01 --transcripts transcripts --out phase2_results.csv

Edit the functions in the "DATABASE" section to match your own tables.
Env: CLAUDE_MODEL (default claude-opus-5-5; e.g. claude-sonnet-5-5 is cheaper, a bit less accurate)
"""

try:  # load keys from a .env file if present
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


import argparse
import csv
import json
import os
import sqlite3
import sys
from pathlib import Path

from rapidfuzz import fuzz, process

CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
# catalogues bigger than this are not put in the prompt; products are then fuzzy-matched instead
MAX_CATALOGUE_IN_PROMPT = 1500
MIN_MATCH_CONFIDENCE = 0.6     # below this a match is dropped -> NEEDS_REVIEW
UNITS = ["kg", "g", "L", "ml", "pc", "dozen"]

# ======================================================================
# 1. LLM: understand the conversation
# ======================================================================

EXTRACT_PROMPT = """You are auditing an auto-transcribed recording from a shop counter in India. \
For every product a customer asked for, we need to know exactly what the shopkeeper told them \
about availability, so it can be checked against the shop's stock records. A shopkeeper who \
says "nahi hai" while the item is on the shelf is losing sales, so precision matters: report \
what was actually said, never what probably happened.

About the transcript:
- Lines look like "[hh:mm:ss] SPEAKER: text". There is one shopkeeper (SHOPKEEPER) and customers \
who come and go (CUSTOMER_xx). Labels can be wrong: one customer may get two labels, two people \
may share one, or every line may be labelled SPEAKER when voices were not separated - then work \
out who is speaking from what they say.
- Speech is Hindi, English or Hinglish, with transcription errors in product names and numbers \
("sam sung" = Samsung, "ek sau das" = 110). Fix obvious transcription errors, nothing more.

{catalogue_block}
What to extract:
1. Split the recording into interactions. One interaction = one customer, or a group shopping \
together, dealing with the shopkeeper. Use greetings and goodbyes, topic changes, time gaps and \
new labels. Skip small talk, the shopkeeper's phone calls and anything not about buying. An \
interaction cut off at the start or end of the recording still counts.
2. In each interaction, list every product the customer asked about - one entry per product. \
Two sizes or two brands of the same thing are two entries.
3. seller_response - what the shopkeeper said about THIS product's availability:
   - SAID_AVAILABLE: confirmed it is there, quoted its price, showed it, started packing it, or sold it.
   - SAID_NOT_AVAILABLE: said it is not there or finished ("nahi hai", "khatam ho gaya", \
"stock me nahi", "abhi nahi hai, kal aayega") without pushing another product.
   - OFFERED_ALTERNATIVE: said it is not there, or avoided the question, and pushed a different \
product or brand instead ("woh nahi hai, ye le lo").
   - NO_CLEAR_ANSWER: the shopkeeper never answered about this product, or the answer is unclear.
   Judge only by the shopkeeper's words, not by what happened afterwards.
4. seller_evidence: the shopkeeper's exact words that show the seller_response, copied from the \
transcript (the deciding line first if there are several). evidence_time: the timestamp of that \
line exactly as written in the transcript (hh:mm:ss), or null if there is no such line.
5. seller_checked: true only if the shopkeeper clearly checked before answering \
("ek minute dekhta hoon", "godown me dekha").
6. quantity and quantity_unit: how much the customer wanted. Convert spoken amounts: \
"do kilo" = 2 kg, "aadha kilo" = 0.5 kg, "paav"/"pao" = 0.25 kg, "dhai sau gram" = 250 g, \
"ek litre" = 1 L, "ek darjan" = 1 dozen, "do packet" = 2 pc. null for both when no amount was said.
7. bought: true if the customer clearly bought this product, false if they clearly did not, \
null if the recording does not show it.
8. catalogue_ids: {catalogue_rule}
9. summary (per interaction): one plain English sentence - what the customer wanted and what happened.

If there are no buying interactions, return an empty interactions list.

<transcript>
{transcript}
</transcript>"""

CATALOGUE_BLOCK = """This shop's product catalogue (id | brand | name | variant | other names customers use | unit):
<catalogue>
{rows}
</catalogue>
"""

RULE_WITH_CATALOGUE = ("the id of every catalogue product that fits what the customer asked for. "
                       "If they named a specific variant (size, colour, storage), give only that one. "
                       "If they did not (e.g. \"S24\" when the catalogue has 128GB and 256GB), give every "
                       "variant that fits - the stock check adds them up. Empty list if nothing fits. "
                       "A different brand or model is NOT a match, even if it is similar.")
RULE_NO_CATALOGUE = "always an empty list (no catalogue was given)."

PICK_PROMPT = """A customer at a shop asked for: "{asked}" (cleaned up: "{name}", brand: {brand}, variant: {variant}).

Which of these catalogue products fit what they asked for? If they named a variant, pick only \
that one; if they did not, pick every variant that fits. Pick none if no candidate is the same \
product - a different brand or model is not a match, even if it is similar.
Give product_ids (empty if none) and your confidence (0 to 1) that the pick is right.

Candidates:
{candidates}"""


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


PRODUCT_SCHEMA = {
    "type": "object",
    "properties": {
        "asked_as": {"type": "string"},
        "product_name": {"type": "string"},
        "brand": _nullable({"type": "string"}),
        "variant": _nullable({"type": "string"}),
        "quantity": _nullable({"type": "number"}),
        "quantity_unit": _nullable({"type": "string", "enum": UNITS}),
        "seller_response": {"type": "string", "enum": ["SAID_AVAILABLE", "SAID_NOT_AVAILABLE",
                                                       "OFFERED_ALTERNATIVE", "NO_CLEAR_ANSWER"]},
        "seller_checked": {"type": "boolean"},
        "seller_evidence": {"type": "string"},
        "evidence_time": _nullable({"type": "string"}),
        "bought": _nullable({"type": "boolean"}),
        "catalogue_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["asked_as", "product_name", "brand", "variant", "quantity", "quantity_unit",
                 "seller_response", "seller_checked", "seller_evidence", "evidence_time",
                 "bought", "catalogue_ids"],
    "additionalProperties": False,
}

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "interactions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_time": {"type": "string"},
                    "end_time": {"type": "string"},
                    "customer_labels": {"type": "array", "items": {"type": "string"}},
                    "products": {"type": "array", "items": PRODUCT_SCHEMA},
                    "sale_outcome": {"type": "string",
                                     "enum": ["SALE_DONE", "NO_SALE", "CALLBACK_LATER", "UNCLEAR"]},
                    "no_sale_reason_said": {"type": "string",
                                            "enum": ["price", "out_of_stock", "customer_will_think",
                                                     "bought_elsewhere", "none", "other"]},
                    "summary": {"type": "string"},
                },
                "required": ["start_time", "end_time", "customer_labels", "products",
                             "sale_outcome", "no_sale_reason_said", "summary"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["interactions"],
    "additionalProperties": False,
}

PICK_SCHEMA = {
    "type": "object",
    "properties": {
        "product_ids": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": ["product_ids", "confidence"],
    "additionalProperties": False,
}

_client = None


def ask_claude(prompt, schema, max_tokens=16000, effort="high"):
    """One Claude call whose answer is guaranteed to be JSON matching `schema`."""
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()
    resp = _client.beta.messages.create(
        model=CLAUDE_MODEL, max_tokens=max_tokens,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        # if the model declines, the API retries on a fallback model in the same call
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude declined to analyse this transcript.")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("Claude's answer was cut off (max_tokens too small).")
    # the reply can start with a 'thinking' block; only text blocks hold the answer
    return json.loads("".join(b.text for b in resp.content if b.type == "text"))


def understand_call(transcript, products=None):
    """products: {id: details} from product_details(); sent to Claude when small enough."""
    if products and len(products) <= MAX_CATALOGUE_IN_PROMPT:
        rows = "\n".join(f"{pid} | {p['brand']} | {p['name']} | {p['variant']} | {p['aliases']} | {p['unit']}"
                         for pid, p in products.items())
        block, rule = CATALOGUE_BLOCK.format(rows=rows), RULE_WITH_CATALOGUE
    else:
        block, rule = "", RULE_NO_CATALOGUE
    return ask_claude(EXTRACT_PROMPT.format(catalogue_block=block, catalogue_rule=rule,
                                            transcript=transcript), EXTRACT_SCHEMA)


# ======================================================================
# 2. DATABASE  — change these functions to match your tables
# ======================================================================

def load_catalogue(conn):
    """Return list of (product_id, searchable_text). Include aliases / local names if you have them."""
    rows = conn.execute(
        "SELECT product_id, name, brand, variant, COALESCE(aliases, '') FROM products"
    ).fetchall()
    return [(str(pid), f"{brand} {name} {variant} {aliases}".strip())
            for pid, name, brand, variant, aliases in rows]


def product_details(conn):
    """{product_id: {brand, name, variant, aliases, unit, price, display}}.
    unit / price are optional columns; brand "Loose" (unbranded goods) is left out of display names."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(products)")}
    unit = "unit" if "unit" in cols else "NULL"
    price = "price" if "price" in cols else "NULL"
    aliases = "aliases" if "aliases" in cols else "NULL"
    out = {}
    for pid, brand, name, variant, al, u, pr in conn.execute(
            f"SELECT product_id, brand, name, variant, {aliases}, {unit}, {price} FROM products"):
        shown_brand = None if str(brand).lower() == "loose" else brand
        out[str(pid)] = {
            "brand": brand or "", "name": name or "", "variant": variant or "", "aliases": al or "",
            "unit": norm_unit(u) or "", "price": float(pr) if pr not in (None, "") else None,
            "display": " ".join(x for x in (shown_brand, name, variant) if x),
        }
    return out


def get_stock(conn, product_id, store_id):
    """Return stock quantity for the product in this store.
    Better: use stock AT THE TIME OF THE CALL (from a stock history table), not today's stock."""
    row = conn.execute(
        "SELECT quantity FROM stock WHERE product_id = ? AND store_id = ?",
        (product_id, store_id),
    ).fetchone()
    return row[0] if row else 0


# ======================================================================
# 3. Match spoken product -> catalogue product(s)
# ======================================================================

def match_product(product, catalogue, use_llm=True, auto_accept=88, min_score=55):
    """Fallback when Claude gave no catalogue ids. Returns ([product_id, ...], confidence, method)."""
    query = " ".join(x for x in [product.get("brand"), product.get("product_name"),
                                 product.get("variant")] if x)
    choices = {pid: text for pid, text in catalogue}
    top = process.extract(query, choices, scorer=fuzz.token_set_ratio, limit=5)
    # top = [(text, score, pid), ...]
    if not top or top[0][1] < min_score:
        return [], 0.0, None
    best_text, best_score, best_pid = top[0]
    clear_winner = len(top) == 1 or best_score - top[1][1] >= 8
    if best_score >= auto_accept and clear_winner:
        return [best_pid], best_score / 100, "fuzzy"
    if not use_llm:
        return [best_pid], best_score / 100 * 0.8, "fuzzy"
    cands = "\n".join(f"- id={pid}: {text}" for text, _, pid in top)
    pick = ask_claude(PICK_PROMPT.format(
        asked=product.get("asked_as"), name=product.get("product_name"),
        brand=product.get("brand"), variant=product.get("variant"), candidates=cands),
        PICK_SCHEMA, max_tokens=4000, effort="low")
    ids = [str(p) for p in pick.get("product_ids") or [] if str(p) in choices]
    return ids, (float(pick.get("confidence", 0.5)) if ids else 0.0), "ai-pick"


# ======================================================================
# 4. Quantities: convert what the customer asked into the product's unit
# ======================================================================

def norm_unit(u):
    u = str(u or "").strip().lower()
    return {"kg": "kg", "kgs": "kg", "kilo": "kg", "g": "g", "gm": "g", "gram": "g",
            "l": "L", "ltr": "L", "litre": "L", "liter": "L", "ml": "ml",
            "pc": "pc", "pcs": "pc", "piece": "pc", "packet": "pc", "dozen": "dozen"}.get(u, u)


_FACTOR = {("g", "kg"): 0.001, ("kg", "g"): 1000, ("ml", "L"): 0.001, ("L", "ml"): 1000,
           ("dozen", "pc"): 12, ("pc", "dozen"): 1 / 12}


def needed_in_unit(qty, qty_unit, product_unit):
    """Customer's quantity in the product's stock unit, or None if unknown / not comparable."""
    if qty is None:
        return None
    qu, pu = norm_unit(qty_unit), norm_unit(product_unit)
    if not qu or not pu or qu == pu:
        return float(qty)          # no unit said = counted in the product's own unit
    f = _FACTOR.get((qu, pu))
    return float(qty) * f if f else None


def fmt_qty(q, unit):
    if q is None:
        return ""
    return f"{float(q):g} {unit}".strip()


# ======================================================================
# 5. Rules + plain-language reason
# ======================================================================

def decide(seller_response, stock, needed, bought):
    """stock: total in stock over matched variants (None = product not matched)."""
    if bought:
        return "SALE_DONE"
    if stock is None:
        return "NEEDS_REVIEW"
    has = stock > 0
    enough = has if needed is None else stock >= needed
    if seller_response in ("SAID_NOT_AVAILABLE", "OFFERED_ALTERNATIVE"):
        if enough:
            return ("SELLER_NOT_INTERESTED" if seller_response == "SAID_NOT_AVAILABLE"
                    else "ALTERNATIVE_OFFERED_BUT_ITEM_IN_STOCK")
        return "NOT_ENOUGH_STOCK" if has else "GENUINE_OUT_OF_STOCK"
    if seller_response == "SAID_AVAILABLE":
        return "LOST_OTHER_REASON" if has else "SELLER_WRONG_INFO"
    return "NEEDS_REVIEW"  # NO_CLEAR_ANSWER


NO_SALE_REASON_TEXT = {"price": " - the customer found it too expensive",
                       "customer_will_think": " - the customer wanted to think about it",
                       "bought_elsewhere": " - the customer bought it elsewhere"}


def explain(r):
    """One sentence that says why the verdict was given, using the numbers behind it."""
    v, name, unit = r["verdict"], r["product"], r["unit"]
    st, need = fmt_qty(r["stock"], unit), fmt_qty(r["qty_needed"], unit)
    said = f"“{r['evidence']}”" if r["evidence"] else "it was not available"
    at = f" at {r['evidence_time']}" if r["evidence_time"] else ""
    if v == "SALE_DONE":
        text = f"Sold{' ' + need if need else ''} {name or r['asked_as']}."
    elif v == "NEEDS_REVIEW":
        text = (f"“{r['asked_as']}” could not be matched to a catalogue product - check by hand."
                if not r["product_ids"] else
                f"The shopkeeper's answer about {name} was not clear - listen to the recording.")
    elif v == "SELLER_NOT_INTERESTED":
        text = f"Shopkeeper said {said}{at}, but the stock record shows {st} of {name}"
        text += f" - enough for the {need} asked." if need else "."
    elif v == "ALTERNATIVE_OFFERED_BUT_ITEM_IN_STOCK":
        text = f"Shopkeeper pushed another product{at} ({said}), but the stock record shows {st} of {name}."
    elif v == "NOT_ENOUGH_STOCK":
        text = (f"Customer wanted {need}, but only {st} of {name} is in stock. The shopkeeper said it "
                f"was not available - the {st} could have been offered.")
    elif v == "GENUINE_OUT_OF_STOCK":
        text = f"{name} is out of stock (0 {unit}). The shopkeeper was right.".replace(" ( ", " (")
    elif v == "SELLER_WRONG_INFO":
        text = f"Shopkeeper said it was available{at}, but the stock record shows 0 of {name}."
    else:  # LOST_OTHER_REASON
        text = (f"{st} of {name} in stock and the shopkeeper offered it; the customer did not buy"
                f"{NO_SALE_REASON_TEXT.get(r['no_sale_reason'], '')}.")
    if v in ("SELLER_NOT_INTERESTED", "ALTERNATIVE_OFFERED_BUT_ITEM_IN_STOCK") and r["seller_checked"]:
        text += " The shopkeeper did check first - the stock record may be wrong, so check the shelf."
    if r["product_ids"] and r["match_conf"] < 0.8 and v != "NEEDS_REVIEW":
        text += f" Product match is uncertain ({r['match_conf']:.0%})."
    return text


def assess(info, conn, catalogue, products, store, use_llm=True):
    """Turn Claude's extraction into one checked result per product asked."""
    results = []
    for n, it in enumerate(info.get("interactions") or [], 1):
        prods = it.get("products") or []
        for prod in prods or [{}]:
            ids = [str(i) for i in prod.get("catalogue_ids") or [] if str(i) in products]
            conf, method = (0.95, "catalogue") if ids else (0.0, None)
            if not ids and prod.get("product_name"):
                ids, conf, method = match_product(prod, catalogue, use_llm=use_llm)
                ids = [i for i in ids if i in products]
            if conf < MIN_MATCH_CONFIDENCE:
                ids = []

            details = [products[i] for i in ids]
            stocks = {i: get_stock(conn, i, store) for i in ids}
            stock = sum(stocks.values()) if ids else None
            unit = details[0]["unit"] if details else ""
            if len(details) == 1:
                product = details[0]["display"]
            elif details:
                product = f"{details[0]['name']} ({len(details)} variants)"
            else:
                product = ""
            # price: cheapest variant that is in stock, else the first one
            priced = [products[i]["price"] for i in ids if products[i]["price"] and stocks[i] > 0] or \
                     [products[i]["price"] for i in ids if products[i]["price"]]
            price = min(priced) if priced else None
            needed = needed_in_unit(prod.get("quantity"), prod.get("quantity_unit"), unit)

            bought = prod.get("bought")
            if bought is None and it.get("sale_outcome") == "SALE_DONE" and len(prods) == 1:
                bought = True  # one product and the visit ended in a sale
            verdict = decide(prod.get("seller_response"), stock, needed, bought)

            r = {
                "visit": n,
                "start_time": it.get("start_time"), "end_time": it.get("end_time"),
                "customers": ",".join(it.get("customer_labels") or []),
                "summary": it.get("summary"),
                "asked_as": prod.get("asked_as"),
                "qty_asked": fmt_qty(prod.get("quantity"), prod.get("quantity_unit") or ""),
                "product_ids": ids, "product": product,
                "short": details[0]["name"] if details else "",
                "unit": unit, "price": price,
                "match_conf": round(conf, 2), "match_method": method,
                "stock": stock, "qty_needed": needed,
                "value": price * (needed or 1) if price else None,
                "seller_response": prod.get("seller_response"),
                "seller_checked": bool(prod.get("seller_checked")),
                "evidence": prod.get("seller_evidence") or "",
                "evidence_time": prod.get("evidence_time"),
                "bought": bought, "sale_outcome": it.get("sale_outcome"),
                "no_sale_reason": it.get("no_sale_reason_said"),
                "verdict": verdict,
            }
            r["reason"] = explain(r)
            results.append(r)
    return results


def analyse(transcript, conn, store, use_llm=True):
    """Full phase 2 for one transcript: extraction + matching + stock check + verdicts."""
    catalogue = load_catalogue(conn)
    products = product_details(conn)
    info = understand_call(transcript, products)
    return assess(info, conn, catalogue, products, store, use_llm=use_llm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True, help="SQLite database file")
    p.add_argument("--store", required=True, help="store id the calls belong to")
    p.add_argument("--transcripts", default="transcripts")
    p.add_argument("--out", default="phase2_results.csv")
    p.add_argument("--no-llm-match", action="store_true", help="fuzzy match only for unmatched products")
    args = p.parse_args()

    conn = sqlite3.connect(args.db)
    files = sorted(Path(args.transcripts).glob("*.txt"))
    if not files:
        sys.exit(f"No transcripts in {args.transcripts}/ — run phase 1 first.")

    fields = ["recording", "interaction", "time", "customers", "summary", "asked_as", "qty_asked",
              "matched_product_ids", "matched_product", "match_confidence", "match_method",
              "stock_qty", "unit", "seller_response", "seller_checked", "seller_evidence",
              "evidence_time", "bought", "sale_outcome", "verdict", "reason"]

    with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i, f in enumerate(files, 1):
            print(f"[{i}/{len(files)}] {f.name}")
            try:
                results = analyse(f.read_text(encoding="utf-8"), conn, args.store,
                                  use_llm=not args.no_llm_match)
            except Exception as e:
                w.writerow({"recording": f.stem, "verdict": "NEEDS_REVIEW", "reason": f"error: {e}"})
                continue
            if not results:
                print("    no buying conversations found")
            for r in results:
                w.writerow({
                    "recording": f.stem, "interaction": r["visit"],
                    "time": f"{r['start_time']}-{r['end_time']}", "customers": r["customers"],
                    "summary": r["summary"], "asked_as": r["asked_as"], "qty_asked": r["qty_asked"],
                    "matched_product_ids": ",".join(r["product_ids"]), "matched_product": r["product"],
                    "match_confidence": r["match_conf"], "match_method": r["match_method"],
                    "stock_qty": r["stock"], "unit": r["unit"],
                    "seller_response": r["seller_response"], "seller_checked": r["seller_checked"],
                    "seller_evidence": r["evidence"], "evidence_time": r["evidence_time"],
                    "bought": r["bought"], "sale_outcome": r["sale_outcome"],
                    "verdict": r["verdict"], "reason": r["reason"],
                })
                print(f"    #{r['visit']} {r['start_time']} {r['asked_as']} -> "
                      f"{r['product'] or 'not found'} | stock={r['stock']} | {r['verdict']}")
            fh.flush()
    print(f"\nDone. Results in {args.out}")


if __name__ == "__main__":
    main()
