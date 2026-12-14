# Shop Sales Audit

Finds out, from a shop counter recording, whether a lost sale was **really out of stock**
or the **shopkeeper was not interested** (said "nahi hai" while the item was in stock).

```
Recording (mic / file)
  → Phase 1: speech-to-text (Whisper) + who is speaking (pyannote) → SHOPKEEPER / CUSTOMER transcript
  → Phase 2: Claude splits it into customer visits, finds products + what shopkeeper said
  → Product matched in database → stock checked → verdict
```

## Files

| File | What it does |
|---|---|
| `app.py` | Demo web UI: record with mic or upload, see transcript + verdicts |
| `phase1_transcribe.py` | Recordings → transcripts (batch, for many/long recordings) |
| `phase2_stock_check.py` | Transcripts → customer visits → stock check → `phase2_results.csv` |
| `make_demo_db.py` | Creates a sample database `shop.db` for testing |
| `requirements.txt` | Python packages |
| `.env.example` | The keys/settings you need |

## Setup

1. Install **Python 3.10+** and **ffmpeg**
   - Windows: `winget install ffmpeg`  ·  Ubuntu: `sudo apt install ffmpeg`  ·  Mac: `brew install ffmpeg`
2. Install packages:
   ```
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your keys:
   - `ANTHROPIC_API_KEY` — from console.anthropic.com (required, paid per use)
   - `HF_TOKEN` — free from huggingface.co (optional, needed for separating speakers).
     Accept the terms on these model pages first:
     `pyannote/speaker-diarization-3.1`, `pyannote/segmentation-3.0`,
     `pyannote/wespeaker-voxceleb-resnet34-LM`

   (Or set them as environment variables instead.)
4. Create the demo database:
   ```
   python make_demo_db.py
   ```

## Run the demo UI

```
python app.py
```
Open http://127.0.0.1:7860 → record with mic or upload → **Analyse recording**.
No mic? Click **Load sample text** → **Analyse this text**.

On Google Colab (free GPU): change the last line of `app.py` to `demo.launch(share=True)`
to get a public link.

## Batch mode (many recordings)

```
# Phase 1: recordings folder → transcripts/
python phase1_transcribe.py ./recordings --shopkeeper-sample shopkeeper.wav --language hi
#   two mics (left = shopkeeper lapel mic, right = counter mic):
python phase1_transcribe.py ./recordings --two-mic --language hi

# Phase 2: transcripts/ → phase2_results.csv
python phase2_stock_check.py --db shop.db --store STORE01
```

## Verdicts

Decided per product (not per visit), with stock added up over all matching variants and
compared with the quantity the customer asked for:

| Shopkeeper said | Stock in DB | Verdict |
|---|---|---|
| Not available | Enough for what was asked | **SELLER_NOT_INTERESTED** |
| Offered other item | Enough for what was asked | ALTERNATIVE_OFFERED_BUT_ITEM_IN_STOCK |
| Not available | Some, but less than asked | NOT_ENOUGH_STOCK |
| Not available | 0 | GENUINE_OUT_OF_STOCK |
| Available, not bought | In stock | LOST_OTHER_REASON (price / customer) |
| Available | 0 | SELLER_WRONG_INFO |
| Unclear answer, or product not in catalogue | — | NEEDS_REVIEW |
| Customer bought it | — | SALE_DONE |

Every result has a `reason` column: one sentence with the shopkeeper's words, the time they
said it, and the stock numbers behind the verdict.

## Accuracy settings

- `CLAUDE_MODEL` (default `claude-opus-5-5`): set `claude-sonnet-5-5` to halve the cost,
  with somewhat lower accuracy on messy Hinglish.
- The catalogue (names, aliases, units) is sent to Claude with each transcript so products
  are matched by id. Good aliases (local names like "arhar", "chawal") help most.
- Catalogues over 1500 products are not sent; those are fuzzy-matched instead
  (`MAX_CATALOGUE_IN_PROMPT` in `phase2_stock_check.py`).

## Connecting your real database

Edit the functions in the DATABASE section of `phase2_stock_check.py`:
- `load_catalogue()` — returns product id + searchable name (add aliases customers use)
- `product_details()` — name / brand / variant / aliases / unit / price per product
- `get_stock()` — returns stock for a product in a store. Best: stock **at the time of the
  recording** (from a stock history table), not today's stock.

For MySQL/Postgres, change the `sqlite3.connect(...)` line and these queries.

## Tips

- Use a good mic close to the counter; a lapel mic on the shopkeeper + counter mic is best.
- Record a 30–60 sec voice sample of only the shopkeeper on the same mic.
- No GPU? Use `--whisper-model large-v3-turbo`, or run on Google Colab / Kaggle (free GPU).
- Label ~100 customer visits by hand to measure accuracy, then improve the prompt.
- Put up a notice in the shop that audio is being recorded (privacy / DPDP Act).
