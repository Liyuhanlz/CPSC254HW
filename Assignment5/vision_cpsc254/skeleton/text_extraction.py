#!/usr/bin/env python3
# text_extraction.py
"""
Receipt OCR extraction using Tesseract (pytesseract) with improved heuristics.

Usage:
    python text_extraction.py --zip receipts.zip --out shopping_summary.csv
    python text_extraction.py --folder ./receipts --conf 50 --max-item 150

Only uses pytesseract/Tesseract; tune --conf and --max-item for your data.
"""

import argparse
import os
import re
import csv
import zipfile
from pathlib import Path
from statistics import median
from PIL import Image
import cv2
import numpy as np
import pytesseract

# Tesseract executable path override (if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------- constants & regex ----------
PRICE_RE = re.compile(r'\$?\s*\d{1,3}(?:[.,]\d{1,2})?$')
ANY_NUM_RE = re.compile(r'[\d\.,]+')
PHONE_RE = re.compile(r'(\+?\d[\d\-\s().]{6,}\d)')
LONG_INT_ONLY_RE = re.compile(r'^\d{6,}$')
SURVEY_FOOTERS = ['survey', 'visit', 'www', 'http', 'feedback', 'give us', 'thank you', 'receipt id', 'ref', 'approval', 'terminal', 'tc#', 'trans id', 'merchant', 'card', 'visa', 'mastercard', 'amex', 'transaction']
TOTAL_KEYWORDS = ['total', 'amount due', 'grand total', 'subtotal', 'balance', 'amount']
COMMON_STORES = ['walmart', 'trader', 'trader joe', 'whole foods', 'safeway', 'target', 'cvs', 'walgreens', 'aldi', 'sprouts']

# --- helpers for implementation ---
PRICE_TOKEN_RE = re.compile(r'^[\u00ab\u00bb"\'|~_`\s]*\$?\s*([0-9OoIlS\u00a7]{1,4})[.,:]([0-9Oo]{2})[.,]?(-)?[A-Za-z0\u00a9=*]?$')
OCR_DIGIT_FIX = str.maketrans({'O': '0', 'o': '0', 'I': '1', 'l': '1', 'S': '5', '\u00a7': '5'})
STRICT_PHONE_RE = re.compile(r'(\(?\s*\d{3}\s*\)?\s*[-.\s]\s*\d{3}\s*[-.\s]\s*\d{4})|(\b1[-\s]\d{3}[-\s]\d{3}[-\s]\d{4}\b)')
UPC_TOKEN_RE = re.compile(r'^\d{9,14}[A-Za-z]{0,2}$')
TOTAL_LINE_RE = re.compile(r'\b(sub\s*tota[l1i]?|tota[l1i]|grand\s+total|amount\s+due|balance\s+due)\b', re.I)
NON_ITEM_RE = re.compile(
    r'\b(tax|tend|change|cash|debit|credit|discount|items|sold|due|purchase|payment|eft|savings|saved|'
    r'voided|entry|validation|aid|aac|mgr|manager|open|store|hours|network|appr|code|pay|primary)\b', re.I)
GENERIC_WORDS = ['receipt', 'invoice', 'welcome', 'thank', 'customer', 'copy', 'open', 'hours', 'manager', 'mgr', 'supercenter', 'save money', 'always', 'give us', 'survey']
PREPROCESS_MODES = ['adaptive', 'clahe', 'otsu']

# ---------- filesystem helpers ----------
def extract_zip_to_folder(zip_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(out_dir)
    return out_dir

def list_images(folder):
    exts = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
    files = [str(p) for p in Path(folder).rglob('*') if p.suffix.lower() in exts]
    return sorted(files)

# ---------- image preprocessing ----------
def _estimate_skew(gray, max_angle=10.0, step=0.5):
    """
    Estimate the text skew angle (degrees) with a projection-profile search:
    the correct rotation is the one where text rows line up, which maximizes the sharpness of the row-sum profile.
    """
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (500, max(int(500.0 * h / w), 1)), interpolation=cv2.INTER_AREA)
    binary = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 12)
    sh, sw = binary.shape
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-6, step):
        M = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), float(angle), 1.0)
        rot = cv2.warpAffine(binary, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        prof = rot.sum(axis=1).astype(np.float64)
        score = float(np.sum(np.diff(prof) ** 2))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle

def deskew(gray):
    """Rotate the image so receipt text lines are horizontal (no-op for tiny angles)."""
    angle = _estimate_skew(gray)
    if abs(angle) < 0.4:
        return gray
    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    fill = int(np.median(gray))
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)

def preprocess(img_bgr, target_w=1200, mode='adaptive', deskew_on=True):
    """
    Preprocess BGR image (numpy array) into a grayscale/thresholded grayscale image suitable for OCR.
    Steps to implement (students):
    - convert to grayscale
    - optionally resize to target_w preserving aspect ratio
    - apply blur and Otsu thresholding
    - small morphological closing to join broken characters
    - return processed grayscale/thresholded numpy array
    """
    # TODO: implement preprocessing pipeline using cv2 operations described above
    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr.copy()

    h, w = gray.shape[:2]
    if target_w and w != target_w:
        scale = target_w / float(w)
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)

    if deskew_on:
        gray = deskew(gray)

    if mode == 'clahe':
        gray = cv2.fastNlMeansDenoising(gray, None, 10)
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)

    if mode == 'otsu':
        blur = cv2.GaussianBlur(gray, (3,3), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inv = 255 - binary
        inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, np.ones((2,2), np.uint8))
        return 255 - inv

    # adaptive (default)
    gray = cv2.fastNlMeansDenoising(gray, None, 10)
    block = int(gray.shape[1] / 40) | 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, max(block, 11), 15)
    #raise NotImplementedError("preprocess: implement grayscale resize/blur/threshold/morphology")

# ---------- OCR wrapper (defined and used consistently) ----------
def run_tesseract_image_to_data(img_gray, psm=6, oem=3):
    """Return pytesseract.image_to_data dict for the provided grayscale image (numpy array)."""
    # TODO: implement wrapper that converts numpy array to PIL.Image and calls
    #       pytesseract.image_to_data(..., output_type=pytesseract.Output.DICT, config=cfg)
    #       Where cfg should include `--oem {oem} --psm {psm}`
    pil_img = Image.fromarray(img_gray)
    cfg = f'--oem {oem} --psm {psm}'
    return pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT, config=cfg)
    #raise NotImplementedError("run_tesseract_image_to_data: call pytesseract.image_to_data here")

# ---------- utilities ----------
def normalize_price_token(tok):
    """
    Normalize price-like token into float (rounded to 2 dp), or return None if invalid.
    Students should:
    - strip currency symbols and whitespace
    - normalize common OCR confusions (O->0, o->0)
    - convert commas to dots when appropriate
    - remove non-numeric characters, parse float, round to 2 decimals
    """
    # TODO: implement normalization and robust parsing
    if tok is None:
        return None
    m = PRICE_TOKEN_RE.match(str(tok).strip())
    if not m:
        return None
    whole = m.group(1).translate(OCR_DIGIT_FIX)
    frac = m.group(2).translate(OCR_DIGIT_FIX)
    try:
        val = round(float(f'{whole}.{frac}'), 2)
    except ValueError:
        return None
    return -val if m.group(3) else val
    #raise NotImplementedError("normalize_price_token: TODO implement token -> float conversion")

def token_looks_like_price(token):
    """
    Heuristic to quickly determine whether a text token could represent a price.
    """
    # TODO: implement quick heuristics similar to original: presence of $ . , or short digit groups
    if token is None:
        return False
    t = str(token).strip()
    if not t or LONG_INT_ONLY_RE.match(t):
        return False
    return PRICE_TOKEN_RE.match(t) is not None
    #raise NotImplementedError("token_looks_like_price: TODO implement heuristic")

def is_footer_line(line_text):
    """
    Return True if line_text looks like a footer (survey, website, phone, etc).
    """
    # TODO: implement detection using SURVEY_FOOTERS and PHONE_RE
    if not line_text:
        return False
    low = line_text.lower()
    for kw in SURVEY_FOOTERS:
        if kw.endswith('#'):
            if kw in low:
                return True
        elif re.search(r'(?<![a-z])' + re.escape(kw) + r'(?![a-z])', low):
            return True
    return STRICT_PHONE_RE.search(line_text) is not None
    #raise NotImplementedError("is_footer_line: TODO implement footer detection")

def _known_store(lines):
    """Return a canonical store names if any line mentions a known store."""
    for line in lines:
        flat = re.sub(r'[^a-z]', '', line.lower())
        if 'trader' in flat or 'traderjoe' in flat:
            return "Trader Joe's"
        if 'walmart' in flat or 'almart' in flat or 'wal' in flat and 'mart' in flat:
            return "Walmart"
        for s in COMMON_STORES:
            if s.replace(' ', '') in flat and s not in ('trader', 'trader joe'):
                return s.title()
    return None

def pick_store_name(top_lines):
    """
    Choose most likely store name from the top lines of the receipt.
    Heuristics:
    - ignore generic words like 'receipt'/'invoice' etc.
    - prefer known common stores found in COMMON_STORES
    - prefer lines with letters and not many digits
    - fallback to first non-empty line or 'Unknown Store'
    """
    # TODO: implement selection heuristics described above
    lines = [str(l).strip() for l in top_lines if l and str(l).strip()]
    known = _known_store(lines)
    if known:
        return known
    for line in lines:
        low = line.lower()
        letters = sum(c.isalpha() for c in line)
        digits = sum(c.isdigit() for c in line)
        if letters >= 3 and digits <= letters / 2 and not any(g in low for g in GENERIC_WORDS):
            return re.sub(r'[^A-Za-z0-9&\' ]', ' ', line).strip().title() or line
    return lines[0] if lines else 'Unknown Store'
    #raise NotImplementedError("pick_store_name: TODO implement store name selection")

# ---------- token -> lines clustering ----------
def cluster_tokens_into_lines(data):
    """
    Cluster Tesseract token dict into spatially grouped text lines.
    Input: data dict as returned by pytesseract Output.DICT with keys like 'text','left','top','height','conf'
    Output: list of {'tokens': [...], 'line_text': '...'} sorted top->bottom
    """
    # TODO: implement token parsing and clustering:
    #   - build list of token dicts with numeric left/top/height/conf
    #   - sort tokens by top, left
    #   - group tokens whose 'top' is close into line buckets
    #   - compute line_text by joining token['text'] by left order
    tokens = []
    for i, raw in enumerate(data.get('text', [])):
        text = str(raw).strip()
        if not text:
            continue
        try:
            conf = float(data['conf'][i])
        except (KeyError, IndexError, ValueError, TypeError):
            conf = 0.0
        try:
            left, top = int(data['left'][i]), int(data['top'][i])
            height = int(data['height'][i])
            width = int(data['width'][i]) if 'width' in data else 0
        except (KeyError, IndexError, ValueError, TypeError):
            continue
        tokens.append({'text': text, 'left': left, 'top': top, 'height': max(height, 1), 'width': width, 'conf': conf, 'cy': top + max(height, 1) / 2.0})

    if not tokens:
        return []

    tol = max(0.6 * median(t['height'] for t in tokens), 4.0)
    tokens.sort(key=lambda t: (t['cy'], t['left']))

    buckets = []
    for t in tokens:
        if buckets and abs(t['cy'] - buckets[-1]['cy']) <= tol:
            b = buckets[-1]
            b['tokens'].append(t)
            b['cy'] = sum(x['cy'] for x in b['tokens']) / len(b['tokens'])
        else:
            buckets.append({'cy': t['cy'], 'tokens': [t]})

    lines = []
    for b in buckets:
        toks = sorted(b['tokens'], key=lambda t: t['left'])
        lines.append({'tokens': toks, 'line_text': ' '.join(t['text'] for t in toks)})
    return lines
    #raise NotImplementedError("cluster_tokens_into_lines: TODO implement clustering logic")

# ---------- line parsing ----------
def _is_barcode_like(txt):
    """Real UPC, or a UPC that OCR garbled (long token with many digits)."""
    if UPC_TOKEN_RE.match(txt) or LONG_INT_ONLY_RE.match(txt):
        return True
    return len(txt) >= 9 and sum(c.isdigit() for c in txt) >= 4

def _clean_item_name(tokens):
    """Join the tokens left of the price into a tidy item name."""
    kept = []
    cut_at_barcode = False
    for t in tokens:
        txt = t['text']
        if _is_barcode_like(txt):
            cut_at_barcode = True
            break
        if t['conf'] < 30 and not re.fullmatch(r"[A-Z0-9&'/.\-]+", txt) and len(tokens) > 1:
            continue
        kept.append(txt)
    if not cut_at_barcode:
        # no barcode found: drop trailing single-letter tax flags (F, N, X, T, O ...)
        while len(kept) > 1 and re.fullmatch(r'[A-Za-z]', kept[-1]):
            kept.pop()
    # drop leading stray single characters (digits, symbols, lowercase letters) from line noise
    while len(kept) > 1 and len(kept[0]) == 1 and not kept[0].isupper():
        kept.pop(0)
    name = ' '.join(kept)
    name = re.sub(r"[^A-Za-z0-9 &'/.\-%]", ' ', name)
    name = re.sub(r'\s{2,}', ' ', name).strip(' .-/')
    return name

def _looks_like_item_name(name):
    """A plausible item name has a real word (3+ letters in a row) and no more digits than letters."""
    if not name:
        return False
    n_letters = sum(c.isalpha() for c in name)
    n_digits = sum(c.isdigit() for c in name)
    return re.search(r'[A-Za-z]{3,}', name) is not None and n_digits <= n_letters

def parse_line_for_item(line_obj, conf_threshold, max_item_price):
    """
    Parse a clustered line for an item / price / whether it's a total line.
    Returns: (item_name or None, price or None, is_total_flag)
    Students should implement heuristics:
    - detect qty @ unit patterns (e.g., '3 @ 0.29')
    - collect numeric candidates in the line, prefer rightmost candidate with sufficient conf
    - filter out phone-like or long-int tokens
    - normalize chosen candidate to a float price
    - determine item name as text left of chosen token, cleaned up
    - mark is_total if line contains TOTAL_KEYWORDS
    """
    # TODO: implement robust line parsing; this is the core logic used by process_image_file
    tokens = line_obj['tokens']
    text = line_obj['line_text']
    if not tokens or is_footer_line(text):
        return None, None, False

    is_total = TOTAL_LINE_RE.search(text) is not None

    # numeric candidates
    cands = []
    for idx, t in enumerate(tokens):
        if LONG_INT_ONLY_RE.match(t['text']):
            continue
        val = normalize_price_token(t['text'])
        if val is not None:
            cands.append((idx, val, t['conf']))
    if not cands:
        return None, None, False

    if not is_total:
        if NON_ITEM_RE.search(text):
            return None, None, False
        cands = [c for c in cands if abs(c[1]) <= max_item_price]
        if not cands:
            return None, None, False

    # prefer the rightmost candidate with confidence, else rightmost overall
    confident = [c for c in cands if c[2] >= conf_threshold]
    idx, price, _ = (confident or cands)[-1]

    at_idx = next((i for i, t in enumerate(tokens) if '@' in t['text']), None)
    if at_idx is not None and idx == at_idx + 1:
        return None, None, False

    name_tokens = tokens[:idx]
    if at_idx is not None and at_idx < idx:
        for j, t in enumerate(name_tokens):
            if j > 0 and re.fullmatch(r'\d+(\.\d+)?', t['text']):
                name_tokens = name_tokens[:j]
                break

    name = _clean_item_name(name_tokens)
    if is_total:
        return name or 'Total', price, True

    has_word = _looks_like_item_name(name)
    starts_numeric = tokens[0]['text'][:1].isdigit()
    if not has_word or (at_idx is not None and starts_numeric):
        return None, price, False
    return name, price, False
    #raise NotImplementedError("parse_line_for_item: TODO implement item/price extraction heuristics")

# ---------- process a single file ----------
def _parse_lines(lines, conf_threshold, max_item_price):
    """
    Turn clustered lines into (items, printed_total, printed_subtotal).

    Receipts do not always print name and price on one line: weighed produce puts the price
    on a following '0.41 lb @ ...' line, and Trader Joe's price column is slightly offset, so
    OCR can put a price on the line above or below its item name. A price-only line is
    therefore paired with the neighbouring name-only line (in either order).
    """
    items = []
    printed_total = None
    printed_subtotal = None
    pending_name = None       # name seen without a price (waiting for a price line)
    pending_price = None      # price seen without a name (waiting for a name line)
    in_footer = False         # once SUBTOTAL/TOTAL is reached, everything below is not an item

    for ln in lines:
        text = ln['line_text']
        name, price, is_total = parse_line_for_item(ln, conf_threshold, max_item_price)

        if is_total and price is not None:
            in_footer = True
            if re.search(r'sub\s*tota', text, re.I):
                if printed_subtotal is None:
                    printed_subtotal = price
            elif printed_total is None:
                printed_total = price
            pending_name = pending_price = None
            continue
        if in_footer:
            continue

        if name is not None and price is not None:
            items.append((name, price))
            pending_name = pending_price = None
        elif name is None and price is not None:
            if pending_name:
                items.append((pending_name, price))
                pending_name = pending_price = None
            else:
                pending_price = price
        else:
            cand = None
            if not is_footer_line(text) and not NON_ITEM_RE.search(text) and ln['tokens']:
                cand = _clean_item_name(ln['tokens'])
                if not _looks_like_item_name(cand) or '@' in text:
                    cand = None
            if cand and pending_price is not None:
                items.append((cand, pending_price))
                pending_name = pending_price = None
            else:
                pending_name = cand
                pending_price = None
    return items, printed_total, printed_subtotal

def process_image_file(path, args):
    """
    Process a single image file path:
    - read image with cv2.imread
    - preprocess
    - run tesseract (run_tesseract_image_to_data)
    - cluster tokens into lines (cluster_tokens_into_lines)
    - pick store name (pick_store_name)
    - parse each line for items (parse_line_for_item)
    - compute computed_total as sum(items) and capture printed_total when found
    Returns: (store, items_list, computed_total, printed_total)
    """
    # TODO: implement orchestration using the helper functions above.
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f'could not read image: {path}')

    psm = int(getattr(args, 'psm', 6))
    conf = float(getattr(args, 'conf', 45.0))
    max_item = float(getattr(args, 'max_item', 200.0))
    target_w = int(getattr(args, 'target_width', 1200))

    best = None
    for mode in PREPROCESS_MODES:
        proc = preprocess(img, target_w, mode)
        data = run_tesseract_image_to_data(proc, psm=psm)
        lines = cluster_tokens_into_lines(data)
        items, printed_total, printed_subtotal = _parse_lines(lines, conf, max_item)
        computed = round(sum(p for _, p in items), 2)

        score = len(items)
        for ref in (printed_subtotal, printed_total):
            if ref is not None and abs(computed - ref) <= 0.02:
                score += 8
                break
        if best is None or score > best['score']:
            best = {'score': score, 'mode': mode, 'lines': lines, 'items': items, 'printed_total': printed_total, 'printed_subtotal': printed_subtotal, 'computed': computed}

    line_texts = [l['line_text'] for l in best['lines']]
    store = _known_store(line_texts[:12]) or pick_store_name(line_texts)
    printed = best['printed_total'] if best['printed_total'] is not None else best['printed_subtotal']

    raw_sink = getattr(args, 'raw_texts', None)
    if isinstance(raw_sink, dict):
        raw_sink[os.path.basename(str(path))] = '\n'.join(line_texts)

    return store, best['items'], best['computed'], printed
    #raise NotImplementedError("process_image_file: TODO implement full file processing pipeline")

# ---------- CSV I/O ----------
def write_csv_rows(rows, out_path):
    """
    Write rows (list of dict with keys 'store','item','amount') to CSV file with header.
    """
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['store','item','amount'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

# ---------- CLI entry ----------
def main():
    parser = argparse.ArgumentParser(description='Receipt OCR extractor (Tesseract only) with robust heuristics.')
    parser.add_argument('--zip', type=str, default=None, help='zip file with images')
    parser.add_argument('--folder', type=str, default='../datasets/receipts', help='folder with images')
    parser.add_argument('--out', type=str, default='shopping_summary.csv', help='output CSV')
    parser.add_argument('--text-out', type=str, default='extracted_receipt_contents.txt', help='raw OCR text of all receipts (used by llm_ocr_rag.py)')
    parser.add_argument('--psm', type=int, default=6, help='tesseract PSM (page segmentation mode)')
    parser.add_argument('--conf', type=float, default=45.0, help='preferred min token confidence (0-100)')
    parser.add_argument('--max-item', type=float, default=200.0, help='max plausible per-item price (non-total)')
    parser.add_argument('--target-width', type=int, default=1200, help='preprocess resize width for OCR (higher = slower)')
    args = parser.parse_args()
    args.raw_texts = {}

    if not args.zip and not args.folder:
        raise SystemExit('Provide --zip or --folder containing receipt images.')

    img_folder = None
    if args.zip:
        img_folder = 'extracted_receipts'
        extract_zip_to_folder(args.zip, img_folder)
    else:
        img_folder = args.folder

    files = list_images(img_folder)
    if not files:
        raise SystemExit('No images found in folder.')

    rows = []
    for f in sorted(files):
        try:
            store, items, computed_total, printed_total = process_image_file(f, args)
        except Exception as e:
            print(f"[ERROR] processing {f}: {e}")
            continue
        print(f"{os.path.basename(f)}: store={store!r} items={len(items)} computed_total={computed_total:.2f} printed_total={printed_total}")
        for name, price in items:
            rows.append({'store': store, 'item': name, 'amount': f'${price:.2f}'})
        rows.append({'store': store, 'item': 'Total', 'amount': f'${computed_total:.2f}'})
        if printed_total is not None:
            rows.append({'store': store, 'item': 'Receipt_Total', 'amount': f'${printed_total:.2f}'})

    write_csv_rows(rows, args.out)
    print(f"Wrote {len(rows)} rows to {args.out}")
    if args.text_out:
        with open(args.text_out, 'w', encoding='utf-8') as fh:
            for fname, text in args.raw_texts.items():
                fh.write(f'=== {fname} ===\n{text}\n\n')
        print(f"Wrote raw OCR text to {args.text_out}")
    print('If you still see huge nonsense values: increase --conf (e.g. 55) and lower --max-item (e.g. 100).')

if __name__ == '__main__':
    main()
