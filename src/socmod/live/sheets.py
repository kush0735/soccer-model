"""Google Sheets access (gspread + a service account) and a small painter that turns a table spec into
ONE values write + ONE batchUpdate of formats per tab (keeps well inside the Sheets API quota).

Auth: GOOGLE_SERVICE_ACCOUNT_JSON (the key file's JSON text, as a GitHub secret) or
GOOGLE_APPLICATION_CREDENTIALS (path to the key file)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .config import SETTINGS_LABELS, SHEET_ID, Settings


def hex_rgb(h):
    h = h.lstrip("#")
    return {"red": int(h[0:2], 16) / 255, "green": int(h[2:4], 16) / 255, "blue": int(h[4:6], 16) / 255}


C = dict(bg="#ffffff", band="#f7f8fa", ink="#111827", muted="#6b7280", line="#e5e7eb", head="#111827", headT="#ffffff",
         sec="#eef2ff", secT="#3730a3", good="#dcfce7", goodT="#166534", bad="#fee2e2", badT="#991b1b",
         amber="#fef3c7", amberT="#92400e", blue="#dbeafe", blueT="#1e40af", gray="#f3f4f6", purple="#ede9fe", purpleT="#5b21b6",
         strong="#14532d", strongBg="#bbf7d0", lean="#1e3a8a", leanBg="#bfdbfe", none="#4b5563", noneBg="#e5e7eb")


def _clean(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    return v


def _a1(c: int) -> str:
    s = ""
    c += 1
    while c:
        c, r = divmod(c - 1, 26)
        s = chr(65 + r) + s
    return s


class Painter:
    """Collects values and formats for one tab."""

    def __init__(self, sheet_id: int, ncols: int):
        self.sid, self.ncols = sheet_id, ncols
        self.cells: dict[tuple[int, int], object] = {}
        self.reqs: list[dict] = []
        self.row = 0

    def _rng(self, r0, c0, nr=1, nc=1):
        return {"sheetId": self.sid, "startRowIndex": r0, "endRowIndex": r0 + nr, "startColumnIndex": c0, "endColumnIndex": c0 + nc}

    def put(self, r, c, v):
        self.cells[(r, c)] = _clean(v)

    def fmt(self, r, c, nr=1, nc=1, bg=None, fg=None, bold=None, size=None, italic=None, align=None, valign=None, wrap=None, numfmt=None):
        f, fields = {}, []
        if bg:
            f["backgroundColor"] = hex_rgb(bg); fields.append("backgroundColor")
        tf = {}
        if fg:
            tf["foregroundColor"] = hex_rgb(fg)
        if bold is not None:
            tf["bold"] = bold
        if italic is not None:
            tf["italic"] = italic
        if size:
            tf["fontSize"] = size
        if tf:
            f["textFormat"] = tf
            fields += [f"textFormat.{k}" for k in tf]
        if align:
            f["horizontalAlignment"] = align; fields.append("horizontalAlignment")
        if valign:
            f["verticalAlignment"] = valign; fields.append("verticalAlignment")
        if wrap is not None:
            f["wrapStrategy"] = "WRAP" if wrap else "CLIP"; fields.append("wrapStrategy")
        if numfmt:
            f["numberFormat"] = {"type": "NUMBER", "pattern": numfmt}; fields.append("numberFormat")
        if fields:
            self.reqs.append({"repeatCell": {"range": self._rng(r, c, nr, nc), "cell": {"userEnteredFormat": f},
                                             "fields": ",".join("userEnteredFormat." + x for x in fields)}})

    def merge(self, r, c, nr=1, nc=1):
        if nr * nc > 1:
            self.reqs.append({"mergeCells": {"range": self._rng(r, c, nr, nc), "mergeType": "MERGE_ALL"}})

    def height(self, r, px, n=1):
        self.reqs.append({"updateDimensionProperties": {"range": {"sheetId": self.sid, "dimension": "ROWS", "startIndex": r, "endIndex": r + n},
                                                        "properties": {"pixelSize": px}, "fields": "pixelSize"}})

    def widths(self, ws: list[int], c0=0):
        for i, w in enumerate(ws):
            self.reqs.append({"updateDimensionProperties": {"range": {"sheetId": self.sid, "dimension": "COLUMNS", "startIndex": c0 + i, "endIndex": c0 + i + 1},
                                                            "properties": {"pixelSize": w}, "fields": "pixelSize"}})

    # ---------- building blocks
    def title(self, text, sub=""):
        self.put(self.row, 0, text); self.merge(self.row, 0, 1, self.ncols)
        self.fmt(self.row, 0, 1, self.ncols, fg=C["ink"], bold=True, size=16, valign="MIDDLE")
        self.height(self.row, 38)
        self.row += 1
        if sub:
            self.put(self.row, 0, sub); self.merge(self.row, 0, 1, self.ncols)
            self.fmt(self.row, 0, 1, self.ncols, fg=C["muted"], size=9, wrap=True, valign="TOP")
            self.height(self.row, 34)
            self.row += 1
        self.row += 1

    def section(self, text, color=None):
        self.put(self.row, 0, text); self.merge(self.row, 0, 1, self.ncols)
        self.fmt(self.row, 0, 1, self.ncols, bg=color or C["sec"], fg=C["secT"], bold=True, size=10, valign="MIDDLE")
        self.height(self.row, 26)
        self.row += 1

    def note(self, text, h=None):
        self.put(self.row, 0, text); self.merge(self.row, 0, 1, self.ncols)
        self.fmt(self.row, 0, 1, self.ncols, fg=C["muted"], italic=True, size=9, wrap=True, valign="TOP")
        if h:
            self.height(self.row, h)
        self.row += 1

    def table(self, cols: list[dict], rows: list[dict], style=None, band=True):
        """cols: {h, key, align, w(ignored), span}. Each column may span several sheet columns (merged)."""
        r0 = self.row
        c = 0
        spans = []
        for col in cols:
            sp = col.get("span", 1)
            spans.append((c, sp))
            self.put(r0, c, col["h"]); self.merge(r0, c, 1, sp)
            c += sp
        self.fmt(r0, 0, 1, c, bg=C["head"], fg=C["headT"], bold=True, size=9, valign="MIDDLE", wrap=True)
        self.height(r0, 30)
        for (cc, sp), col in zip(spans, cols):
            self.fmt(r0, cc, 1, sp, align=col.get("align", "LEFT"))
        for i, row in enumerate(rows):
            r = r0 + 1 + i
            if band:
                self.fmt(r, 0, 1, c, bg=C["band"] if i % 2 else C["bg"], fg=C["ink"], size=10, valign="MIDDLE")
            for j, ((cc, sp), col) in enumerate(zip(spans, cols)):
                self.put(r, cc, row.get(col["key"], ""))
                if sp > 1:
                    self.merge(r, cc, 1, sp)
                if style:
                    st = style(row, col["key"])
                    if st:
                        self.fmt(r, cc, 1, sp, **st)
        for (cc, sp), col in zip(spans, cols):
            if rows and (col.get("align") or col.get("numfmt")):
                self.fmt(r0 + 1, cc, len(rows), sp, align=col.get("align"), numfmt=col.get("numfmt"))
        self.row = r0 + 1 + len(rows) + 1
        return r0

    def tiles(self, items: list[dict], span=2):
        """KPI tiles: label row, big value row, small sub row."""
        r = self.row
        c = 0
        for it in items:
            tone = it.get("tone")
            bg = {"good": C["good"], "bad": C["bad"], "amber": C["amber"], "dark": C["head"]}.get(tone, C["gray"])
            fg = {"good": C["goodT"], "bad": C["badT"], "amber": C["amberT"], "dark": C["headT"]}.get(tone, C["ink"])
            for k, (v, sz, b) in enumerate(((it["label"], 8, True), (it["value"], 18, True), (it.get("sub", ""), 8, False))):
                self.put(r + k, c, v); self.merge(r + k, c, 1, span)
                self.fmt(r + k, c, 1, span, bg=bg, fg=fg if k != 2 else (C["headT"] if tone == "dark" else C["muted"]), bold=b, size=sz,
                         align="CENTER", valign="MIDDLE", wrap=True)
            c += span
        self.height(r + 1, 40)
        self.height(r + 2, 30)
        self.row = r + 4


def _retry_http(gc, tries: int = 5):
    """Google sometimes drops a connection or answers 429/5xx: retry those with backoff instead of failing the run."""
    import time
    import requests
    from gspread.exceptions import APIError
    hc = getattr(gc, "http_client", None)
    if hc is None or getattr(hc, "_xg_retry", False):
        return
    orig = hc.request

    def request(*a, **k):
        for i in range(tries):
            try:
                return orig(*a, **k)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                err = e
            except APIError as e:
                code = getattr(getattr(e, "response", None), "status_code", 0)
                if code not in (429, 500, 502, 503, 504):
                    raise
                err = e
            time.sleep(min(30, 2 ** i * 2))
        raise err

    hc.request = request
    hc._xg_retry = True


class Book:
    def __init__(self, sheet_id: str = SHEET_ID):
        import gspread
        from google.oauth2.service_account import Credentials
        scopes = ["https://www.googleapis.com/auth/spreadsheets"]
        raw = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")
        if raw:
            creds = Credentials.from_service_account_info(json.loads(raw), scopes=scopes)
        else:
            creds = Credentials.from_service_account_file(os.environ["GOOGLE_APPLICATION_CREDENTIALS"], scopes=scopes)
        self.gc = gspread.authorize(creds)
        _retry_http(self.gc)
        try:
            self.sh = self.gc.open_by_key(sheet_id)
        except PermissionError:
            raise SystemExit(f"The Sheet is not shared with the service account. Open the Sheet -> Share -> add "
                             f"{creds.service_account_email} as Editor, then run again.")
        self._ws = {w.title: w for w in self.sh.worksheets()}

    def ws(self, title, rows=200, cols=26, hidden=False):
        if title not in self._ws:
            w = self.sh.add_worksheet(title=title, rows=rows, cols=cols)
            self._ws[title] = w
            if hidden:
                self.sh.batch_update({"requests": [{"updateSheetProperties": {"properties": {"sheetId": w.id, "hidden": True}, "fields": "hidden"}}]})
        return self._ws[title]

    # ---------- settings
    def settings(self) -> Settings:
        S = Settings()
        if "Settings" not in self._ws:
            return S
        vals = self._ws["Settings"].get_values("A1:B200")
        by = {str(r[0]).strip(): (r[1] if len(r) > 1 else "") for r in vals if r}
        for label, attr in SETTINGS_LABELS.items():
            v = by.get(label, "")
            if v == "" or v is None:
                continue
            cur = getattr(S, attr)
            try:
                if isinstance(cur, bool):
                    setattr(S, attr, str(v).strip().upper().startswith("Y"))
                elif isinstance(cur, int):
                    setattr(S, attr, int(float(str(v).replace("%", ""))))
                elif isinstance(cur, float):
                    x = float(str(v).replace("%", ""))
                    setattr(S, attr, x / 100 if "%" in str(v) else x)
                else:
                    setattr(S, attr, str(v).strip())
            except ValueError:
                pass
        S.odds_api_key = os.environ.get("ODDS_API_KEY") or S.odds_api_key
        S.api_football_key = os.environ.get("API_FOOTBALL_KEY") or S.api_football_key
        S.sgo_key = (S.sgo_key or os.environ.get("SGO_API_KEY") or "").strip()   # the Settings tab wins: easy to update weekly
        return S

    # ---------- plain tables (logs / state)
    def read_table(self, title) -> pd.DataFrame:
        if title not in self._ws:
            return pd.DataFrame()
        vals = self._ws[title].get_values()
        if not vals or not vals[0]:
            return pd.DataFrame()
        hdr = vals[0]
        rows = [r + [""] * (len(hdr) - len(r)) for r in vals[1:] if any(x != "" for x in r)]
        return pd.DataFrame([r[:len(hdr)] for r in rows], columns=hdr)

    def write_table(self, title, df: pd.DataFrame, hidden=True):
        w = self.ws(title, rows=max(100, len(df) + 10), cols=max(10, len(df.columns) + 2), hidden=hidden)
        vals = [list(df.columns)] + [[_clean(v) for v in r] for r in df.itertuples(index=False)]
        need_r, need_c = len(vals) + 5, len(df.columns) + 1
        if w.row_count < need_r or w.col_count < need_c:
            w.resize(rows=max(w.row_count, need_r), cols=max(w.col_count, need_c))
        w.clear()
        w.update(vals, "A1", value_input_option="RAW")

    # ---------- painted tabs
    def paint(self, title, p: Painter, freeze_rows=0, tab_color=None):
        w = self.ws(title, rows=max(60, p.row + 20), cols=max(p.ncols + 1, 12))
        reqs = [{"unmergeCells": {"range": {"sheetId": w.id}}},
                {"updateCells": {"range": {"sheetId": w.id}, "fields": "userEnteredValue,userEnteredFormat"}}]
        need_r = p.row + 10
        if w.row_count < need_r or w.col_count < p.ncols + 1:
            w.resize(rows=max(w.row_count, need_r), cols=max(w.col_count, p.ncols + 1))
        props = {"sheetId": w.id, "gridProperties": {"frozenRowCount": freeze_rows, "hideGridlines": True}}
        fields = "gridProperties.frozenRowCount,gridProperties.hideGridlines"
        if tab_color:
            props["tabColorStyle"] = {"rgbColor": hex_rgb(tab_color)}; fields += ",tabColorStyle"
        reqs.append({"updateSheetProperties": {"properties": props, "fields": fields}})
        # replace sheet id placeholder
        for r in p.reqs:
            reqs.append(json.loads(json.dumps(r).replace('"sheetId": -1', f'"sheetId": {w.id}')))
        self.sh.batch_update({"requests": reqs})
        if p.cells:
            nr = max(r for r, _ in p.cells) + 1
            nc = max(c for _, c in p.cells) + 1
            grid = [[""] * nc for _ in range(nr)]
            for (r, c), v in p.cells.items():
                grid[r][c] = v
            w.update(grid, "A1", value_input_option="RAW")
            # formulas (e.g. SPARKLINE bars) need USER_ENTERED; write only those cells
            fx = [{"range": f"{_a1(c)}{r + 1}", "values": [[v]]} for (r, c), v in p.cells.items() if isinstance(v, str) and v.startswith("=")]
            for i in range(0, len(fx), 400):
                w.batch_update(fx[i:i + 400], value_input_option="USER_ENTERED")

    def set_outputs(self, items: dict):
        """Write status lines into the Settings tab's 'Python run' block (created if missing)."""
        if "Settings" not in self._ws:
            return
        w = self._ws["Settings"]
        col = w.col_values(1)
        rows = []
        # clear status lines a run no longer writes (they would sit there looking current); retrain lines stay
        sticky = {"PY: ML retrained", "PY: ML model", "PY: ML retrain failed"}
        for i, lab in enumerate(col):
            if lab.startswith("PY: ") and lab[4:] not in items and lab not in sticky and lab not in SETTINGS_LABELS:
                rows.append({"range": f"B{i + 1}", "values": [[""]]})
        for k, v in items.items():
            lab = f"PY: {k}"
            if lab in col:
                rows.append({"range": f"B{col.index(lab) + 1}", "values": [[str(v)]]})
            else:
                col.append(lab)
                rows.append({"range": f"A{len(col)}:B{len(col)}", "values": [[lab, str(v)]]})
        if rows:
            w.batch_update(rows, value_input_option="RAW")

    def ensure_settings(self, defaults: dict):
        """Adds the new Python settings rows (label, default, help) once."""
        if "Settings" not in self._ws:
            return
        w = self._ws["Settings"]
        col = w.col_values(1)
        add = [[k, v[0], v[1]] for k, v in defaults.items() if k not in col]
        if add:
            head = [] if "Python model settings (read every run)" in col else [["Python model settings (read every run)", "", ""]]
            start = len(col) + (2 if head else 1)
            w.update(head + add, f"A{start}", value_input_option="RAW")
