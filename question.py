# -*- coding: utf-8 -*-
"""
question.py – 한국주식 질의 파이프라인

테이블:
  - stock_info(ticker, company, market, sector, industry, market_cap, beta, trailing_pe, forward_pe, price_to_book, dividend_yield, …)
  - daily_prices(date, ticker, company, open, high, low, close, volume, trading_value, daily_change, volume_change_ratio,
                 ma_20, ma_50, ma_200, rsi_14, high_52w, low_52w, decline_from_52w_high, volume_ratio_ma20, volume_ratio_ma50, …)
  - market_indices(date, index_name, close, open, high, low, volume, daily_change)

지원 의도(intent)
  - price: "<YYYY-MM-DD> <종목> 종가"
  - volume_top: "<YYYY-MM-DD> 거래량 기준 상위 n개"
  - trading_value_total: "<YYYY-MM-DD> 전체(또는 KOSPI/KOSDAQ) 시장 거래대금"
  - volume_increase: "<YYYY-MM-DD> 전날 대비 거래량 X% 이상 증가 종목 n개"
  - ma_breakout: "<YYYY-MM-DD> 50일 이동평균 Y% 이상 상향 돌파"
  - index_price: "<YYYY-MM-DD> KOSPI/KOSDAQ 지수"
  - rsi_over / rsi_under: RSI 기준 탐지
  - market_cap_top: 시가총액 상위 n개
  - query_result: NL→SQL 로 직접 질의한 결과를 자연어화
  - unknown: 일반 질문 (LLM fallback)
  - gainers_count: "<YYYY-MM-DD> (KOSPI/KOSDAQ)에서 상승(전일 대비 +)한 종목 수"
  - top_gainers:   "<YYYY-MM-DD> (KOSPI/KOSDAQ)에서 상승률 높은 종목 N개"
  - company_report: "<종목> 리포트/분석/요약"
  - company_metric: "<YYYY-MM-DD> <종목>의 거래대금/거래량/종가/등락률/RSI/MA20/MA50/MA200/시가총액 등 단일 지표 조회"
  - conditional_filter: "<YYYY-MM-DD> 조건식 기반 검색(예: 등락률 ±X%, 전일 대비 거래량 ±Y%, 종가 범위 등)"
"""

import os, re, json, time, sys, sqlite3, datetime as dt, concurrent.futures
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd
import yfinance as yf
import requests

# ─────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────

DB_PATH = "/root/miraeasset/data/stock_data.db"
CLOVA_URL  = "https://clovastudio.stream.ntruss.com/testapp/v3/chat-completions/HCX-005"

INDEX_SYMBOLS = {"KOSPI": "^KS11", "KOSDAQ": "^KQ11"}
MARKET_SUFFIX = {"KOSPI": ".KS", "KOSDAQ": ".KQ"}  # 보조적(없어도 stock_info.market 으로 필터 가능)

_rate_reset_ts = 0.0

# 스키마 문자열 (LLM NL→SQL 프롬프트용)
DB_SCHEMA = """
Tables & Columns

stock_info(
  ticker TEXT PRIMARY KEY,
  company TEXT,
  market TEXT,           -- 'KOSPI' or 'KOSDAQ'
  sector TEXT,
  industry TEXT,
  market_cap REAL,
  beta REAL,
  trailing_pe REAL,
  forward_pe REAL,
  price_to_book REAL,
  dividend_yield REAL
)

daily_prices(
  date TEXT,
  ticker TEXT,
  company TEXT,
  open REAL,
  high REAL,
  low REAL,
  close REAL,
  adj_close REAL,
  volume INTEGER,
  trading_value REAL,          -- 거래대금(원)
  daily_change REAL,           -- 전일 대비 등락률(%)
  volume_change_ratio REAL,    -- 전일 대비 거래량 증감률(%)
  ma_20 REAL, ma_50 REAL, ma_200 REAL,
  rsi_14 REAL,
  high_52w REAL, low_52w REAL,
  decline_from_52w_high REAL,
  volume_ratio_ma20 REAL,
  volume_ratio_ma50 REAL
)

market_indices(
  date TEXT,
  index_name TEXT,  -- 'KOSPI' or 'KOSDAQ'
  close REAL,
  open REAL,
  high REAL,
  low REAL,
  volume REAL,
  daily_change REAL
)

PK(daily_prices.date, daily_prices.ticker)
PK(market_indices.date, market_indices.index_name)
"""

DATASET_DESCRIPTION = (
    "ticker 접미사 '.KS' 는 KOSPI, '.KQ'는 KOSDAQ 종목(보조 정보)이며, stock_info.market 컬럼으로도 시장을 필터링할 수 있다.\n"
    "거래대금(trading_value)은 원 단위. 전체 시장 거래대금은 해당 날짜 모든 종목의 trading_value 합계로 계산한다.\n"
    "전일 대비 거래량 증가는 volume_change_ratio(%) 컬럼을 직접 활용할 수 있다.\n"
    "지수(KOSPI/KOSDAQ)는 market_indices 테이블에서 가져온다."
)

# ─────────────────────────────────────────────────────
# CLOVA helper
# ─────────────────────────────────────────────────────
# def clova_call(messages: List[Dict[str, str]], max_tokens: int = 1024) -> str:
def clova_call(messages: List[Dict[str, str]], max_tokens: int = 1024, api_key: str = None, request_id: str = None) -> str:
    if not api_key:
        raise ValueError("API 키가 제공되지 않았습니다.")

    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "application/json",
        "X-NCP-CLOVASTUDIO-REQUEST-ID": request_id or f"mirae_{int(time.time()*1000)}"
    }
    payload = {
        "messages": messages,
        "topP": 0.8, "topK": 0,
        "maxTokens": max_tokens,
        "temperature": 0.4,
        "repetitionPenalty": 1.1,
        "stop": [],
        "includeAiFilters": True,
        "seed": 0
    }

    attempt = 1
    global _rate_reset_ts
    while True:
        now = time.time()
        if now < _rate_reset_ts:
            time.sleep(_rate_reset_ts - now + 0.05)
        r = requests.post(CLOVA_URL, headers=headers, json=payload, timeout=30)

        reset_sec_header = r.headers.get("x-ratelimit-reset-requests") or r.headers.get("X-RateLimit-Reset-Requests")
        remaining_header = r.headers.get("x-ratelimit-remaining-requests") or r.headers.get("X-RateLimit-Remaining-Requests")
        try:
            if remaining_header is not None and int(remaining_header) == 0 and reset_sec_header:
                _rate_reset_ts = time.time() + int(reset_sec_header.rstrip("s"))
        except Exception:
            pass

        if r.status_code == 429:
            reset_header = r.headers.get("x-ratelimit-reset-requests") or r.headers.get("X-RateLimit-Reset-Requests")
            wait_sec = int(reset_header.rstrip("s")) if reset_header and reset_header.endswith("s") else 2 * attempt
            _rate_reset_ts = time.time() + wait_sec
            time.sleep(wait_sec)
            attempt += 1
            continue

        r.raise_for_status()
        data = r.json()

        # common path
        if isinstance(data, dict) and "message" in data and "content" in data["message"]:
            return data["message"]["content"].strip()

        if isinstance(data, dict) and "result" in data:
            result = data["result"]
            if isinstance(result, dict) and "message" in result and "content" in result["message"]:
                return result["message"]["content"].strip()

        if isinstance(data, dict) and "messages" in data and isinstance(data["messages"], list):
            for m in reversed(data["messages"]):
                if m.get("role") == "assistant" and "content" in m:
                    return m["content"].strip()

        return json.dumps(data, ensure_ascii=False)

# ─────────────────────────────────────────────────────
# Natural language → SQL (only for SELECT)
# ─────────────────────────────────────────────────────
SQL_SYS = (
    "너는 사용자의 한국어 질문을 SQLite SELECT 문으로 변환하는 AI다.\n"
    "단, SELECT 만 생성할 수 있다. (INSERT/UPDATE/DELETE 금지)\n"
    "반드시 하나의 SELECT 문만 출력하고 세미콜론은 붙이지 않는다.\n"
    "LIMIT 은 100 이하로 설정하거나 생략 시 100으로 가정한다.\n"
    "거래대금은 daily_prices.trading_value 컬럼을 사용한다. 이 값이 없다면 volume*COALESCE(adj_close, close) 를 곱하여 계산할 수 있다.\n"
    "시장(KOSPI/KOSDAQ) 필터링은 stock_info.market 으로 해야 한다.\n"
    f"{DB_SCHEMA}\n"
    + DATASET_DESCRIPTION
)

# def nl2sql(question: str) -> str:
def nl2sql(question: str, api_key: str, request_id: str) -> str:
    sql = clova_call(
        [{"role": "system", "content": SQL_SYS},
         {"role": "user", "content": question}],
        max_tokens=256,
        api_key=api_key,
        request_id=request_id
    ).strip()


    # 간단 검증 (daily_prices or stock_info or market_indices 중 하나는 포함)
    if not re.search(r"(?is)\bselect\b.+\bfrom\b\s+(daily_prices|stock_info|market_indices)\b", sql):
        return ""
    if not re.search(r"(?is)\blimit\b", sql):
        sql += " LIMIT 100"
    # 위험한 세미콜론 제거
    sql = sql.replace(";", "")
    return sql

# ─────────────────────────────────────────────────────
# DB helpers
# ─────────────────────────────────────────────────────
def get_conn():
    return sqlite3.connect(DB_PATH)

def load_ticker_map(conn):
    df = pd.read_sql_query(
        "SELECT ticker, company, market FROM stock_info ORDER BY company ASC, ticker ASC", conn
    )
    t2c = {r["ticker"]: r["company"] for _, r in df.iterrows()}
    c2t = {}
    for _, r in df.iterrows():
        key = re.sub(r"\s", "", r["company"])
        if key not in c2t:            # 먼저 본 것을 유지 (결정적)
            c2t[key] = r["ticker"]
    return c2t, t2c

# Helper: Robustly extract company name from text using DB list
def detect_company_from_text(conn, text: str) -> Optional[str]:
    """
    질문 문장 안에서 DB에 존재하는 회사명을 직접 찾아낸다.
    예: "삼성전자 리포트 작성해줘" → "삼성전자"
    공백을 제거한 정규화 매칭(norm)으로 비교한다.
    """
    q = norm(text)
    try:
        df = pd.read_sql_query("SELECT company FROM stock_info", conn)
        for comp in df["company"]:
            if norm(comp) in q:
                return comp
    except Exception:
        pass
    return None

# Helper: resolve ticker by company name, with fallback to DB LIKE search
# 기존 정의를 이걸로 교체
def resolve_ticker_by_name(conn, comp: str, c2t: Dict[str, str], market: Optional[str] = None) -> tuple[Optional[str], str]:
    """
    1) REPLACE(company,' ','') = ? (정확 일치) 우선, 시장(market) 있으면 함께 필터
    2) LIKE 검색은 결정적 ORDER BY로 한 건만 선택
    3) 그래도 없으면 c2t로 마지막 fallback
    """
    # 기존 if not comp: 를 아래로 교체
    if not comp or not isinstance(comp, str):
        return None, comp
    key = re.sub(r"\s", "", comp)

    # 1) 정확 일치
    if market:
        df = pd.read_sql_query(
            "SELECT ticker, company FROM stock_info "
            "WHERE REPLACE(company,' ','') = ? AND market = ? "
            "ORDER BY ticker ASC LIMIT 1",
            conn, params=(key, market)
        )
    else:
        df = pd.read_sql_query(
            "SELECT ticker, company FROM stock_info "
            "WHERE REPLACE(company,' ','') = ? "
            "ORDER BY ticker ASC LIMIT 1",
            conn, params=(key,)
        )
    if not df.empty:
        return df.iloc[0]["ticker"], df.iloc[0]["company"]

    # 2) 결정적 LIKE
    like_param = f"%{key}%"
    if market:
        df = pd.read_sql_query(
            "SELECT ticker, company FROM stock_info "
            "WHERE REPLACE(company,' ','') LIKE ? AND market = ? "
            "ORDER BY CASE WHEN REPLACE(company,' ','') = ? THEN 0 ELSE 1 END, "
            "LENGTH(REPLACE(company,' ','')) ASC, ticker ASC LIMIT 1",
            conn, params=(like_param, market, key)
        )
    else:
        df = pd.read_sql_query(
            "SELECT ticker, company FROM stock_info "
            "WHERE REPLACE(company,' ','') LIKE ? "
            "ORDER BY CASE WHEN REPLACE(company,' ','') = ? THEN 0 ELSE 1 END, "
            "LENGTH(REPLACE(company,' ','')) ASC, ticker ASC LIMIT 1",
            conn, params=(like_param, key)
        )
    if not df.empty:
        return df.iloc[0]["ticker"], df.iloc[0]["company"]

    # 3) 마지막 fallback
    if key in c2t:
        return c2t[key], comp
    return None, comp

def prev_business_day(conn, date: str) -> Optional[str]:
    cur = conn.execute("SELECT DISTINCT date FROM daily_prices WHERE date < ? ORDER BY date DESC LIMIT 1", (date,))
    row = cur.fetchone()
    return row[0] if row else None

def norm(s): return re.sub(r"\s", "", str(s or ""))

def infer_metric_from_text(text: str) -> Optional[str]:
    t_raw = str(text or "")
    # 1) remove obvious punctuation at the end and normalize spaces
    t = t_raw
    # keep digits, percent sign, Korean letters; drop other punctuation for matching
    t = re.sub(r"[^0-9A-Za-z가-힣%\s]", " ", t)
    t = t.strip()
    # lower only affects latin; Korean is unchanged
    t = t.lower()
    # 2) drop a single trailing Korean particle like '은/는/이/가/와/과/을/를'
    t = re.sub(r"[은는이가와과을를]\s*$", "", t)

    # quick metric keywords
    if re.search(r"(거래\s*대금|거래\s*금액)", t):
        return "trading_value"
    if re.search(r"거래량", t):
        return "volume"
    # 시가/고가/저가/종가
    if re.search(r"시가", t):
        return "open"
    if re.search(r"고가", t):
        return "high"
    if re.search(r"저가", t):
        return "low"
    if re.search(r"(종가|가격)", t):
        return "close"

    if re.search(r"(등락률|상승률|하락률|수익률)", t):
        return "daily_change"
    if re.search(r"\brsi\b", t, re.IGNORECASE):
        return "rsi_14"
    if re.search(r"(ma\s*20|20\s*일|20일)", t, re.IGNORECASE):
        return "ma_20"
    if re.search(r"(ma\s*50|50\s*일|50일)", t, re.IGNORECASE):
        return "ma_50"
    if re.search(r"(ma\s*200|200\s*일|200일)", t, re.IGNORECASE):
        return "ma_200"
    if re.search(r"(시가총액|시총)", t):
        return "market_cap"
    return None

def _parse_korean_amount(text: str) -> Optional[float]:
    """
    '1만5천원', '3만 5천', '15,000원', '20000' 같은 표현을 숫자(원)로 변환.
    """
    if not text:
        return None
    s = re.sub(r"[,\s]", "", str(text))
    s = s.replace("원", "")
    if re.fullmatch(r"\d+(\.\d+)?", s):
        try: return float(s)
        except: return None
    total, matched = 0, False
    m = re.search(r"(\d+)\s*만", s)
    if m: total += int(m.group(1)) * 10000; matched = True
    m = re.search(r"(\d+)\s*천", s)
    if m: total += int(m.group(1)) * 1000; matched = True
    m = re.search(r"(\d+)\s*백", s)
    if m: total += int(m.group(1)) * 100; matched = True
    m = re.search(r"(\d+)$", s)
    if m and not re.search(r"(만|천|백)$", s):
        if not matched: total = int(m.group(1))
    return float(total) if matched or total > 0 else None

def extract_condition_filters(text: str) -> Dict[str, Any]:
    """
    지원:
      - 등락률 ≥/≤ X%  (keys: change_ge / change_le)
      - 전날(전일) 대비 거래량 ±Y% 증가/감소 (keys: volchg_ge / volchg_le)
      - 종가 A 이상 B 이하 (keys: close_ge / close_le)
    """
    res: Dict[str, Any] = {}
    t = text

    # 등락률
    m = re.search(r"(등락률|상승률|하락률)[^0-9+\-]*([+\-]?\d+(?:\.\d+)?)\s*%?\s*(이상|초과|이하|미만)", t)
    if m:
        val = float(m.group(2))
        comp = m.group(3)
        if comp in ("이상", "초과"):
            res["change_ge"] = val
        elif comp in ("이하", "미만"):
            res["change_le"] = val

    # 전날 대비 거래량
    if re.search(r"거래량", t):
        m2 = re.search(r"(전날\s*대비|전일\s*대비)[^\d+\-]*([+\-]?\d+(?:\.\d+)?)\s*%?(?:\s*(이상|초과|이하|미만))?\s*(증가|감소)", t)
        if m2:
            val = float(m2.group(2))
            direction = m2.group(4)
            if direction == "증가":
                res["volchg_ge"] = val
            elif direction == "감소":
                res["volchg_le"] = -val  # 감소는 음수로 해석

    # 종가 범위
    if re.search(r"종가", t):
        pm = re.search(r"([0-9,만천백\s]+)원?\s*이상\s*([0-9,만천백\s]+)원?\s*이하", t)
        if pm:
            lo = _parse_korean_amount(pm.group(1))
            hi = _parse_korean_amount(pm.group(2))
            if lo is not None: res["close_ge"] = lo
            if hi is not None: res["close_le"] = hi
    return res

# ─────────────────────────────────────────────────────
# Extra extractors & utilities: date-range / MA-relative / Bollinger / Cross
# ─────────────────────────────────────────────────────

def parse_date_range(text: str) -> Optional[Tuple[str, str]]:
    """Parse patterns like 'YYYY-MM-DD부터 YYYY-MM-DD까지'. Return (start, end) or None."""
    m = re.search(r"(\d{4}[-./]\d{1,2}[-./]\d{1,2})\s*부터\s*(\d{4}[-./]\d{1,2}[-./]\d{1,2})\s*까지", text)
    if not m:
        # also accept '사이', '기간' variants
        m = re.search(r"(\d{4}[-./]\d{1,2}[-./]\d{1,2})\s*(?:부터|이후|이상)\s*(\d{4}[-./]\d{1,2}[-./]\d{1,2})\s*(?:까지|이전|이하)", text)
    if not m:
        return None
    def _norm(d: str) -> str:
        p = re.findall(r"\d+", d)
        y, mo, da = int(p[0]), int(p[1]), int(p[2])
        return f"{y:04d}-{mo:02d}-{da:02d}"
    return _norm(m.group(1)), _norm(m.group(2))


def get_last_n_trade_dates(conn, date: str, n: int) -> List[str]:
    """Return list of last n distinct trading dates (ascending) up to and including `date`.
    If not enough dates, returns available ones.
    """
    df = pd.read_sql_query(
        "SELECT DISTINCT date FROM daily_prices WHERE date <= ? ORDER BY date DESC LIMIT ?",
        conn, params=(date, n)
    )
    if df.empty:
        return []
    dates = sorted(df["date"].tolist())
    return dates


def extract_ma_relative(text: str) -> Optional[Dict[str, Any]]:
    """
    Detect: "… 종가가 20일 이동평균보다 5% 이상 높은 …" / "… 60일 이평보다 3% 이상 낮은 …"
    Return {intent:'ma_relative', ma_period:int, threshold:float, direction:'above'|'below'} or None
    """
    t = text.replace("이평", "이동평균")
    m = re.search(r"종가가\s*(\d{1,3})\s*일\s*이동평균[^\d%]*([+\-]?\d+(?:\.\d+)?)\s*%\s*(?:이상|초과|이하|미만)?\s*(높|낮)", t)
    if not m:
        # also allow order: "(\d+)일 이동평균보다 종가가 5% 이상 높다"
        m = re.search(r"(\d{1,3})\s*일\s*이동평균[^\d%]*종가가[^\d%]*([+\-]?\d+(?:\.\d+)?)\s*%\s*(?:이상|초과|이하|미만)?\s*(높|낮)", t)
    if not m:
        return None
    period = int(m.group(1))
    thr = float(m.group(2))
    direction = 'above' if m.group(3) == '높' else 'below'
    return {"intent":"ma_relative", "ma_period": period, "threshold": thr, "direction": direction}


def extract_bollinger(text: str) -> Optional[Dict[str, Any]]:
    """Detect Bollinger band touch: 상단/하단/윗밴드/아랫밴드 + 터치/도달."""
    if re.search(r"볼린저\s*밴드", text):
        side = None
        if re.search(r"(상단|윗밴드)", text):
            side = "upper"
        elif re.search(r"(하단|아랫밴드)", text):
            side = "lower"
        if side:
            return {"intent":"bollinger_touch", "side": side}
    return None


def extract_cross(text: str) -> Optional[Dict[str, Any]]:
    """
    Detect Golden/Death cross requests. Supports optional periods like '5일-20일'.
    Returns dict with keys: intent='ma_cross', which in {'golden','death','both'},
    short_period(int), long_period(int). If periods not specified, defaults (20,60).
    """
    which = None
    if re.search(r"골든\s*크로스", text):
        which = "golden"
    if re.search(r"데드\s*크로스", text):
        which = "death" if which is None else "both"
    if not which and re.search(r"크로스", text):
        which = "both"
    if not which:
        return None
    p = re.search(r"(\d{1,3})\s*일\s*[-~]??\s*(\d{1,3})\s*일", text)
    if p:
        s, l = int(p.group(1)), int(p.group(2))
        short_p, long_p = (s, l) if s < l else (l, s)
    else:
        short_p, long_p = 20, 60
    return {"intent":"ma_cross", "which": which, "short_period": short_p, "long_period": long_p}

def latest_trading_date(conn) -> Optional[str]:
    df = pd.read_sql_query("SELECT MAX(date) AS d FROM daily_prices", conn)
    if df.empty:
        return None
    return df.iloc[0]["d"]

def fill_defaults(conn, question: str, parsed: Dict[str, Any]) -> Dict[str, Any]:
    """
    부족한 필드를 자동 보정한다.
    - 특정 intent 들은 날짜가 없을 때 가장 최근 영업일로 자동 채워준다.
    - 시장이 명시되지 않은 경우엔 '전체'로 처리한다(쿼리에서 market 필터를 건너뜀).
    """
    intents_can_auto_date = {
        "gainers_count", "top_gainers", "traded_count",
        "trading_value_total", "volume_top", "index_price",
        "company_metric", "conditional_filter"
    }
    if not parsed.get("date") and parsed.get("intent") in intents_can_auto_date:
        last = latest_trading_date(conn)
        if last:
            parsed["date"] = last
    return parsed

# 날짜가 질문에 명시적으로 언급되었는지 감지하는 헬퍼
def user_mentioned_date(text: str) -> bool:
    """
    사용자가 질문에 명시적으로 날짜(YYYY-MM-DD, YYYY.MM.DD, YYYY/MM/DD, YYYY년 M월 D일 등)를 적었는지 판단.
    날짜를 적지 않았는데 LLM이 임의 날짜를 넣는 문제를 막기 위해 사용.
    """
    # 2024-07-15 / 2024.07.15 / 2024/07/15
    if re.search(r"\b\d{4}[-./]\d{1,2}[-./]\d{1,2}\b", text):
        return True
    # 2024년 7월 15일
    if re.search(r"\b\d{4}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일\b", text):
        return True
    return False

# ─────────────────────────────────────────────────────
# yfinance helpers (fallback when DB miss)
# ─────────────────────────────────────────────────────

def _sanitize_ticker_for_yf(ticker: Optional[str]) -> Optional[str]:
    """Normalize known problematic or delisted tickers for yfinance.
    - Strips whitespace.
    - Returns None for obviously invalid inputs.
    This is a minimal guard so that yf.Ticker(ticker).history won't crash when ticker is None/empty.
    """
    if ticker is None:
        return None
    t = str(ticker).strip()
    if not t:
        return None
    return t

def yf_price(ticker, date) -> Optional[float]:
    """Return adjusted close (if available) for given ticker/date via yfinance.
    Be defensive against bad tickers and transient network/API errors.
    """
    t = _sanitize_ticker_for_yf(ticker)
    if not t:
        return None
    try:
        start = dt.datetime.strptime(date, "%Y-%m-%d")
        end = start + dt.timedelta(days=1)
    except Exception:
        return None
    try:
        obj = yf.Ticker(t)
        df = obj.history(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
    except Exception:
        return None
    if df is None or df.empty:
        return None
    # Prefer adjusted close if available
    try:
        if "Adj Close" in df.columns and pd.notna(df.iloc[0].get("Adj Close")):
            return float(df.iloc[0]["Adj Close"])
        if "Close" in df.columns and pd.notna(df.iloc[0].get("Close")):
            return float(df.iloc[0]["Close"])
    except Exception:
        return None
    return None

def yf_index_price(symbol, date) -> Optional[float]:
    return yf_price(symbol, date)

# ─────────────────────────────────────────────────────
# Parser (intent extractor)
# ─────────────────────────────────────────────────────
# def parse_question(text: str) -> Dict[str, Any]:
def parse_question(text: str, api_key: str, request_id: Optional[str]) -> Dict[str, Any]:

    sys_prompt = (
        "너는 한국 주식 Q&A 어시스턴트다. 사용자의 질문에 대해 다음 JSON을 **반드시** 출력해라.\n"
        "절대 JSON 외 텍스트를 섞지 말고, 세미콜론/주석도 넣지 마라.\n\n"
        "JSON 스키마는 다음과 같다:\n"
        "{\n"
        '  "status": "ok" | "clarify",\n'
        '  "clarify_message": string | null,\n'
        '  "intent": "price" | "volume_top" | "trading_value_total" | "volume_increase" | "ma_breakout" | "index_price" | "rsi_over" | "rsi_under" | "market_cap_top" | "gainers_count" | "top_gainers" | "traded_count" | "query_result" | "unknown" | "company_report" | "company_metric" | "conditional_filter" | "top_by_price" | "index_compare" | "compare_close" | "company_rank" | "company_vs_market_avg",\n'
        '  "company": string | null,\n'
        '  "ticker": string | null,\n'
        '  "date": "YYYY-MM-DD" | null,\n'
        '  "market": "KOSPI" | "KOSDAQ" | null,\n'
        '  "index": "KOSPI" | "KOSDAQ" | null,\n'
        '  "n": integer | null,\n'
        '  "threshold": number | null,\n'
        '  "metric": "trading_value" | "volume" | "close" | "daily_change" | "rsi_14" | "ma_20" | "ma_50" | "ma_200" | "market_cap" | null,\n'
        '  "missing": [string, ...]\n'
        "}\n\n"
        "규칙:\n"
        "1) 질문에 날짜가 명시되지 않았다면 date는 반드시 null 로 둔다(추측 금지).\n"
        "2) 질문에 종목(회사명/티커)이 명시되지 않았으면 company/ticker는 null 로 둔다.\n"
        "3) status 를 스스로 판단해라. 모든 필수 슬롯이 채워져 있으면 'ok', 아니면 'clarify'.\n"
        "4) clarify일 때 clarify_message는 **단 한 문장**으로, 부족한 정보만 공손하게 물어보고 끝은 '...해 드릴까요?'로 한다.\n"
        "5) 날짜만 있고 종목이 없는 '종가' 질의는 price 의도로 보고 종목을 물어본다.\n"
        "6) **회사(종목)가 명시되고** '거래대금/거래량/종가/등락률/RSI/MA20/MA50/MA200/시가총액' 같은 **단일 지표**를 묻는다면 intent=\"company_metric\"으로 설정하고, metric 필드를 위 목록 중 하나로 정확히 채워라.\n"
        "   **주의:** 'trading_value_total'(전체 시장 거래대금)은 특정 종목이 언급되지 않거나 '전체 시장/시장 전체'처럼 명시된 경우에만 사용한다.\n"
        "7) 지수(KOSPI/KOSDAQ) 질문이라면 intent=index_price, index를 채워라.\n"
        "8) '상승한 종목 몇 개인가', '상승률 높은 종목 5개' 등은 gainers_count/top_gainers 로 의도를 잡는다.\n"
    )
    out = clova_call(
        [{"role": "system", "content": sys_prompt},
         {"role": "user", "content": text}],
        max_tokens=256,
        api_key=api_key,
        request_id=request_id
    )
    if out.startswith("```"):
        out = re.sub(r"```[a-zA-Z]*", "", out).replace("```", "").strip()
    try:
        data = json.loads(out)
    except Exception:
        data = {}

    # defaults
    data.setdefault("intent", "unknown")
    data.setdefault("company", None)
    data.setdefault("ticker", None)
    data.setdefault("date", None)
    data.setdefault("n", None)
    data.setdefault("threshold", None)
    data.setdefault("market", None)
    data.setdefault("index", None)
    data.setdefault("company2", None)
    data.setdefault("date_start", None)
    data.setdefault("date_end", None)

    # post-normalize date
    if isinstance(data["date"], str):
        m = re.search(r"(\d{4})[-./\s년]*(\d{1,2})[-./\s월]*(\d{1,2})", data["date"])
        if m:
            data["date"] = f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        else:
            data["date"] = None

    # parse date range if present in text
    rng = parse_date_range(text)
    if rng:
        data["date_start"], data["date_end"] = rng
    # fallback: extract single date from text if not already set
    if not data.get("date"):
        m_date = re.search(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", text)
        if m_date:
            y, mo, da = m_date.group(1), m_date.group(2), m_date.group(3)
            data["date"] = f"{int(y):04d}-{int(mo):02d}-{int(da):02d}"

    # detect n from user text
    num_match = re.search(r'(\d+)\s*(?:개|종목|위|TOP|탑)', text, re.IGNORECASE)
    if num_match and not data.get("n"):
        data["n"] = int(num_match.group(1))

    if data["intent"] == "volume_top":
        data["n"] = max(1, min(int(data["n"] or 10), 100))
    elif data["intent"] in ("rsi_over", "rsi_under", "market_cap_top"):
        data["n"] = max(1, min(int(data["n"] or 10), 100))
    else:
        if data.get("n") is not None:
            try:
                data["n"] = int(data["n"])
            except Exception:
                data["n"] = None

    # threshold default
    if data["intent"] in ("volume_increase", "ma_breakout"):
        t = data.get("threshold", 10)
        try: t = float(t)
        except: t = 10.0
        data["threshold"] = max(0.0, min(t, 100.0))
    else:
        data["threshold"] = None

    # market / index quick heuristics
    if data["market"] is None:
        if re.search(r"(KOSPI|코스피)", text, re.IGNORECASE):
            data["market"] = "KOSPI"
        elif re.search(r"(KOSDAQ|코스닥)", text, re.IGNORECASE):
            data["market"] = "KOSDAQ"

    if data["intent"] == "unknown":
        # simple index (exclude comparative/both-index cases)
        kospi_mentioned  = re.search(r"(KOSPI|코스피)", text, re.IGNORECASE) is not None
        kosdaq_mentioned = re.search(r"(KOSDAQ|코스닥)", text, re.IGNORECASE) is not None
        is_comparative   = re.search(r"더\s*(높|크)", text) is not None

        if not is_comparative and kospi_mentioned and not kosdaq_mentioned and re.search(r"지수", text):
            data["intent"] = "index_price"
            data["index"] = "KOSPI"
        elif not is_comparative and kosdaq_mentioned and not kospi_mentioned and re.search(r"지수", text):
            data["intent"] = "index_price"
            data["index"] = "KOSDAQ"
        elif re.search(r"(전체\s*시장|시장\s*전체).*(거래대금|거래금액)", text):
            data["intent"] = "trading_value_total"
    # ---- (추가) 종목 리포트/분석 요청 자동 매핑 ----
    if data.get("intent") == "unknown":
        if re.search(r"(리포트|분석|요약|브리핑|스냅샷|투자\s*(리포트|분석))", text):
            data["intent"] = "company_report"
    # ---- (추가) 상승/상승률 관련 질문 자동 매핑 ----
    if data.get("intent") == "unknown":
        # “상승한 종목은 몇 개인가?”
        if re.search(r"(상승한\s*종목).*몇\s*개", text):
            data["intent"] = "gainers_count"
            if data.get("market") is None:
                if re.search(r"(KOSPI|코스피)", text, re.IGNORECASE):
                    data["market"] = "KOSPI"
                elif re.search(r"(KOSDAQ|코스닥)", text, re.IGNORECASE):
                    data["market"] = "KOSDAQ"

        # “상승률 높은 종목 5개” / “상승 상위 5종목” 등
        elif re.search(r"(상승률\s*높|상승\s*상위|탑\s*\d+).*종목", text):
            data["intent"] = "top_gainers"
            n_match = re.search(r'(\d+)\s*(?:개|종목|위|TOP|탑)', text, re.IGNORECASE)
            data["n"] = int(n_match.group(1)) if n_match else (data.get("n") or 5)
            if data.get("market") is None:
                if re.search(r"(KOSPI|코스피)", text, re.IGNORECASE):
                    data["market"] = "KOSPI"
                elif re.search(r"(KOSDAQ|코스닥)", text, re.IGNORECASE):
                    data["market"] = "KOSDAQ"

    # traded_count: "<YYYY-MM-DD> (KOSPI/KOSDAQ)에서 거래된 종목 수"
    if data.get("intent") == "unknown":
        if re.search(r"(거래된\s*종목).*수", text):
            data["intent"] = "traded_count"
            if data.get("market") is None:
                if re.search(r"(KOSPI|코스피)", text, re.IGNORECASE):
                    data["market"] = "KOSPI"
                elif re.search(r"(KOSDAQ|코스닥)", text, re.IGNORECASE):
                    data["market"] = "KOSDAQ"

    # parse_question() 내부 마지막에 가까운 곳에 추가
    if re.search(r"(리포트|보고서)\s*작성", text) or re.search(r"(리포트|보고서)\s*작성해줘", text):
        # 회사명 추출(간단 매칭: stock_info.company 중 일부 일치)
        # 이미 company 인식 로직이 있다면 그 값을 우선 사용
        data.setdefault("intent", "company_report")
        if not data.get("company"):
            # 사용자 질문에서 회사명 후보 추출(간단)
            data["company"] = None  # 회사명 미지정 시 run()에서 물어보기
    # 1) 가장 비싼 종목 N개
    if data.get("intent") == "unknown":
        if re.search(r"(가장\s*비싼|가격\s*높[은는])\s*종목", text):
            data["intent"] = "top_by_price"
            n_match = re.search(r'(\d+)\s*(?:개|종목|위|TOP|탑)', text, re.IGNORECASE)
            data["n"] = int(n_match.group(1)) if n_match else (data.get("n") or 10)

    # 2) KOSPI vs KOSDAQ 지수 중 더 높은?
    if data.get("intent") == "unknown":
        m = re.search(
            r"(?:(\d{4}[-./]\d{1,2}[-./]\d{1,2})에\s*)?(KOSPI|코스피).*(KOSDAQ|코스닥).*(지수)?\s*.*더\s*(높|크)",
            text,
            re.IGNORECASE
        ) or re.search(
            r"(?:(\d{4}[-./]\d{1,2}[-./]\d{1,2})에\s*)?(KOSDAQ|코스닥).*(KOSPI|코스피).*(지수)?\s*.*더\s*(높|크)",
            text,
            re.IGNORECASE
        )
        if m:
            data["intent"] = "index_compare"
            # Extract and normalize date if present
            if m.group(1):
                raw = m.group(1).replace(".", "-").replace("/", "-")
                y, mo, da = raw.split("-")
                data["date"] = f"{int(y):04d}-{int(mo):02d}-{int(da):02d}"

    # 3) A와/과 B 중 종가가 더 높은?
    m = None
    if data.get("intent") == "unknown" and re.search(r"중\s*종가.*더\s*(높|크)", text):
        m = re.search(
            r"(?:(\d{4}[-./]\d{1,2}[-./]\d{1,2})에\s*)?(.+?)(?:과|와)\s*(.+?)\s*중\s*종가",
            text
        )
        if not m:
            m = re.search(
                r"(?:(\d{4}[-./]\d{1,2}[-./]\d{1,2})에\s*)?(.+?)(?:과|와)\s*(.+?)\s*중.*종가.*더\s*(?:높|크)",
                text
            )
    if m:
        data["intent"] = "compare_close"
        # If date prefix was captured, normalize and assign
        if m.group(1):
            raw = m.group(1).replace(".", "-").replace("/", "-")
            y, mo, da = raw.split("-")
            data["date"] = f"{int(y):04d}-{int(mo):02d}-{int(da):02d}"
        # Assign company names
        data["company"] = m.group(2).strip()
        data["company2"] = m.group(3).strip()

    # 4) (종가/거래량/거래대금) 순위
    if data.get("intent") == "unknown" and re.search(r"순위", text):
        if re.search(r"(거래\s*대금|거래\s*금액)", text):
            data["metric"] = "trading_value"
        elif re.search(r"거래량", text):
            data["metric"] = "volume"
        elif re.search(r"(종가|가격)", text):
            data["metric"] = "close"
        if data.get("company") or data.get("ticker"):
            data["intent"] = "company_rank"

    # 5) 시장 평균보다 높은가/낮은가 (등락률)
    if data.get("intent") == "unknown" and re.search(r"(시장\s*평균).*높", text) and re.search(r"(등락률|상승률|하락률)", text):
        data["intent"] = "company_vs_market_avg"
    # ---- Heuristic post-fix: if user clearly asked a specific metric, coerce intent ----
    _m = infer_metric_from_text(text)
    if _m and _m != "close":
        # If LLM set intent to price but the metric isn't 'close', convert to company_metric
        if data.get("intent") == "price":
            data["intent"] = "company_metric"
            data["metric"] = _m
        # If LLM couldn't decide (unknown) but company and/or ticker are present, also coerce
        elif data.get("intent") == "unknown" and (data.get("company") or data.get("ticker")):
            data["intent"] = "company_metric"
            data["metric"] = _m

    if data.get("n") is None and re.search(r"(모두|전부|전체)", text):
        data["n"] = 10

    return data

# ─────────────────────────────────────────────────────
# One-shot LLM based slot filling + clarification (no rule-base)
# ─────────────────────────────────────────────────────
# def decide_or_clarify(question: str) -> Dict[str, Any]:
def decide_or_clarify(question: str, api_key: str, request_id: Optional[str]) -> Dict[str, Any]:

    """
    LLM이 스스로 '충분히 답할 수 있는지 / 어떤 슬롯이 부족한지' 판단하고,
    부족하면 status='clarify'와 함께 한 문장짜리 재질문(clarify_message)을 돌려준다.
    충분하면 status='ok'와 함께 intent/슬롯을 모두 채워 돌려준다.
    """
    sys_prompt = (
        "너는 한국 주식 Q&A 어시스턴트다. 사용자의 질문에 대해 다음 JSON을 **반드시** 출력해라.\n"
        "절대 JSON 외 텍스트를 섞지 말고, 세미콜론/주석도 넣지 마라.\n\n"
        "JSON 스키마는 다음과 같다:\n"
        "{\n"
        '  "status": "ok" | "clarify",\n'
        '  "clarify_message": string | null,  // status=clarify 인 경우, 한 문장의 공손한 한국어 질문. 예: "2025-07-24 기준 어떤 종목의 종가를 찾아 드릴까요?"\n'
        '  "intent": "price" | "volume_top" | "trading_value_total" | "volume_increase" | "ma_breakout" | "index_price" | "rsi_over" | "rsi_under" | "market_cap_top" | "company_metric" | "gainers_count" | "top_gainers" | "traded_count" | "query_result" | "unknown" | "company_report" | "conditional_filter" | "ma_relative" | "bollinger_touch" | "ma_cross" | "top_by_price" | "index_compare" | "compare_close" | "company_rank" | "company_vs_market_avg",\n'
        '  "company": string | null,\n'
        '  "ticker": string | null,\n'
        '  "date": "YYYY-MM-DD" | null,\n'
        '  "market": "KOSPI" | "KOSDAQ" | null,\n'
        '  "index": "KOSPI" | "KOSDAQ" | null,\n'
        '  "n": integer | null,\n'
        '  "threshold": number | null,\n'
        '  "metric": "trading_value" | "volume" | "close" | "daily_change" | "rsi_14" | "ma_20" | "ma_50" | "ma_200" | "market_cap" | null,\n'
        '  "missing": [string, ...]  // (선택) 어떤 슬롯이 부족해서 clarify가 필요한지 나열\n'
        "}\n\n"
        "규칙:\n"
        "1) 질문에 날짜가 명시되지 않았다면 date는 반드시 null 로 둔다(추측 금지).\n"
        "2) 질문에 종목(회사명/티커)이 명시되지 않았으면 company/ticker는 null 로 둔다.\n"
        "3) status 를 스스로 판단해라. 모든 필수 슬롯이 채워져 있어 바로 답할 수 있으면 'ok', 아니면 'clarify'.\n"
        "4) clarify일 때 clarify_message는 **단 한 문장**으로만 정중하게 부족한 정보만 물어보며, 끝은 '...해 드릴까요?' 로 한다.\n"
        "5) 예: '2025-07-24의 종가 알려줘' 처럼 날짜만 있고 종목이 없는 price 의도라면, clarify_message는 '2025-07-24 기준 어떤 종목의 종가를 찾아 드릴까요?' 처럼 만들어라.\n"
        "5b) 회사 리포트(회사 분석/리포트/요약 요청 등)는 intent=\"company_report\"로 설정한다. 이 경우 company 또는 ticker가 없으면 status='clarify'로 하고 '어떤 종목의 리포트를 작성해 드릴까요?' 식으로 한 문장만 물어본다.\n"
        "6) **회사(종목)가 질문에 명시되고** '거래대금/거래량/종가/등락률/RSI/MA20/MA50/MA200/시가총액' 같은 **단일 지표**를 묻는다면 intent=\"company_metric\"으로 설정하고 metric 필드를 정확히 채워라. (예: '삼성전자 거래대금' → metric=trading_value)\n"
        "   **주의:** 'trading_value_total'(전체 시장 거래대금)은 특정 종목이 언급되지 않거나 '전체 시장/시장 전체'처럼 명시된 경우에만 사용한다.\n"
        "7) 지수(KOSPI/KOSDAQ) 질문이라면 intent=index_price, index를 채워라.\n"
        "8) '상승한 종목 몇 개인가', '상승률 높은 종목 5개' 등은 gainers_count/top_gainers 로 의도를 잡는다. market 미지정 시 null.\n"
        "10) 기술 신호 질의: '종가가 N일 이평보다 X% 높다/낮다' → intent=ma_relative, '볼린저 밴드 상단/하단 터치' → intent=bollinger_touch, '골든/데드 크로스' → intent=ma_cross 로 설정한다.\n"
        "9) 시장(KOSPI/KOSDAQ)은 선택 항목이다. 질문에 언급이 없으면 market=null로 두고 status='clarify'를 반환하지 마라. (즉, '둘 다'로 해석하여 진행 가능)\n"
    )

    out = clova_call(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": question}
        ],
        max_tokens=256,
        api_key=api_key,
        request_id=request_id
    )
    if out.startswith("```"):
        out = re.sub(r"```[a-zA-Z]*", "", out).replace("```", "").strip()

    try:
        data = json.loads(out)
    except Exception:
        # LLM이 규칙을 어겼을 경우, 최소 안전한 clarify로 회수
        return {
            "status": "clarify",
            "clarify_message": "어떤 날짜, 어떤 종목(또는 어떤 지수)에 대해 무엇을 알고 싶으신가요?",
            "intent": "unknown",
            "company": None, "ticker": None, "date": None,
            "market": None, "index": None, "n": None, "threshold": None,
            "missing": ["intent"]
        }

    # 추가 기본값 보정
    data.setdefault("company2", None)
    data.setdefault("date_start", None)
    data.setdefault("date_end", None)

    # 기본 키 보정
    for k, v in {
        "status": "clarify",
        "clarify_message": None,
        "intent": "unknown",
        "company": None, "ticker": None, "date": None,
        "market": None, "index": None, "n": None, "threshold": None,
        "missing": []
    }.items():
        data.setdefault(k, v)

    # 날짜 정규화
    if isinstance(data["date"], str):
        m = re.search(r"(\d{4})[-./\s년]*(\d{1,2})[-./\s월]*(\d{1,2})", data["date"])
        if m:
            data["date"] = f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        else:
            data["date"] = None

    # n/threshold 타입 보정
    try:
        if data["n"] is not None:
            data["n"] = int(data["n"])
    except Exception:
        data["n"] = None
    try:
        if data["threshold"] is not None:
            data["threshold"] = float(data["threshold"])
    except Exception:
        data["threshold"] = None

    return data

# ─────────────────────────────────────────────────────
# Clarification helpers : 필수 슬롯/무엇(what)이 빠지면 HyperCLOVA가 되물어보게
# ─────────────────────────────────────────────────────
REQUIRED_BY_INTENT = {
    "price":               ["date", "company_or_ticker"],
    "volume_top":          ["date"],
    "trading_value_total": ["date"],
    "volume_increase":     ["date"],
    "ma_breakout":         ["date"],
    "index_price":         ["date", "index"],
    "rsi_over":            ["date"],
    "rsi_under":           ["date"],
    "market_cap_top":      [],
    "gainers_count":       ["date"],
    "top_gainers":         ["date"],
    "traded_count":        ["date"],
    "company_metric":      ["date", "company_or_ticker", "metric"],  # ← 추가
    "company_report":      ["company_or_ticker"],
    "conditional_filter": ["date"],
    "ma_relative":       ["date"],
    "bollinger_touch":  ["date"],
    "ma_cross":         ["date_start", "date_end"],
    "top_by_price": ["date"],                                  # market 없으면 전체
    "index_compare": ["date"],                                  # KOSPI vs KOSDAQ
    "compare_close": ["date", "company_or_ticker", "company2"], # 두 종목
    "company_rank": ["date", "company_or_ticker", "metric"],    # 순위(거래량/거래대금/종가)
    "company_vs_market_avg": ["date", "company_or_ticker"],     # 등락률 vs 시장평균
}

# Allow optional new keys without KeyError in missing_fields()
# (No code change needed here; missing_fields already reads parsed.get)

WHAT_CHOICES = ["종가", "거래량", "거래대금", "등락률", "RSI", "50일 이동평균 돌파 여부", "시가총액"]

def missing_fields(parsed: Dict[str, Any]) -> List[str]:
    intent = parsed.get("intent", "unknown")
    if intent not in REQUIRED_BY_INTENT:
        return ["intent"]
    needs = REQUIRED_BY_INTENT[intent]
    miss = []
    for k in needs:
        if k == "company_or_ticker":
            if not (parsed.get("company") or parsed.get("ticker")):
                miss.append("company")
        elif k == "company2":
            if not parsed.get("company2"):
                miss.append("company2")
        else:
            if not parsed.get(k):
                miss.append(k)
    return miss

def need_clarification(question: str, parsed: Dict[str, Any]) -> Tuple[bool, List[str], bool]:
    # never prompt for compare_close once intent is set
    if parsed.get("intent") == "compare_close":
        return False, [], False
    """
    returns:
      need(bool), missing_fields(list[str]), need_what(bool)
      - need_what: 날짜/종목은 있는데 '무엇(종가/거래량/...)'이 불명확한 케이스
    """
    # fast path: 특정 intent는 date만 채워지면(또는 fill_defaults로 보정되면) 재질문 없이 진행
    if parsed.get("intent") in (
        "gainers_count", "top_gainers", "traded_count",
        "trading_value_total", "volume_top", "index_price"
    ) and parsed.get("date"):
        return False, [], False

    intent = parsed.get("intent", "unknown")

    # 1) intent 자체가 unknown 이면 무조건 되물어보기
    if intent == "unknown":
        # 날짜+종목은 있는데 '무엇'을 말 안 한 전형적인 케이스: what 재질문
        if (parsed.get("date") and (parsed.get("company") or parsed.get("ticker"))):
            return True, [], True
        return True, ["intent"], False

    # 2) intent는 있는데, 필수 슬롯 누락
    miss = missing_fields(parsed)
    if miss:
        return True, miss, False

    # 3) 방어용: intent unknown + 핵심 슬롯이 채워진 케이스(거의 안 옴)
    if intent == "unknown" and (parsed.get("company") or parsed.get("ticker")) and parsed.get("date"):
        return True, [], True

    return False, [], False

# def clarify_with_clova(original_question: str, parsed: Dict[str, Any], missing: List[str], need_what: bool) -> str:
# def clarify_with_clova(original_question: str, parsed: Dict[str, Any], missing: List[str], need_what: bool, api_key: str, request_id: Optional[str]) -> str:
def clarify_with_clova(original_question: str, parsed: Dict[str, Any], missing: List[str], need_what: bool, api_key: str, request_id: Optional[str]) -> str:

    """ HyperCLOVA가 '딱 필요한 것만' 정중하게 다시 물어보는 한 문장 생성 """
    sys_prompt = (
        "너는 사용자의 질문에서 부족한 정보를 정중하게 한 문장으로만 다시 물어보는 AI다.\n"
        "규칙:\n"
        "1) 질문(한 문장)만 출력한다. 불필요한 설명/면책문구/예시 금지.\n"
        "2) 끝은 '~해 드릴까요?' 형태로 공손하게.\n"
        "3) 여러 정보가 빠졌다면 한 문장 안에서 모두 물어본다.\n"
    )

    if need_what:
        # 날짜와 종목은 있는데 '무엇'이 빠진 경우
        user_prompt = (
            f"사용자 질문: {original_question}\n"
            f"파싱 결과: {json.dumps(parsed, ensure_ascii=False)}\n"
            "사용자에게 어떤 정보를 원하는지(예: 종가, 거래량, 거래대금, 등락률, RSI, 50일 이동평균 돌파 여부, 시가총액 등) 를 한 문장으로 공손하게 질문해줘."
        )
    else:
        user_prompt = (
            f"사용자 질문: {original_question}\n"
            f"파싱 결과: {json.dumps(parsed, ensure_ascii=False)}\n"
            f"부족한 필드: {', '.join(missing) if missing else '(명시 안됨)'}\n"
            "부족한 필드들에 대해서만, 한 번에 알아들을 수 있게 한국어 한 문장으로 공손하게 다시 물어봐."
        )

    return clova_call(
        [{"role": "system", "content": sys_prompt},
         {"role": "user", "content": user_prompt}],
        max_tokens=128,
        api_key=api_key,
        request_id=request_id
    )

# ─────────────────────────────────────────────────────
# Deterministic one‑liner clarification for common cases
# ─────────────────────────────────────────────────────

_METRIC_KO_MAP = {
    "trading_value": "거래대금",
    "volume": "거래량",
    "close": "종가",
    "daily_change": "등락률",
    "rsi_14": "RSI(14)",
    "ma_20": "20일 이동평균",
    "ma_50": "50일 이동평균",
    "ma_200": "200일 이동평균",
    "market_cap": "시가총액",
}


def _metric_ko_label(metric: Optional[str]) -> str:
    if not metric:
        return "정보"
    return _METRIC_KO_MAP.get(metric, metric)


def compose_one_liner_clarify(question: str, parsed: Dict[str, Any]) -> Optional[str]:
    """
    Build a polite single‑sentence clarification when key slots are missing.
    Returns a Korean one‑liner ending with '...해 드릴까요?' or None if not applicable.
    Targets:
      • price: missing company or date
      • company_metric: missing company/date/metric (any combo)
    Otherwise returns None (caller will fall back to LLM‑generated clarify message).
    """
    intent = parsed.get("intent")
    date   = parsed.get("date")
    comp   = parsed.get("company") or parsed.get("ticker")
    metric = parsed.get("metric") or infer_metric_from_text(question)

    # Helper label for metric
    metric_ko = _metric_ko_label(metric)

    # PRICE intent – ask only the missing part(s)
    if intent == "price":
        if not comp and date:
            return f"{date} 기준 어떤 종목의 종가를 찾아 드릴까요?"
        if comp and not date:
            return f"{comp}의 종가는 어느 날짜 기준으로 알려 드릴까요? (예: 2025-07-21)"
        if not comp and not date:
            return "어떤 종목의 종가를 어느 날짜 기준으로 알려 드릴까요?"
        return None

    # COMPANY_METRIC intent – ask only the missing part(s)
    if intent == "company_metric":
        missing_company = comp is None
        missing_date    = date is None
        missing_metric  = metric is None

        # Build message by priority: ask exactly what is missing in one sentence
        parts = []
        if missing_company:
            parts.append("어떤 종목")
        else:
            parts.append(f"{comp}")

        # metric phrase
        if missing_metric:
            metric_phrase = "어떤 정보를"
        else:
            metric_phrase = f"{metric_ko}을(를)"

        # date phrase
        if missing_date:
            date_phrase = "어느 날짜 기준으로"
        else:
            date_phrase = f"{date} 기준으로"

        # Compose: "<종목/어떤 종목>의 <metric/어떤 정보>을(를) <날짜/어느 날짜> 조회해 드릴까요?"
        subject = parts[0]
        return f"{subject}의 {metric_phrase} {date_phrase} 조회해 드릴까요?"

    # UNKNOWN but we can still extract comp/metric from text and only date is missing
    if intent == "unknown":
        if comp and not date and metric:
            return f"{comp}의 {_metric_ko_label(metric)}는 어느 날짜 기준으로 알려 드릴까요? (예: 2025-07-21)"
        if date and (comp or metric):
            return "원하시는 지표(종가, 거래량, 거래대금 등)를 말씀해 주실까요?"

    return None

# ─────────────────────────────────────────────────────
# Natural language answer generation
# ─────────────────────────────────────────────────────
# def final_answer(question: str, payload: Dict[str, Any]) -> str:
def final_answer(question: str, payload: Dict[str, Any], api_key: str, request_id: str):

# (task1.py) final_answer() 내부 sys_msg 교체
    sys_msg = (
        "너는 한국 주식 데이터로 답하는 비서다.\n"
        "반드시 아래 규칙을 지켜라.\n"
        "1) rows 배열이 있으면 모든 항목을 순서대로 출력. '이하 생략', '...' 금지.\n"
        "2) intent=price → '<date> 기준 <company> 종가는 <close>원' 한 문장.\n"
        "2b) intent=index_price → '<date> 기준 <index_name> 지수는 <close>입니다.' 한 문장.\n"
        "2c) intent=trading_value_total → '<date> <market or 전체 시장> 거래대금은 <value_fmt 또는 value>입니다.' 한 문장.\n"
        "2d) intent=gainers_count → '<date> <market 또는 전체 시장>에서 상승(전일 대비 +)한 종목은 <count>개입니다.' 한 문장.\n"
        "2e) intent=top_gainers → '<date> <market 또는 전체 시장> 상승률 상위 <n>개 종목은:' 이후 rank. 회사(티커): daily_change%\n"
        "2f) intent=traded_count → '<date> <market 또는 전체 시장>에서 거래된 종목 수는 <count>개입니다.' 한 문장.\n"
        "2g) intent=company_metric → '<date> 기준 <company>의 <metric_ko>은 <value_fmt 또는 value>입니다.' 한 문장.\n"
        "2h) intent=conditional_filter → '<date> <market 또는 전체 시장>에서 조건에 맞는 종목' + (payload에 n이 있으면 ' (상위 <n>개)') + '은 다음과 같습니다:' 이후 'rank. 회사(티커): 종가 <close>원, 등락률 <daily_change>%, 전일대비 거래량 <volume_change_ratio>%' 모두 나열.\n"
        "3) intent=volume_top → '<date> 기준 거래량 상위 <n>개 종목은 다음과 같습니다:' 이후 rank. 회사(티커): volume주\n"
        "3b) intent=volume_increase → '<date> 기준 전일 대비 <threshold>% 이상 거래량 증가 종목:' 다음 줄부터 'rank. 회사명 (티커): <volume>주, +<ratio>%' 형식으로 모두 나열. (사용자가 N을 요구하면 상위 N개만 사용).\n"
        "3c) intent=ma_breakout → '<date> 기준 50일 이동평균 대비 <threshold>% 이상 상향 돌파:' 이후 rank. 회사(티커): close원 → MA50 ma_50원, +ratio%\n"
        "3d) intent=rsi_over / rsi_under → '<date> 기준 RSI14 {>= or <=} <threshold> 종목:' 리스트 출력 (rsi_14 포함)\n"
        "3e) intent=market_cap_top → '<market> 시가총액 상위 <n>개 종목:' 리스트 (market_cap 포함)\n"
        "3f) intent=company_rank → '<date> 기준 <market>에서 <company>의 <metric_ko> 순위는 <rank>위입니다.' 한 문장.\n"
        "3g) intent=compare_close → '<date> 기준 종가가 더 높은 종목은 <higher>입니다. (<company1> <close1>원 vs <company2> <close2>원)' 한 문장.\n"
        "3h) intent=index_compare → '<date> 기준 더 높은 지수는 <higher>입니다. (KOSPI <kospi> / KOSDAQ <kosdaq>)' 한 문장.\n"
        "3i) intent=company_vs_market_avg → '<date> 기준 <company>의 등락률은 <comp_change>%로, <market> 평균 <avg_change>%보다 <verdict>.' 한 문장.\n"
        "4) intent=query_result → '다음은 질문에 대한 결과입니다:' 이후 key-value 열거\n"
        "5) 데이터가 없으면 '해당 날짜에 조회 가능한 데이터가 없습니다.' 한 문장.\n"
        "6) 투자 조언 금지."
    )
    return clova_call(
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": json.dumps({"question": question, "data": payload}, ensure_ascii=False)}
        ],
        max_tokens=900,
        api_key=api_key,
        request_id=request_id
    )
# traded_count handler
def handle_traded_count(conn, question, parsed):
    date   = parsed.get("date")
    market = parsed.get("market")
    if not date:
        return final_answer(question, {"intent":"traded_count","date":None,"rows":[]}, api_key, request_id)

    if market:
        sql = (
            "SELECT COUNT(*) AS cnt "
            "FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date=? AND si.market=?"
        )
        df = pd.read_sql_query(sql, conn, params=(date, market))
    else:
        df = pd.read_sql_query(
            "SELECT COUNT(*) AS cnt FROM daily_prices WHERE date=?",
            conn, params=(date,)
        )
    cnt = int(df.iloc[0]["cnt"]) if not df.empty else 0
    return final_answer(question, {"intent":"traded_count","date":date,"market":market or "전체 시장","count":cnt}, api_key, request_id)


# ─────────────────────────────────────────────────────
# Executors (each intent handler)
# ─────────────────────────────────────────────────────
def handle_index_price(conn, question, parsed):
    date  = parsed.get("date")
    index = (parsed.get("index") or "").upper()
    if not (date and index in INDEX_SYMBOLS):
        return final_answer(question, {"intent":"unknown","error":"지수 또는 날짜 파악 실패"}, api_key, request_id)

    row = pd.read_sql_query(
        "SELECT close FROM market_indices WHERE date=? AND index_name=? LIMIT 1",
        conn, params=(date, index)
    )
    if row.empty or row.iloc[0]["close"] is None:
        # yfinance fallback
        price = yf_index_price(INDEX_SYMBOLS[index], date)
        if price is not None:
            conn.execute(
                "INSERT OR REPLACE INTO market_indices(date,index_name,close) VALUES (?,?,?)",
                (date, index, price)
            )
            conn.commit()
        else:
            return final_answer(question, {"intent":"index_price","date":date,"index_name":index,"close":None}, api_key, request_id)

        return final_answer(question, {"intent":"index_price","date":date,"index_name":index,"close":price,"source":"yfinance"}, api_key, request_id)

    price = float(row.iloc[0]["close"])
    return final_answer(question, {"intent":"index_price","date":date,"index_name":index,"close":price,"source":"DB"}, api_key, request_id)

def handle_price(conn, question, parsed, c2t):
    date = parsed.get("date")
    comp = parsed.get("company")
    ticker = parsed.get("ticker")

    if not (ticker or comp):
        return final_answer(question, {"intent":"unknown","error":"종목 미지정"}, api_key, request_id)

    # ticker 가 여전히 비어있다면, comp 를 이용해 강제로 찾아본다.
    real_comp = comp
    if not ticker and comp:
        ticker, real_comp = resolve_ticker_by_name(conn, comp, c2t, parsed.get("market"))

    # If ticker is still None, return not_found answer
    if ticker is None:
        return final_answer(question, {"intent":"price","company": real_comp or comp, "date": date, "close": None, "source": "not_found"}, api_key, request_id)

    if not real_comp:
        df = pd.read_sql_query("SELECT company FROM stock_info WHERE ticker=?", conn, params=(ticker,))
        real_comp = df.iloc[0]["company"] if not df.empty else ticker

    if not date:
        return final_answer(question, {"intent":"unknown","error":"날짜 파악 실패"}, api_key, request_id)

    row = pd.read_sql_query(
        "SELECT COALESCE(adj_close, close) AS close FROM daily_prices WHERE date=? AND ticker=? LIMIT 1",
        conn, params=(date, ticker)
    )
    # Defensive cast: use pd.isna
    if row.empty or pd.isna(row.iloc[0]["close"]):
        price = yf_price(ticker, date)
        return final_answer(question, {"intent":"price","company":real_comp,"date":date,"close":price,"source":"yfinance"}, api_key, request_id)
    close = float(row.iloc[0]["close"])
    return final_answer(question, {"intent":"price","company":real_comp,"date":date,"close":close,"source":"DB"}, api_key, request_id)

# def handle_company_metric(conn, question, parsed, c2t):
def handle_company_metric(conn, question, parsed, c2t, api_key, request_id):
    date   = parsed.get("date")
    comp   = parsed.get("company")
    ticker = parsed.get("ticker")
    metric = parsed.get("metric") or infer_metric_from_text(question)

    if not (comp or ticker):
        return final_answer(question, {"intent":"company_metric","date":date,"company":None,"metric":None,"rows":[]}, api_key, request_id)

    # 종목 해석
    real_comp = comp
    if not ticker and comp:
        ticker, real_comp = resolve_ticker_by_name(conn, comp, c2t, parsed.get("market"))
    if ticker is None:
        return final_answer(question, {"intent":"company_metric","company":real_comp or comp,"date":date,"metric":metric,"value":None}, api_key, request_id)

    if not real_comp:
        dfc = pd.read_sql_query("SELECT company FROM stock_info WHERE ticker=? LIMIT 1", conn, params=(ticker,))
        real_comp = dfc.iloc[0]["company"] if not dfc.empty else ticker

    if not date:
        date = latest_trading_date(conn)

    METRIC_KO = {
    "trading_value":"거래대금",
    "volume":"거래량",
    "close":"종가",
    "open":"시가",
    "high":"고가",
    "low":"저가",
    "daily_change":"등락률",
    "rsi_14":"RSI(14)",
    "ma_20":"20일 이동평균",
    "ma_50":"50일 이동평균",
    "ma_200":"200일 이동평균",
    "market_cap":"시가총액",
    }

    value, value_fmt = None, None
    if metric == "market_cap":
        r = pd.read_sql_query("SELECT market_cap FROM stock_info WHERE ticker=? LIMIT 1", conn, params=(ticker,))
        if not r.empty and pd.notna(r.iloc[0]["market_cap"]):
            value = float(r.iloc[0]["market_cap"])
            value_fmt = _fmt_won(value)

    elif metric == "trading_value":
        r = pd.read_sql_query(
            "SELECT trading_value, COALESCE(adj_close, close) AS px, volume FROM daily_prices WHERE date=? AND ticker=? LIMIT 1",
            conn, params=(date, ticker)
        )
        if not r.empty:
            tv = r.iloc[0]["trading_value"]
            if pd.isna(tv):
                if pd.notna(r.iloc[0]["px"]) and pd.notna(r.iloc[0]["volume"]):
                    value = float(r.iloc[0]["px"]) * float(r.iloc[0]["volume"])
                else:
                    value = None
            else:
                value = float(tv)
            if value is not None:
                value_fmt = _fmt_won(value)
    elif metric in ("open", "high", "low"):
        r = pd.read_sql_query(
            f"SELECT {metric} FROM daily_prices WHERE date=? AND ticker=? LIMIT 1",
            conn, params=(date, ticker)
        )
        if not r.empty and pd.notna(r.iloc[0][metric]):
            value = float(r.iloc[0][metric])
            value_fmt = f"{value:,.0f}원"

    elif metric in ("volume","close","daily_change","rsi_14","ma_20","ma_50","ma_200"):
        if metric == "close":
            r = pd.read_sql_query(
                "SELECT COALESCE(adj_close, close) AS close FROM daily_prices WHERE date=? AND ticker=? LIMIT 1",
                conn, params=(date, ticker)
            )
        else:
            r = pd.read_sql_query(
                f"SELECT {metric} FROM daily_prices WHERE date=? AND ticker=? LIMIT 1",
                conn, params=(date, ticker)
            )
        if not r.empty and pd.notna(r.iloc[0]["close"] if metric == "close" else r.iloc[0][metric]):
            value = float(r.iloc[0]["close"] if metric == "close" else r.iloc[0][metric])
            if metric == "volume":
                value_fmt = f"{int(value):,}주"
            elif metric in ("close","ma_20","ma_50","ma_200"):
                value_fmt = f"{value:,.0f}원"
            elif metric == "daily_change":
                value_fmt = f"{value:.2f}%"
            elif metric == "rsi_14":
                value_fmt = f"{value:.2f}"

    else:
        # metric이 비어있거나 알 수 없는 드문 경우 → LLM으로 정중 재질문
        return clarify_with_clova(
            question,
            {**parsed, "company": real_comp, "ticker": ticker},
            ["metric"], False
        )

    return final_answer(
        question,
        {
            "intent":"company_metric",
            "date": date,
            "company": real_comp,
            "metric": metric,
            "metric_ko": METRIC_KO.get(metric, metric),
            "value": value,
            "value_fmt": value_fmt
        }, 
        api_key, 
        request_id
    )

def handle_volume_top(conn, question, parsed, api_key, request_id):
    date = parsed.get("date")
    n    = parsed.get("n") or 10
    market = parsed.get("market")

    if not date:
        return final_answer(question, {"intent":"volume_top","date":None,"rows":[]}, api_key, request_id)

    if market:
        sql = (
            "SELECT dp.company, dp.ticker, dp.volume, dp.trading_value "
            "FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date=? AND si.market=? "
            "ORDER BY dp.volume DESC LIMIT ?"
        )
        df = pd.read_sql_query(sql, conn, params=(date, market, n))
    else:
        df = pd.read_sql_query(
            "SELECT company, ticker, volume, trading_value "
            "FROM daily_prices WHERE date=? ORDER BY volume DESC LIMIT ?",
            conn, params=(date, n)
        )

    if df.empty:
        return final_answer(question, {"intent":"volume_top","date":date,"n":n,"rows":[]}, api_key, request_id)

    df = df.reset_index(drop=True)
    df["rank"] = df.index + 1
    rows = df[["rank","company","ticker","volume","trading_value"]].to_dict("records")
    return final_answer(question, {"intent":"volume_top","date":date,"n":n,"rows":rows}, api_key, request_id)

# def handle_trading_value_total(conn, question, parsed):
def handle_trading_value_total(conn, question, parsed, api_key, request_id):

    date   = parsed.get("date")
    market = parsed.get("market")
    if not date:
        return final_answer(question, {"intent":"trading_value_total","date":None,"rows":[]}, api_key, request_id)

    if market:
        sql = (
            "SELECT SUM(COALESCE(dp.trading_value, COALESCE(dp.adj_close, dp.close) * dp.volume)) AS total_value "
            "FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date=? AND si.market=?"
        )
        df = pd.read_sql_query(sql, conn, params=(date, market))
    else:
        df = pd.read_sql_query(
            "SELECT SUM(COALESCE(trading_value, COALESCE(adj_close, close) * volume)) AS total_value FROM daily_prices WHERE date=?",
            conn, params=(date,)
        )
    total = df.iloc[0]["total_value"] if not df.empty else None
    payload = {
        "intent":"trading_value_total",
        "date":date,
        "market":market or "전체 시장",
        "value": total,
        "value_fmt": _fmt_won(total) if total is not None else None
    }
    # return final_answer(question, payload)
    return final_answer(question, payload, api_key, request_id)


# def handle_volume_increase(conn, question, parsed):
def handle_volume_increase(conn, question, parsed, api_key, request_id):

    date = parsed.get("date")
    n    = parsed.get("n") or 10
    thr  = parsed.get("threshold", 10)
    market = parsed.get("market")

    if not date:
        return final_answer(question, {"intent":"volume_increase","date":None,"rows":[]}, api_key, request_id)

    # volume_change_ratio (%) 컬럼 바로 활용
    if market:
        sql = (
            "SELECT dp.company, dp.ticker, dp.volume, dp.volume_change_ratio "
            "FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date=? AND si.market=? AND dp.volume_change_ratio >= ? "
            "ORDER BY dp.volume_change_ratio DESC LIMIT ?"
        )
        df = pd.read_sql_query(sql, conn, params=(date, market, thr, n))
    else:
        sql = (
            "SELECT company, ticker, volume, volume_change_ratio "
            "FROM daily_prices WHERE date=? AND volume_change_ratio >= ? "
            "ORDER BY volume_change_ratio DESC LIMIT ?"
        )
        df = pd.read_sql_query(sql, conn, params=(date, thr, n))

    if df.empty:
        return final_answer(question, {"intent":"volume_increase","date":date,"threshold":thr,"rows":[]}, api_key, request_id)

    df = df.reset_index(drop=True)
    df["rank"] = df.index + 1
    rows = df[["rank","company","ticker","volume","volume_change_ratio"]].to_dict("records")
    return final_answer(question, {"intent":"volume_increase","date":date,"threshold":thr,"rows":rows}, api_key, request_id)

# def handle_ma_breakout(conn, question, parsed):
def handle_ma_breakout(conn, question, parsed, api_key, request_id):

    date = parsed.get("date")
    thr  = parsed.get("threshold", 10)
    n    = parsed.get("n") or 10
    market = parsed.get("market")
    if not date:
        return final_answer(question, {"intent":"ma_breakout","date":None,"rows":[]}, api_key, request_id)

    if market:
        sql = (
            "SELECT dp.company, dp.ticker, COALESCE(dp.adj_close, dp.close) AS close, dp.ma_50 "
            "FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date=? AND si.market=? AND dp.ma_50 IS NOT NULL"
        )
        df = pd.read_sql_query(sql, conn, params=(date, market))
    else:
        df = pd.read_sql_query(
            "SELECT company, ticker, COALESCE(adj_close, close) AS close, ma_50 FROM daily_prices WHERE date=? AND ma_50 IS NOT NULL",
            conn, params=(date,)
        )
    if df.empty:
        return final_answer(question, {"intent":"ma_breakout","date":date,"threshold":thr,"rows":[]}, api_key, request_id)

    df["ratio"] = (df["close"] / df["ma_50"] - 1) * 100.0
    df = df[df["ratio"] >= thr].sort_values("ratio", ascending=False).head(n)
    if df.empty:
        return final_answer(question, {"intent":"ma_breakout","date":date,"threshold":thr,"rows":[]}, api_key, request_id)

    df = df.reset_index(drop=True)
    df["rank"] = df.index + 1
    rows = df[["rank","company","ticker","close","ma_50","ratio"]].to_dict("records")
    return final_answer(question, {"intent":"ma_breakout","date":date,"threshold":thr,"rows":rows}, api_key, request_id)

# def handle_rsi(conn, question, parsed, over=True):
def handle_rsi(conn, question, parsed, api_key, request_id, over=True):  # over는 뒤로
    
    date = parsed.get("date")
    n    = parsed.get("n") or 10
    thr  = parsed.get("threshold", 70 if over else 30)
    market = parsed.get("market")
    if not date:
        return final_answer(question, {"intent":"rsi_over" if over else "rsi_under","date":None,"rows":[]}, api_key, request_id)

    op = ">=" if over else "<="
    if market:
        sql = (
            f"SELECT dp.company, dp.ticker, dp.rsi_14 "
            f"FROM daily_prices dp JOIN stock_info si USING(ticker) "
            f"WHERE dp.date=? AND si.market=? AND dp.rsi_14 {op} ? "
            f"ORDER BY dp.rsi_14 {'DESC' if over else 'ASC'} LIMIT ?"
        )
        df = pd.read_sql_query(sql, conn, params=(date, market, thr, n))
    else:
        sql = (
            f"SELECT company, ticker, rsi_14 "
            f"FROM daily_prices WHERE date=? AND rsi_14 {op} ? "
            f"ORDER BY rsi_14 {'DESC' if over else 'ASC'} LIMIT ?"
        )
        df = pd.read_sql_query(sql, conn, params=(date, thr, n))

    intent = "rsi_over" if over else "rsi_under"
    if df.empty:
        return final_answer(question, {"intent": intent,"date":date,"threshold":thr,"rows":[]}, api_key, request_id)

    df = df.reset_index(drop=True)
    df["rank"] = df.index + 1
    rows = df[["rank","company","ticker","rsi_14"]].to_dict("records")
    return final_answer(question, {"intent": intent,"date":date,"threshold":thr,"rows":rows}, api_key, request_id)

# def handle_market_cap_top(conn, question, parsed):
def handle_market_cap_top(conn, question, parsed, api_key, request_id):

    n = parsed.get("n") or 10
    market = parsed.get("market")
    if market:
        df = pd.read_sql_query(
            "SELECT company, ticker, market_cap FROM stock_info WHERE market=? ORDER BY market_cap DESC LIMIT ?",
            conn, params=(market, n)
        )
    else:
        df = pd.read_sql_query(
            "SELECT company, ticker, market_cap FROM stock_info ORDER BY market_cap DESC LIMIT ?",
            conn, params=(n,)
        )
    if df.empty:
        return final_answer(question, {"intent":"market_cap_top","market":market or "ALL","rows":[]}, api_key, request_id)
    df = df.reset_index(drop=True)
    df["rank"] = df.index + 1
    rows = df[["rank","company","ticker","market_cap"]].to_dict("records")
    return final_answer(question, {"intent":"market_cap_top","market":market or "ALL","rows":rows}, api_key, request_id)

# ─────────────────────────────────────────────────────
# New handlers: MA relative / Bollinger touch / Cross events
# ─────────────────────────────────────────────────────

# def handle_ma_relative(conn, question, parsed):
def handle_ma_relative(conn, question, parsed, api_key, request_id):

    date = parsed.get("date")
    period = int(parsed.get("ma_period", 20))
    thr = float(parsed.get("threshold", 0))
    direction = parsed.get("direction", "above")  # 'above' or 'below'
    market = parsed.get("market")
    n = parsed.get("n") or 10
    if not date:
        return final_answer(question, {"intent":"ma_relative","date":None,"rows":[]}, api_key, request_id)

    # If period matches existing MA columns
    col = None
    if period == 20: col = "ma_20"
    elif period == 50: col = "ma_50"
    elif period == 200: col = "ma_200"

    if col is not None:
        if market:
            sql = (
                f"SELECT dp.company, dp.ticker, COALESCE(dp.adj_close, dp.close) AS close, dp.{col} AS ma_val "
                "FROM daily_prices dp JOIN stock_info si USING(ticker) "
                "WHERE dp.date=? AND si.market=? AND dp." + col + " IS NOT NULL"
            )
            df = pd.read_sql_query(sql, conn, params=(date, market))
        else:
            df = pd.read_sql_query(
                f"SELECT company, ticker, COALESCE(adj_close, close) AS close, {col} AS ma_val FROM daily_prices WHERE date=? AND {col} IS NOT NULL",
                conn, params=(date,)
            )
    else:
        # compute rolling MA(period) up to `date`
        dates = get_last_n_trade_dates(conn, date, period)
        if len(dates) < period:
            return final_answer(question, {"intent":"ma_relative","date":date,"rows":[]}, api_key, request_id)
        start = dates[0]
        if market:
            dfw = pd.read_sql_query(
                "SELECT dp.date, dp.ticker, dp.company, COALESCE(dp.adj_close, dp.close) AS close "
                "FROM daily_prices dp JOIN stock_info si USING(ticker) "
                "WHERE dp.date BETWEEN ? AND ? AND si.market=?",
                conn, params=(start, date, market)
            )
        else:
            dfw = pd.read_sql_query(
                "SELECT date, ticker, company, COALESCE(adj_close, close) AS close FROM daily_prices WHERE date BETWEEN ? AND ?",
                conn, params=(start, date)
            )
        if dfw.empty:
            return final_answer(question, {"intent":"ma_relative","date":date,"rows":[]}, api_key, request_id)
        dfw = dfw.sort_values(["ticker","date"])  # ensure order
        # keep last `period` closes per ticker and compute mean
        dfw["rn"] = dfw.groupby("ticker").cumcount(ascending=False)  # not helpful; instead filter by tail
        # compute MA by group tail(period)
        ma = dfw.groupby("ticker").tail(period).groupby(["ticker","company"], as_index=False)["close"].mean()
        ma = ma.rename(columns={"close":"ma_val"})
        today = dfw[dfw["date"] == date][["ticker","company","close"]]
        df = pd.merge(today, ma, on=["ticker","company"], how="inner")

    if df.empty:
        return final_answer(question, {"intent":"ma_relative","date":date,"rows":[]}, api_key, request_id)

    df = df.dropna(subset=["close","ma_val"]).copy()
    df["ratio"] = (df["close"] / df["ma_val"] - 1.0) * 100.0
    if direction == "above":
        df = df[df["ratio"] >= thr]
        df = df.sort_values("ratio", ascending=False)
    else:
        df = df[df["ratio"] <= -abs(thr)]
        df = df.sort_values("ratio", ascending=True)
    if df.empty:
        return final_answer(question, {"intent":"ma_relative","date":date,"rows":[]}, api_key, request_id)

    df = df.head(n).reset_index(drop=True)
    df["rank"] = df.index + 1
    rows = df[["rank","company","ticker","close","ma_val","ratio"]].to_dict("records")
    # Reuse ma_breakout sentence style but specify period
    return final_answer(
        question,
        {
            "intent": "query_result",
            "question": question,
            "date": date,
            "ma_period": period,
            "threshold": thr,
            "direction": direction,
            "rows": rows
        }, 
        api_key, 
        request_id
    )


# def handle_bollinger_touch(conn, question, parsed):
def handle_bollinger_touch(conn, question, parsed, api_key, request_id):

    date = parsed.get("date")
    market = parsed.get("market")
    side = parsed.get("side")  # 'upper' or 'lower'
    n = parsed.get("n") or 10
    if not date or side not in ("upper","lower"):
        return final_answer(question, {"intent":"bollinger_touch","date":date,"rows":[]}, api_key, request_id)

    # need last 20 days closes for all tickers up to `date`
    dates = get_last_n_trade_dates(conn, date, 20)
    if len(dates) < 20:
        return final_answer(question, {"intent":"bollinger_touch","date":date,"rows":[]}, api_key, request_id)
    start = dates[0]

    if market:
        dfw = pd.read_sql_query(
            "SELECT dp.date, dp.ticker, dp.company, COALESCE(dp.adj_close, dp.close) AS close "
            "FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date BETWEEN ? AND ? AND si.market=?",
            conn, params=(start, date, market)
        )
    else:
        dfw = pd.read_sql_query(
            "SELECT date, ticker, company, COALESCE(adj_close, close) AS close FROM daily_prices WHERE date BETWEEN ? AND ?",
            conn, params=(start, date)
        )
    if dfw.empty:
        return final_answer(question, {"intent":"bollinger_touch","date":date,"rows":[]}, api_key, request_id)

    dfw = dfw.sort_values(["ticker","date"])  # chronological per ticker
    # compute rolling std(20) & ma20 for each ticker up to the date
    def last_band(g: pd.DataFrame) -> Optional[pd.Series]:
        g = g.tail(20)
        if len(g) < 20:
            return None
        ma20 = g["close"].mean()
        std20 = g["close"].std(ddof=1)
        bb_upper = ma20 + 2*std20
        bb_lower = ma20 - 2*std20
        today_close = g.iloc[-1]["close"]
        return pd.Series({"company": g.iloc[-1]["company"], "bb_upper": bb_upper, "bb_lower": bb_lower, "close": today_close})

    # Exclude grouping columns in apply to silence FutureWarning on pandas>=2.2.
    # Fallback for older pandas where include_groups is not supported.
    try:
        bands = dfw.groupby("ticker").apply(last_band, include_groups=False).dropna()
    except TypeError:
        # pandas < 2.2: include_groups kw not available → drop grouping col before calling.
        bands = dfw.groupby("ticker").apply(
            lambda g: last_band(g.drop(columns=[c for c in ["ticker"] if c in g.columns]))
        ).dropna()
    if bands.empty:
        return final_answer(question, {"intent":"bollinger_touch","date":date,"rows":[]}, api_key, request_id)

    if side == "upper":
        hit = bands[bands["close"] >= bands["bb_upper"]]
        hit = hit.assign(distance=(hit["close"] - hit["bb_upper"]) / hit["bb_upper"] * 100.0)
        hit = hit.sort_values("distance", ascending=False)
    else:
        hit = bands[bands["close"] <= bands["bb_lower"]]
        hit = hit.assign(distance=(hit["bb_lower"] - hit["close"]) / hit["bb_lower"] * 100.0)
        hit = hit.sort_values("distance", ascending=False)

    if hit.empty:
        return final_answer(question, {"intent":"bollinger_touch","date":date,"rows":[]}, api_key, request_id)

    hit = hit.head(n).reset_index().rename(columns={"index":"ticker"})
    hit["rank"] = hit.index + 1
    rows = hit[["rank","company","ticker","close","bb_upper","bb_lower","distance"]].to_dict("records")
    # Reuse ma_breakout wording style minimally
    return final_answer(question, {"intent":"query_result","rows": rows, "question": question}, api_key, request_id)


# def handle_ma_cross(conn, question, parsed):
def handle_ma_cross(conn, question, parsed, api_key, request_id):

    start = parsed.get("date_start")
    end   = parsed.get("date_end")
    which = parsed.get("which", "both")
    short_p = int(parsed.get("short_period", 20))
    long_p  = int(parsed.get("long_period", 60))
    company = parsed.get("company")
    market  = parsed.get("market")
    n       = parsed.get("n") or 50
    if not (start and end):
        return final_answer(question, {"intent":"query_result","rows":[], "error":"기간 누락"}, api_key, request_id)

    # Helper to count crosses in a single series
    def count_crosses(s_ma: pd.Series, l_ma: pd.Series) -> Tuple[int,int]:
        diff = s_ma - l_ma
        prev = diff.shift(1)
        golden = ((prev <= 0) & (diff > 0)).sum()
        death  = ((prev >= 0) & (diff < 0)).sum()
        return int(golden), int(death)

    # Load price window with buffer for long period
    # Need buffer of long_p days before start to compute early MA
    buf_dates = get_last_n_trade_dates(conn, start, long_p)
    buf_start = buf_dates[0] if buf_dates else start

    if company:
        # Resolve ticker
        df_t = pd.read_sql_query("SELECT ticker FROM stock_info WHERE REPLACE(company,' ','')=? LIMIT 1", conn, params=(norm(company),))
        if df_t.empty:
            return final_answer(question, {"intent":"query_result","rows":[], "error":"종목 미발견"}, api_key, request_id)
        ticker = df_t.iloc[0]["ticker"]
        df = pd.read_sql_query(
            "SELECT date, COALESCE(adj_close, close) AS close FROM daily_prices WHERE ticker=? AND date BETWEEN ? AND ? ORDER BY date",
            conn, params=(ticker, buf_start, end)
        )
        if df.empty:
            return final_answer(question, {"intent":"query_result","rows":[], "error":"데이터 없음"}, api_key, request_id)
        s = df["close"].rolling(window=short_p, min_periods=short_p).mean()
        l = df["close"].rolling(window=long_p,  min_periods=long_p).mean()
        df["ma_s"], df["ma_l"] = s, l
        df = df[df["date"].between(start, end)]
        g, d = count_crosses(df["ma_s"], df["ma_l"])
        return final_answer(question, {"intent":"query_result","rows":[{"company": company, "golden": g, "death": d, "short": short_p, "long": long_p, "period": f"{start}~{end}"}]}, api_key, request_id)

    # No company → list tickers with at least one cross in range (limit n)
    if market:
        dfw = pd.read_sql_query(
            "SELECT dp.date, dp.ticker, dp.company, COALESCE(dp.adj_close, dp.close) AS close FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date BETWEEN ? AND ? AND si.market=? ORDER BY dp.ticker, dp.date",
            conn, params=(buf_start, end, market)
        )
    else:
        dfw = pd.read_sql_query(
            "SELECT date, ticker, company, COALESCE(adj_close, close) AS close FROM daily_prices WHERE date BETWEEN ? AND ? ORDER BY ticker, date",
            conn, params=(buf_start, end)
        )
    if dfw.empty:
        return final_answer(question, {"intent":"query_result","rows":[]}, api_key, request_id)

    out = []
    for tkr, g in dfw.groupby("ticker"):
        g = g.sort_values("date")
        s = g["close"].rolling(window=short_p, min_periods=short_p).mean()
        l = g["close"].rolling(window=long_p, min_periods=long_p).mean()
        g = g.assign(ma_s=s, ma_l=l)
        gg = g[g["date"].between(start, end)]
        diff = gg["ma_s"] - gg["ma_l"]
        prev = diff.shift(1)
        has_golden = ((prev <= 0) & (diff > 0)).any()
        has_death  = ((prev >= 0) & (diff < 0)).any()
        if (which == "golden" and has_golden) or (which == "death" and has_death) or (which == "both" and (has_golden or has_death)):
            out.append({"company": gg.iloc[-1]["company"], "ticker": tkr, "has_golden": bool(has_golden), "has_death": bool(has_death)})
        if len(out) >= n:
            break

    return final_answer(question, {"intent":"query_result","rows": out, "question": question}, api_key, request_id)

# def handle_top_by_price(conn, question, parsed):
def handle_top_by_price(conn, question, parsed, api_key, request_id):

    date = parsed.get("date")
    n = parsed.get("n") or 10
    market = parsed.get("market")
    if not date:
        return final_answer(question, {"intent":"top_by_price","date":None,"rows":[]}, api_key, request_id)
    if market:
        sql = (
            "SELECT dp.company, dp.ticker, COALESCE(dp.adj_close, dp.close) AS close "
            "FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date=? AND si.market=? "
            "ORDER BY close DESC LIMIT ?"
        )
        df = pd.read_sql_query(sql, conn, params=(date, market, n))
    else:
        df = pd.read_sql_query(
            "SELECT company, ticker, COALESCE(adj_close, close) AS close "
            "FROM daily_prices WHERE date=? ORDER BY close DESC LIMIT ?",
            conn, params=(date, n)
        )
    if df.empty:
        return final_answer(question, {"intent":"top_by_price","date":date,"rows":[]}, api_key, request_id)
    df = df.reset_index(drop=True)
    df['rank'] = df.index + 1
    rows = df[['rank','company','ticker','close']].to_dict('records')
    return final_answer(question, {"intent":"query_result","rows":rows, "question":question}, api_key, request_id)

# def handle_index_compare(conn, question, parsed):
def handle_index_compare(conn, question, parsed, api_key, request_id):

    date = parsed.get("date")
    if not date:
        return final_answer(question, {"intent":"index_compare","date":None,"rows":[]}, api_key, request_id)
    df = pd.read_sql_query(
        "SELECT index_name, close FROM market_indices WHERE date=? AND index_name IN ('KOSPI','KOSDAQ')",
        conn, params=(date,)
    )
    have = {r['index_name']: r['close'] for _, r in df.iterrows()} if not df.empty else {}
    for ix in ("KOSPI","KOSDAQ"):
        if ix not in have or pd.isna(have[ix]):
            px = yf_index_price(INDEX_SYMBOLS[ix], date)
            if px is not None:
                have[ix] = px
                conn.execute("INSERT OR REPLACE INTO market_indices(date,index_name,close) VALUES (?,?,?)",
                             (date, ix, px))
                conn.commit()
    if "KOSPI" not in have or "KOSDAQ" not in have:
        return final_answer(question, {"intent":"index_compare","date":date,"rows":[]}, api_key, request_id)
    higher = "KOSPI" if have["KOSPI"] >= have["KOSDAQ"] else "KOSDAQ"
    payload = {"intent":"query_result","rows":[
        {"index":"KOSPI","close":have["KOSPI"]},
        {"index":"KOSDAQ","close":have["KOSDAQ"]},
        {"higher": higher, "date": date}
    ]}
    # (task1.py) handle_index_compare 마지막 return 교체
    return final_answer(
        question,
        {
            "intent": "index_compare",
            "date": date,
            "kospi": float(have["KOSPI"]),
            "kosdaq": float(have["KOSDAQ"]),
            "higher": higher,
        }, 
        api_key, 
        request_id
)

# def handle_compare_close(conn, question, parsed, c2t):
def handle_compare_close(conn, question, parsed, c2t, api_key, request_id):

    date = parsed.get("date")
    comp1 = parsed.get("company")
    comp2 = parsed.get("company2")
    if not (date and comp1 and comp2):
        return final_answer(question, {"intent":"query_result","rows":[], "error":"날짜 또는 종목 누락"}, api_key, request_id)
    t1, name1 = resolve_ticker_by_name(conn, comp1, c2t, parsed.get("market"))
    t2, name2 = resolve_ticker_by_name(conn, comp2, c2t, parsed.get("market"))
    if not t1 or not t2:
        return final_answer(question, {"intent":"query_result","rows":[], "error":"종목 식별 실패"}, api_key, request_id)
    # (task1.py) handle_compare_close 내부 DB 조회 이후 부분을 아래로 변경
    q = "SELECT COALESCE(adj_close, close) AS close FROM daily_prices WHERE date=? AND ticker=? LIMIT 1"
    r1 = pd.read_sql_query(q, conn, params=(date, t1))
    r2 = pd.read_sql_query(q, conn, params=(date, t2))

    def _ensure_close(val_df, tk):
        if val_df.empty or pd.isna(val_df.iloc[0]['close']):
            return yf_price(tk, date)
        return float(val_df.iloc[0]['close'])

    c1 = _ensure_close(r1, t1)
    c2 = _ensure_close(r2, t2)
    if c1 is None or c2 is None:
        return final_answer(question, {"intent":"compare_close","date":date,"rows":[], "error":"해당 날짜에 조회 가능한 데이터가 없습니다."}, api_key, request_id)

    higher = name1 if c1 >= c2 else name2
    return final_answer(
        question,
        {
            "intent": "compare_close",
            "date": date,
            "company1": name1, "close1": c1,
            "company2": name2, "close2": c2,
            "higher": higher,
        }, 
        api_key, 
        request_id
    )

# def handle_company_vs_market_avg(conn, question, parsed, c2t):
def handle_company_vs_market_avg(conn, question, parsed, c2t, api_key, request_id):

    date = parsed.get("date")
    comp = parsed.get("company") or parsed.get("ticker")
    if not (date and comp):
        return final_answer(question, {"intent":"company_vs_market_avg","date":date,"rows":[]}, api_key, request_id)
    ticker, name = resolve_ticker_by_name(conn, comp, c2t, parsed.get("market"))
    if not ticker:
        return final_answer(question, {"intent":"company_vs_market_avg","date":date,"rows":[], "error":"종목 식별 실패"}, api_key, request_id)
    r = pd.read_sql_query(
        "SELECT dp.daily_change, si.market FROM daily_prices dp JOIN stock_info si USING(ticker) WHERE dp.date=? AND dp.ticker=? LIMIT 1",
        conn, params=(date, ticker)
    )
    if r.empty or pd.isna(r.iloc[0]['daily_change']):
        return final_answer(question, {"intent":"company_vs_market_avg","date":date,"rows":[], "error":"해당 날짜 데이터 없음"}, api_key, request_id)
    comp_change = float(r.iloc[0]['daily_change'])
    market = r.iloc[0]['market']
    m = pd.read_sql_query(
        "SELECT AVG(dp.daily_change) AS avg_change FROM daily_prices dp JOIN stock_info si USING(ticker) WHERE dp.date=? AND si.market=?",
        conn, params=(date, market)
    )
    avg_change = float(m.iloc[0]['avg_change']) if not m.empty and pd.notna(m.iloc[0]['avg_change']) else None
    if avg_change is None:
        return final_answer(question, {"intent":"company_vs_market_avg","date":date,"rows":[]}, api_key, request_id)
    verdict = "높습니다" if comp_change > avg_change else ("같습니다" if comp_change == avg_change else "낮습니다")
    rows = [
        {"company": name, "daily_change": comp_change},
        {"market": market, "avg_daily_change": avg_change},
        {"comparison": verdict, "date": date}
    ]
    return final_answer(
    question,
    {
        "intent": "company_vs_market_avg",
        "date": date,
        "company": name,
        "comp_change": comp_change,
        "market": market,
        "avg_change": avg_change,
        "verdict": verdict,
    }, 
    api_key, 
    request_id
)

# def handle_company_rank(conn, question, parsed, c2t):
def handle_company_rank(conn, question, parsed, c2t, api_key, request_id):

    date = parsed.get("date")
    metric = parsed.get("metric") or infer_metric_from_text(question)
    comp = parsed.get("company") or parsed.get("ticker")
    if not (date and comp and metric):
        return final_answer(question, {"intent":"company_rank","date":date,"rows":[]}, api_key, request_id)
    ticker, name = resolve_ticker_by_name(conn, comp, c2t, parsed.get("market"))
    if not ticker:
        return final_answer(question, {"intent":"company_rank","date":date,"rows":[], "error":"종목 식별 실패"}, api_key, request_id)
    mi = pd.read_sql_query("SELECT market FROM stock_info WHERE ticker=? LIMIT 1", conn, params=(ticker,))
    market = mi.iloc[0]['market'] if not mi.empty else None

    if metric == "trading_value":
        mexpr = "COALESCE(dp.trading_value, COALESCE(dp.adj_close, dp.close)*dp.volume)"
    elif metric == "close":
        mexpr = "COALESCE(dp.adj_close, dp.close)"
    elif metric == "volume":
        mexpr = "dp.volume"
    else:
        return final_answer(question, {"intent":"company_rank","date":date,"rows":[]}, api_key, request_id)

    val_df = pd.read_sql_query(
        f"SELECT {mexpr} AS val FROM daily_prices dp WHERE dp.date=? AND dp.ticker=? LIMIT 1",
        conn, params=(date, ticker)
    )
    if val_df.empty or pd.isna(val_df.iloc[0]['val']):
        return final_answer(question, {"intent":"company_rank","date":date,"rows":[], "error":"해당 날짜 데이터 없음"}, api_key, request_id)
    val = float(val_df.iloc[0]['val'])

    rank_df = pd.read_sql_query(
        f"SELECT 1 + SUM(CASE WHEN {mexpr} > ? THEN 1 ELSE 0 END) AS rnk "
        "FROM daily_prices dp JOIN stock_info si USING(ticker) "
        "WHERE dp.date=? AND si.market=?",
        conn, params=(val, date, market)
    )
    rank = int(rank_df.iloc[0]['rnk']) if not rank_df.empty and pd.notna(rank_df.iloc[0]['rnk']) else None

    return final_answer(
        question,
        {
            "intent": "company_rank",
            "date": date,
            "market": market,
            "company": name,
            "metric_ko": _metric_ko_label(metric),
            "rank": rank
        }, 
        api_key, 
        request_id
    )

def _fmt_won(x: float | None) -> str:
    if x is None: return "-"
    try:
        x = float(x)
    except Exception:
        return "-"
    if x >= 1e12:  # 조
        return f"{x/1e12:.2f}조원 ({x:,.0f}원)"
    if x >= 1e8:   # 억
        return f"{x/1e8:.2f}억원 ({x:,.0f}원)"
    return f"{x:,.0f}원"

def render_report_numbers(payload: dict) -> str:
    lines = []
    lines.append(f"### 기업 개요")
    lines.append(f"- **회사명**: {payload['company']}  /  **티커**: {payload['ticker']}  /  **시장**: {payload.get('market') or '-'}")
    lines.append(f"- **섹터/산업**: {payload.get('sector') or '-'} / {payload.get('industry') or '-'}")
    lines.append("")
    lines.append(f"### 핵심 지표 (as_of={payload['as_of']})")
    mc = _fmt_won(payload.get("market_cap"))
    lines.append(f"- **시가총액**: {mc}")
    lines.append(f"- **최근 종가**: {_fmt_won(payload['last_close'])} (숫자표기), **거래대금**: {_fmt_won(payload['last_trading_value'])}")
    lines.append(f"- **PER(TTM/Forward)**: {payload.get('trailing_pe') or '-'} / {payload.get('forward_pe') or '-'}")
    lines.append(f"- **PBR**: {payload.get('price_to_book') or '-'} / **배당수익률**: {payload.get('dividend_yield') or '-'}%")
    lines.append(f"- **RSI(14)**: {payload.get('last_rsi_14') or '-'}")
    lines.append(f"- **이동평균(20/50/200)**: {payload.get('last_ma_20') or '-'} / {payload.get('last_ma_50') or '-'} / {payload.get('last_ma_200') or '-'}")
    lines.append(f"- **52주 고가/저가**: {payload.get('high_52w') or '-'} / {payload.get('low_52w') or '-'}")
    lines.append("")
    lines.append("### 최근 10영업일 (date / close / volume / trading_value)")
    for r in payload["recent10"]:
        lines.append(f"- {r['date']}: 종가 {r['close']:,.0f}원, 거래량 {int(r['volume']):,}주, 거래대금 {r['trading_value_fmt']}")
    return "\n".join(lines)

# def report_answer(question: str, payload: dict) -> str:
def report_answer(question: str, payload: dict, api_key: str, request_id: str) -> str:

    # 숫자 섹션(템플릿)
    numeric_section = render_report_numbers(payload)

    # LLM(설명/해석 전용) 프롬프트
    sys_msg = (
        "너는 제공된 JSON 데이터만 근거로 한국어 투자 리포트의 '해석/논평' 섹션을 작성한다.\n"
        "규칙:\n"
        "1) 어떤 수치도 새로 계산/추정하지 말고, 숫자 표기는 모두 '숫자 섹션'에 있는 값만 참조해 서술형으로 설명하라.\n"
        "2) 과열/과매수·변동성·유동성·리스크(업황·환율·규제·수급 등)와 기회 요인을 균형 있게 5~8문장으로 요약하라.\n"
        "3) 'as-of=<YYYY-MM-DD>' 기준임을 첫 문장에 명시하라.\n"
        "4) 투자 조언이나 확정적 표현 금지, '참고용' 뉘앙스 유지."
    )
    user_msg = json.dumps({
        "question": question,
        "snapshot": {
            "company": payload["company"],
            "ticker": payload["ticker"],
            "market": payload.get("market"),
            "as_of": payload["as_of"],
            "last_close": payload["last_close"],
            "last_trading_value": payload["last_trading_value"],
            "rsi_14": payload.get("last_rsi_14"),
            "ma_20": payload.get("last_ma_20"),
            "ma_50": payload.get("last_ma_50"),
            "ma_200": payload.get("last_ma_200"),
            "high_52w": payload.get("high_52w"),
            "low_52w": payload.get("low_52w"),
        }
    }, ensure_ascii=False)

    commentary = clova_call(
        [{"role":"system","content":sys_msg},{"role":"user","content":user_msg}],
        max_tokens=600,
        api_key=api_key,
        request_id=request_id
    )

    title = f"**{payload['company']} 리포트 (as_of={payload['as_of']})**"
    return f"{title}\n\n{numeric_section}\n\n---\n### 해석/논평\n{commentary}"

def gather_company_snapshot(conn, company: str, recent_days: int = 10) -> dict:
    # 1 회사명 → 티커/시장/섹터 등
    info = pd.read_sql_query(
        "SELECT ticker, market, sector, industry, market_cap, beta, trailing_pe, forward_pe, price_to_book, dividend_yield "
        "FROM stock_info WHERE company=? LIMIT 1",
        conn, params=(company,)
    )
    if info.empty:
        return {"error": f"'{company}' 회사 정보를 찾을 수 없습니다."}
    row_i = info.iloc[0]
    ticker = row_i["ticker"]

    # 2 최신 10영업일 시세
    dp = pd.read_sql_query(
        "SELECT date, open, high, low, COALESCE(adj_close, close) AS close, volume, trading_value, ma_20, ma_50, ma_200, rsi_14, high_52w, low_52w "
        "FROM daily_prices WHERE ticker=? ORDER BY date DESC LIMIT ?",
        conn, params=(ticker, recent_days)
    )
    if dp.empty:
        return {"error": f"'{company}'의 일별 시세가 없습니다.", "ticker": ticker}

    # as-of (가장 최근 행)
    as_of = dp.iloc[0]["date"]
    last_close = float(dp.iloc[0]["close"])
    # 거래대금: 값 없으면 close*volume으로 추정
    last_tv = dp.iloc[0]["trading_value"]
    if pd.isna(last_tv):
        last_tv = float(dp.iloc[0]["close"]) * float(dp.iloc[0]["volume"])

    # 보기좋게 포맷한 최근 10영업일 테이블(문자열)
    recent10 = dp.copy()
    recent10["trading_value_est"] = recent10["trading_value"].fillna(recent10["close"] * recent10["volume"])
    recent10["trading_value_fmt"] = recent10["trading_value_est"].apply(lambda v: _fmt_won(float(v)))
    recent10_fmt = recent10[["date","close","volume","trading_value_fmt"]]

    payload = {
        "company": company,
        "ticker": ticker,
        "market": row_i.get("market"),
        "sector": row_i.get("sector"),
        "industry": row_i.get("industry"),
        "market_cap": row_i.get("market_cap"),
        "beta": row_i.get("beta"),
        "trailing_pe": row_i.get("trailing_pe"),
        "forward_pe": row_i.get("forward_pe"),
        "price_to_book": row_i.get("price_to_book"),
        "dividend_yield": row_i.get("dividend_yield"),
        "as_of": as_of,
        "last_close": last_close,
        "last_trading_value": float(last_tv),
        "last_ma_20": recent10.iloc[0].get("ma_20"),
        "last_ma_50": recent10.iloc[0].get("ma_50"),
        "last_ma_200": recent10.iloc[0].get("ma_200"),
        "last_rsi_14": recent10.iloc[0].get("rsi_14"),
        "high_52w": recent10.iloc[0].get("high_52w"),
        "low_52w": recent10.iloc[0].get("low_52w"),
        "recent10": recent10_fmt.to_dict("records"),
    }
    return payload



def handle_gainers_count(conn, question, parsed, api_key, request_id):
    date   = parsed.get("date")
    market = parsed.get("market")
    if not date:
        return final_answer(question, {"intent":"gainers_count","date":None,"rows":[]}, api_key, request_id)
    if market:
        sql = (
            "SELECT COUNT(*) AS cnt "
            "FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date=? AND si.market=? AND dp.daily_change > 0"
        )
        df = pd.read_sql_query(sql, conn, params=(date, market))
    else:
        df = pd.read_sql_query(
            "SELECT COUNT(*) AS cnt FROM daily_prices WHERE date=? AND daily_change > 0",
            conn, params=(date,)
        )
    cnt = int(df.iloc[0]["cnt"]) if not df.empty else 0
    return final_answer(question, {"intent":"gainers_count","date":date,"market":market or "전체 시장","count":cnt}, api_key, request_id)


def handle_top_gainers(conn, question, parsed, api_key, request_id):
    date   = parsed.get("date")
    n      = parsed.get("n") or 10
    market = parsed.get("market")
    if not date:
        return final_answer(question, {"intent":"top_gainers","date":None,"rows":[]}, api_key, request_id)

    if market:
        sql = (
            "SELECT dp.company, dp.ticker, dp.daily_change "
            "FROM daily_prices dp JOIN stock_info si USING(ticker) "
            "WHERE dp.date=? AND si.market=? AND dp.daily_change IS NOT NULL "
            "ORDER BY dp.daily_change DESC LIMIT ?"
        )
        df = pd.read_sql_query(sql, conn, params=(date, market, n))
    else:
        df = pd.read_sql_query(
            "SELECT company, ticker, daily_change "
            "FROM daily_prices WHERE date=? AND daily_change IS NOT NULL "
            "ORDER BY daily_change DESC LIMIT ?",
            conn, params=(date, n)
        )
    if df.empty:
        return final_answer(question, {"intent":"top_gainers","date":date,"n":n,"rows":[]}, api_key, request_id)
    df = df.reset_index(drop=True)
    df["rank"] = df.index + 1
    rows = df[["rank","company","ticker","daily_change"]].to_dict("records")
    return final_answer(question, {"intent":"top_gainers","date":date,"n":n,"rows":rows}, api_key, request_id)


def handle_conditional_filter(conn, question, parsed, api_key, request_id):
    date   = parsed.get("date")
    market = parsed.get("market")
    if not date:
        return final_answer(question, {"intent":"conditional_filter","date":None,"rows":[]}, api_key, request_id)

    cond = extract_condition_filters(question)
    # '모두/전체/전부' 요청도 기본 10개로 제한
    n = parsed.get("n")
    if n is None and re.search(r"(모두|전부|전체)", question):
        n = 10
    if n is None:
        n = 10

    base_select = (
        "SELECT dp.company, dp.ticker, "
        "COALESCE(dp.adj_close, dp.close) AS close, "
        "dp.daily_change, dp.volume_change_ratio "
        "FROM daily_prices dp "
    )
    params = [date]
    where = ["dp.date=?"]

    if market:
        base_select += "JOIN stock_info si USING(ticker) "
        where.append("si.market=?")
        params.append(market)

    if "change_ge" in cond:
        where.append("dp.daily_change >= ?")
        params.append(cond["change_ge"])
    if "change_le" in cond:
        where.append("dp.daily_change <= ?")
        params.append(cond["change_le"])
    if "volchg_ge" in cond:
        where.append("dp.volume_change_ratio >= ?")
        params.append(cond["volchg_ge"])
    if "volchg_le" in cond:
        where.append("dp.volume_change_ratio <= ?")
        params.append(cond["volchg_le"])
    if "close_ge" in cond:
        where.append("COALESCE(dp.adj_close, dp.close) >= ?")
        params.append(cond["close_ge"])
    if "close_le" in cond:
        where.append("COALESCE(dp.adj_close, dp.close) <= ?")
        params.append(cond["close_le"])

    sql = base_select + "WHERE " + " AND ".join(where) + " ORDER BY dp.daily_change DESC, dp.volume_change_ratio DESC LIMIT ?"
    params.append(n)
    df = pd.read_sql_query(sql, conn, params=tuple(params))

    if df.empty:
        return final_answer(question, {"intent":"conditional_filter","date":date,"rows":[]}, api_key, request_id)

    df = df.reset_index(drop=True)
    df["rank"] = df.index + 1
    rows = df[["rank","company","ticker","close","daily_change","volume_change_ratio"]].to_dict("records")
    return final_answer(
        question,
        {
            "intent":"conditional_filter",
            "date": date,
            "market": market or "전체 시장",
            "n": n,
            "rows": rows
        }, 
        api_key, 
        request_id
    )


# def handle_company_report(conn, question, parsed, c2t):
def handle_company_report(conn, question, parsed, c2t, api_key, request_id):

    comp   = parsed.get("company") or parsed.get("ticker") or detect_company_from_text(conn, question)
    if not comp:
        return clarify_with_clova(
            question,
            {**parsed, "company": None},
            ["company"], False
        )
    ticker, name = resolve_ticker_by_name(conn, comp, c2t, parsed.get("market"))
    if not ticker:
        return final_answer(question, {"intent":"query_result","rows":[], "error":"종목 식별 실패"}, api_key, request_id)

    drow = pd.read_sql_query("SELECT MAX(date) AS d FROM daily_prices WHERE ticker=?", conn, params=(ticker,))
    asof = drow.iloc[0]["d"] if not drow.empty else None

    info = pd.read_sql_query(
        "SELECT market_cap, beta, trailing_pe, forward_pe, price_to_book, dividend_yield FROM stock_info WHERE ticker=? LIMIT 1",
        conn, params=(ticker,)
    )
    latest = pd.read_sql_query(
        "SELECT date, COALESCE(adj_close, close) AS close, volume, trading_value, rsi_14, ma_20, ma_50, ma_200, high_52w, low_52w "
        "FROM daily_prices WHERE ticker=? ORDER BY date DESC LIMIT 10",
        conn, params=(ticker,)
    )
    rows = []
    if asof and not latest.empty:
        last = latest.iloc[0]
        rows.append({
            "as_of": asof,
            "company": name,
            "close": float(last["close"]) if pd.notna(last["close"]) else None,
            "trading_value": float(last["trading_value"]) if pd.notna(last["trading_value"]) else None,
            "rsi_14": float(last["rsi_14"]) if pd.notna(last["rsi_14"]) else None,
            "ma_20": float(last["ma_20"]) if pd.notna(last["ma_20"]) else None,
            "ma_50": float(last["ma_50"]) if pd.notna(last["ma_50"]) else None,
            "ma_200": float(last["ma_200"]) if pd.notna(last["ma_200"]) else None,
            "high_52w": float(last["high_52w"]) if pd.notna(last["high_52w"]) else None,
            "low_52w": float(last["low_52w"]) if pd.notna(last["low_52w"]) else None,
        })
    if not info.empty:
        ii = info.iloc[0].to_dict()
        ii = {k: (float(v) if pd.notna(v) else None) for k, v in ii.items()}
        rows.append({"fundamentals": ii})
    if not latest.empty:
        recent = latest.sort_values("date", ascending=False).copy()
        recent["trading_value_fmt"] = recent["trading_value"].apply(lambda x: _fmt_won(x) if pd.notna(x) else None)
        rows.extend([
            {"date": r["date"], "close": float(r["close"]) if pd.notna(r["close"]) else None,
             "volume": int(r["volume"]) if pd.notna(r["volume"]) else None,
             "trading_value_fmt": r["trading_value_fmt"]}
            for _, r in recent.iterrows()
        ])
    return final_answer(question, {"intent":"query_result","rows": rows}, api_key, request_id)

# ─────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────
# def run(question: str):
def run(question: str, api_key: str, request_id: str):
    conn = get_conn()
    try:
        # 1) 티커 맵 로드
        c2t, t2c = load_ticker_map(conn)

        # 2) 파싱 + 기본값(최근 영업일 등) 보정
        parsed = parse_question(question, api_key=api_key, request_id=request_id)
        parsed = fill_defaults(conn, question, parsed)

        # 3) 모호성 점검 → 한 문장 재질문(결정적 원라이너 우선, 없으면 LLM 한 문장)
        need, missing, need_what = need_clarification(question, parsed)
        if need:
            one = compose_one_liner_clarify(question, parsed)
            if one:
                print(one)
                return
            print(clarify_with_clova(question, parsed, missing, need_what, api_key, request_id))
            return

        # 4) 의도별 디스패치
        intent = (parsed.get("intent") or "unknown").strip()

        if intent == "price":
            print(handle_price(conn, question, parsed, c2t, api_key, request_id)); return
        if intent == "company_metric":
            print(handle_company_metric(conn, question, parsed, c2t, api_key, request_id)); return
        if intent == "volume_top":
            print(handle_volume_top(conn, question, parsed, api_key, request_id)); return
        if intent == "trading_value_total":
            print(handle_trading_value_total(conn, question, parsed, api_key, request_id)); return
        if intent == "volume_increase":
            print(handle_volume_increase(conn, question, parsed, api_key, request_id)); return
        if intent == "ma_breakout":
            print(handle_ma_breakout(conn, question, parsed, api_key, request_id)); return
        if intent == "index_price":
            print(handle_index_price(conn, question, parsed, api_key, request_id)); return
        if intent == "rsi_over":
            print(handle_rsi(conn, question, parsed, over=True, api_key=api_key, request_id=request_id)); return
        if intent == "rsi_under":
            print(handle_rsi(conn, question, parsed, over=False, api_key=api_key, request_id=request_id)); return
        if intent == "market_cap_top":
            print(handle_market_cap_top(conn, question, parsed, api_key, request_id)); return
        if intent == "gainers_count":
            print(handle_gainers_count(conn, question, parsed, api_key, request_id)); return
        if intent == "top_gainers":
            print(handle_top_gainers(conn, question, parsed, api_key, request_id)); return
        if intent == "traded_count":
            print(handle_traded_count(conn, question, parsed, api_key, request_id)); return
        if intent == "conditional_filter":
            print(handle_conditional_filter(conn, question, parsed, api_key, request_id)); return
        if intent == "ma_relative":
            print(handle_ma_relative(conn, question, parsed, api_key, request_id)); return
        if intent == "bollinger_touch":
            print(handle_bollinger_touch(conn, question, parsed, api_key, request_id)); return
        if intent == "ma_cross":
            print(handle_ma_cross(conn, question, parsed, api_key, request_id)); return
        if intent == "top_by_price":
            print(handle_top_by_price(conn, question, parsed, api_key, request_id)); return
        if intent == "index_compare":
            print(handle_index_compare(conn, question, parsed, api_key, request_id)); return
        if intent == "compare_close":
            print(handle_compare_close(conn, question, parsed, c2t, api_key, request_id)); return
        if intent == "company_rank":
            print(handle_company_rank(conn, question, parsed, c2t, api_key, request_id)); return
        if intent == "company_vs_market_avg":
            print(handle_company_vs_market_avg(conn, question, parsed, c2t, api_key, request_id)); return
        if intent == "company_report":
            print(handle_company_report(conn, question, parsed, c2t, api_key, request_id)); return

        # 5) NL→SQL 자유 질의 폴백
        sql = nl2sql(question, api_key=api_key, request_id=request_id)
        if sql:
            try:
                df = pd.read_sql_query(sql, conn)
                payload = {
                    "intent": "query_result",
                    "question": question,
                    "rows": df.head(100).to_dict("records")
                }
                print(final_answer(question, payload, api_key, request_id))
                return
            except Exception:
                pass

        # 6) 최종 폴백 (아무 의도도 못 잡은 경우)
        print(final_answer(question, {"intent":"unknown","error":"질의를 이해하지 못했습니다."}, api_key, request_id))
    finally:
        try:
            conn.close()
        except Exception:
            pass

    # 4 unknown → LLM 자연어 답변
    fallback = clova_call(
        [
            {"role": "system", "content": "너는 사용자의 어떤 한국어 질문에도 친절하고 정확하게 자연어로 대답해주는 AI 비서야."},
            {"role": "user", "content": question}
        ],
        max_tokens=512,
        api_key=api_key,
        request_id=request_id
    )
    print(fallback)




# flask 넘겨주는 함수 
def run_and_capture(question: str, api_key: str, request_id: str) -> str:
    import io, sys
    buffer = io.StringIO()
    sys_stdout = sys.stdout
    try:
        sys.stdout = buffer
        run(question, api_key=api_key, request_id=request_id)
        sys.stdout = sys_stdout
        return buffer.getvalue().strip()
    except Exception as e:
        sys.stdout = sys_stdout
        return f"오류 발생: {str(e)}"




if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "2024-10-15 거래량 기준 상위 10개 종목은?"
    print(f"[질문] {q}")
    run(q)