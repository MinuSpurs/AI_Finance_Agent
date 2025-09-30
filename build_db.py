ximport os
import json
import sqlite3
import yfinance as yf
import pandas as pd
import time
from datetime import datetime, timedelta

# --- 설정 부분 ---
DB_PATH = "stock_data.db"
TICKER_JSON_PATH = "stock_codes.json"
START_DATE = "2024-01-01"
END_DATE = "2025-07-29"
ERROR_LOG_FILE = "error.log"

# --- 함수 정의 ---
def log_error(ticker, error):
    """에러 로그를 파일에 기록하는 함수"""
    with open(ERROR_LOG_FILE, "a") as f:
        f.write(f"{ticker}\n") 
    print(f"오류 발생: {ticker} ({error}) - 로그 기록")

def calculate_rsi(series, window=14):
    """RSI(상대강도지수)를 계산하는 함수"""
    delta = series.diff(1)
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def create_database_tables(conn):
    """데이터베이스 테이블을 생성하는 함수"""
    cur = conn.cursor()
    # 종목 정보를 저장할 테이블
    cur.execute("""
    CREATE TABLE IF NOT EXISTS stock_info (
        ticker TEXT PRIMARY KEY,
        company TEXT,
        market TEXT,
        sector TEXT,
        industry TEXT,
        market_cap REAL,
        beta REAL,
        trailing_pe REAL,
        forward_pe REAL,
        price_to_book REAL,
        dividend_yield REAL
    )
    """)
    # 일별 가격 정보를 저장할 테이블 (분석용 컬럼 대거 추가)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS daily_prices (
        date TEXT,
        ticker TEXT,
        company TEXT, 
        open REAL,
        high REAL,
        low REAL,
        close REAL,
        adj_close REAL,
        volume INTEGER,
        trading_value REAL,
        daily_change REAL,
        volume_change_ratio REAL,
        ma_20 REAL,
        ma_50 REAL,
        ma_200 REAL,
        rsi_14 REAL,
        high_52w REAL,
        low_52w REAL,
        decline_from_52w_high REAL,
        volume_ratio_ma20 REAL,
        volume_ratio_ma50 REAL,
        PRIMARY KEY (date, ticker)
    )
    """)
    # --- ✨ 신규 테이블: 시장 지수 ---
    cur.execute("""
    CREATE TABLE IF NOT EXISTS market_indices (
        date TEXT,
        index_name TEXT,
        close REAL,
        open REAL,
        high REAL,
        low REAL,
        volume INTEGER,
        daily_change REAL,
        PRIMARY KEY (date, index_name)
    )
    """)

    cur.execute("PRAGMA table_info(daily_prices)")
    _cols = [r[1] for r in cur.fetchall()]
    if 'adj_close' not in _cols:
        cur.execute("ALTER TABLE daily_prices ADD COLUMN adj_close REAL")
    conn.commit()

def collect_and_store_data(ticker_map_to_process, conn):
    """주어진 종목 맵에 대해 데이터를 수집하고 저장하는 메인 함수"""
    total_tickers = len(ticker_map_to_process)
    cur = conn.cursor()
    
    fetch_start_date = (datetime.strptime(START_DATE, "%Y-%m-%d") - timedelta(days=365)).strftime("%Y-%m-%d")
    fetch_end_date = (datetime.strptime(END_DATE, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

    for i, (company, ticker) in enumerate(ticker_map_to_process.items()):
        print(f"🔄 [{i+1}/{total_tickers}] 처리 중: {company} ({ticker})")
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            market = 'KOSPI' if ticker.endswith('.KS') else 'KOSDAQ' if ticker.endswith('.KQ') else 'ETC'
            
            cur.execute("""
                INSERT OR REPLACE INTO stock_info 
                (ticker, company, market, sector, industry, market_cap, beta, trailing_pe, forward_pe, price_to_book, dividend_yield)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ticker, company, market, info.get('sector'), info.get('industry'), info.get('marketCap'),
                info.get('beta'), info.get('trailingPE'), info.get('forwardPE'),
                info.get('priceToBook'), info.get('dividendYield')
            ))

            hist_df = stock.history(start=fetch_start_date, end=fetch_end_date, auto_adjust=False)
            if hist_df.empty:
                print(f"데이터 없음: {company}")
                continue

            # Map adjusted close (수정종가) 먼저 정의
            if 'Adj Close' in hist_df.columns:
                hist_df['adj_close'] = hist_df['Adj Close']
            else:
                hist_df['adj_close'] = pd.NA
            # 수정종가가 없으면 종가로 대체하여 계산
            adj = hist_df['adj_close'].fillna(hist_df['Close'])

            # --- ✨ 기술적/분석용 지표 일괄 계산 (모두 '수정종가' 기준) ---
            hist_df['trading_value'] = adj * hist_df['Volume']
            # NOTE: pandas FutureWarning 대응 - pct_change 기본 fill_method='pad' 폐지 예정. 명시적으로 fill_method=None 사용.
            hist_df['daily_change'] = adj.pct_change(fill_method=None) * 100
            hist_df['volume_change_ratio'] = hist_df['Volume'].pct_change(fill_method=None) * 100
            hist_df['ma_20'] = adj.rolling(window=20).mean()
            hist_df['ma_50'] = adj.rolling(window=50).mean()
            hist_df['ma_200'] = adj.rolling(window=200).mean()
            hist_df['rsi_14'] = calculate_rsi(adj, window=14)

            # 52주 고저도 수정종가 기준으로 계산
            hist_df['high_52w'] = adj.rolling(window=252, min_periods=1).max()
            hist_df['low_52w'] = adj.rolling(window=252, min_periods=1).min()
            hist_df['decline_from_52w_high'] = (adj / hist_df['high_52w'] - 1) * 100

            volume_ma20 = hist_df['Volume'].rolling(window=20).mean()
            volume_ma50 = hist_df['Volume'].rolling(window=50).mean()
            hist_df['volume_ratio_ma20'] = hist_df['Volume'] / volume_ma20
            hist_df['volume_ratio_ma50'] = hist_df['Volume'] / volume_ma50
            # ------------------------------------

            target_df = hist_df.loc[START_DATE:END_DATE]
            for date, row in target_df.iterrows():
                if pd.notna(row['Close']):
                    vol = int(row['Volume']) if pd.notna(row['Volume']) else None
                    cur.execute("""
                        INSERT OR REPLACE INTO daily_prices 
                        (date, ticker, company, open, high, low, close, adj_close, volume, trading_value, daily_change, volume_change_ratio, ma_20, ma_50, ma_200, rsi_14, high_52w, low_52w, decline_from_52w_high, volume_ratio_ma20, volume_ratio_ma50)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        date.strftime('%Y-%m-%d'), ticker, company, row['Open'], row['High'], row['Low'], row['Close'],
                        row['adj_close'], vol, row['trading_value'], row['daily_change'], row['volume_change_ratio'],
                        row['ma_20'], row['ma_50'], row['ma_200'], row['rsi_14'],
                        row['high_52w'], row['low_52w'], row['decline_from_52w_high'],
                        row['volume_ratio_ma20'], row['volume_ratio_ma50']
                    ))
            conn.commit()
            print(f"저장 완료: {company}")

        except Exception as e:
            log_error(ticker, e)
            conn.rollback()
        
        finally:
            time.sleep(1)

def collect_market_indices(conn):
    """KOSPI, KOSDAQ 시장 지수 데이터를 수집하는 함수"""
    print("\n---  시장 지수 데이터 수집 시작 ---")
    cur = conn.cursor()
    indices = {'KOSPI': '^KS11', 'KOSDAQ': '^KQ11'}
    
    fetch_start_date = (datetime.strptime(START_DATE, "%Y-%m-%d") - timedelta(days=5)).strftime("%Y-%m-%d")
    fetch_end_date = (datetime.strptime(END_DATE, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

    for name, ticker in indices.items():
        try:
            print(f"🔄 처리 중: {name} ({ticker})")
            hist_df = yf.Ticker(ticker).history(start=fetch_start_date, end=fetch_end_date)
            hist_df['daily_change'] = hist_df['Close'].pct_change(fill_method=None) * 100
            
            target_df = hist_df.loc[START_DATE:END_DATE]
            for date, row in target_df.iterrows():
                cur.execute("""
                    INSERT OR REPLACE INTO market_indices (date, index_name, close, open, high, low, volume, daily_change)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    date.strftime('%Y-%m-%d'), name, row['Close'], row['Open'], row['High'], row['Low'], int(row['Volume']), row['daily_change']
                ))
            conn.commit()
            print(f"저장 완료: {name}")
        except Exception as e:
            print(f"오류 발생: {name} ({e})")
        finally:
            time.sleep(1)
    print("--- 시장 지수 데이터 수집 완료 ---\n")

# --- 메인 실행 로직 ---
if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    create_database_tables(conn)
    
    try:
        with open(TICKER_JSON_PATH, "r", encoding='utf-8') as f:
            full_ticker_map = json.load(f)
    except FileNotFoundError:
        print(f"오류: '{TICKER_JSON_PATH}' 파일을 찾을 수 없습니다.")
        exit()

    if os.path.exists(ERROR_LOG_FILE):
        os.remove(ERROR_LOG_FILE)
    print("--- 1차 데이터 수집 시작 ---")
    collect_and_store_data(full_ticker_map, conn)
    print("--- 1차 데이터 수집 완료 ---\n")

    if os.path.exists(ERROR_LOG_FILE):
        print("--- 오류 종목 재시도 시작 ---")
        with open(ERROR_LOG_FILE, 'r') as f:
            failed_tickers = [line.strip() for line in f.readlines()]
        failed_ticker_map = {company: ticker for company, ticker in full_ticker_map.items() if ticker in failed_tickers}
        if failed_ticker_map:
            os.remove(ERROR_LOG_FILE)
            collect_and_store_data(failed_ticker_map, conn)
            print("--- 오류 종목 재시도 완료 ---")
        else:
            print("--- 재시도할 오류 종목이 없습니다. ---")
    else:
        print("--- 모든 종목이 오류 없이 수집되었습니다. ---")

    # --- ✨ 시장 지수 수집 단계 추가 ---
    collect_market_indices(conn)

    conn.close()
    print("\n모든 작업이 완료되었습니다.")
