import io
import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# CONFIGURACIÓN DE LOGGING, PRUEBA Y PORTAFOLIO
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stock_tracker")

USE_TEST_UNIVERSE = False
TEST_TICKERS = ["OKTA", "CODI", "ONC", "PUBM", "ROIV", "ANET", "FTNT", "TK", "CRWD", "BB", "MGNI", "MSGE", "FRO", "ATEX", "ECO", "DHT"]

# Variable de entorno obtenida desde los Secrets de GitHub Actions
GOOGLE_SHEETS_MOVIMIENTOS_URL = os.getenv("MOVIMIENTOS_CSV_URL", "").strip()

# --- TICKERS DE RESPALDO (SE USAN SI FALLA LA CONEXIÓN O NO HAY URL CONFIGURADA) ---
PORTFOLIO_ALWAYS_INCLUDE_FALLBACK = ["AAPL"]

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "").strip()
FINNHUB_PAUSE_SEC = 1.1

# ==============================================================================
# 1. MAPEO SECTORIAL
# ==============================================================================
INDUSTRY_OR_SECTOR_ETF_MAP = {
    "Semiconductors": "SMH",
    "Semiconductor Equipment & Materials": "SMH",
    "Biotechnology": "XBI",
    "Oil & Gas E&P": "XOP",
    "Oil & Gas Equipment & Services": "OIH",
    "Banks - Regional": "KRE",
    "Aerospace & Defense": "ITA",
    "Solar": "TAN",
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Industrials": "XLI",
    "Energy": "XLE",
    "Basic Materials": "XLB",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}

# ==============================================================================
# 2. FUNCIONES DE DESCARGA Y PORTAFOLIO DINÁMICO
# ==============================================================================
def get_portfolio_active_tickers():
    """
    Descarga el CSV de la pestaña Movimientos desde Google Sheets (vía URL de Secret)
    y calcula qué tickers tienen actualmente una cantidad neta mayor a 0 (Cantidad > 0).
    Si no existe la URL o falla la conexión, aplica la lista manual de respaldo.
    """
    if not GOOGLE_SHEETS_MOVIMIENTOS_URL:
        logger.info(
            "URL de Google Sheets no configurada. Usando lista manual de respaldo: %s",
            PORTFOLIO_ALWAYS_INCLUDE_FALLBACK,
        )
        return [t.strip().upper().replace(".", "-") for t in PORTFOLIO_ALWAYS_INCLUDE_FALLBACK]

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(GOOGLE_SHEETS_MOVIMIENTOS_URL, headers=headers, timeout=15)
        resp.raise_for_status()

        df_mov = pd.read_csv(io.StringIO(resp.text))
        df_mov.columns = [str(c).strip().lower() for c in df_mov.columns]

        col_mov = next((c for c in df_mov.columns if "movimiento" in c or "tipo" in c), None)
        col_ticker = next((c for c in df_mov.columns if "ticker" in c), None)
        col_titulos = next((c for c in df_mov.columns if "título" in c or "titulo" in c or "cantidad" in c), None)

        if not col_mov or not col_ticker or not col_titulos:
            logger.warning(
                "No se encontraron las columnas necesarias en el CSV de Movimientos. Aplicando lista manual de respaldo."
            )
            return [t.strip().upper().replace(".", "-") for t in PORTFOLIO_ALWAYS_INCLUDE_FALLBACK]

        active_tickers = set()
        for ticker, grp in df_mov.groupby(col_ticker):
            ticker_str = str(ticker).strip().upper().replace(".", "-")
            if not ticker_str or ticker_str == "NAN":
                continue

            net_qty = 0.0
            for _, row in grp.iterrows():
                tipo = str(row[col_mov]).strip().lower()
                try:
                    qty = abs(float(row[col_titulos]))
                except (ValueError, TypeError):
                    continue

                if "compra" in tipo:
                    net_qty += qty
                elif "venta" in tipo:
                    net_qty -= qty
                    if net_qty <= 1e-5:
                        net_qty = 0.0

            if net_qty > 1e-5:
                active_tickers.add(ticker_str)

        active_list = sorted(active_tickers)
        if active_list:
            logger.info("Portafolio activo detectado dinámicamente (%d tickers): %s", len(active_list), active_list)
            return active_list
        else:
            logger.info("No se encontraron posiciones activas (>0) en Google Sheets. Usando lista manual de respaldo.")
            return [t.strip().upper().replace(".", "-") for t in PORTFOLIO_ALWAYS_INCLUDE_FALLBACK]

    except Exception as e:
        logger.error(
            "Error al obtener portafolio desde Google Sheets: %s. Aplicando lista manual de respaldo.",
            e,
        )
        return [t.strip().upper().replace(".", "-") for t in PORTFOLIO_ALWAYS_INCLUDE_FALLBACK]

def get_tickers():
    portfolio_tickers = get_portfolio_active_tickers()

    if USE_TEST_UNIVERSE:
        clean_test = sorted({t.strip().upper().replace(".", "-") for t in TEST_TICKERS + portfolio_tickers if t and t.strip()})
        logger.info("Modo PRUEBA activo: usando %d tickers (%s)", len(clean_test), clean_test)
        return clean_test, set(portfolio_tickers)

    try:
        url = "https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/main/all/all_tickers.txt"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        raw_tickers = [t.strip().upper().replace(".", "-") for t in resp.text.splitlines()]
        clean_tickers = set({t for t in raw_tickers if t and t.replace("-", "").isalpha() and len(t) <= 6})

        # Asegurar inclusión de los tickers del portafolio activo (o fallback)
        clean_tickers.update(portfolio_tickers)

        sorted_tickers = sorted(clean_tickers)
        logger.info("Tickers cargados (incluye portafolio activo): %d", len(sorted_tickers))
        return sorted_tickers, set(portfolio_tickers)
    except Exception as e:
        logger.error("Error descargando lista general de tickers: %s", e)
        fallback_set = set(portfolio_tickers)
        return sorted(fallback_set), fallback_set

def download_single_batch(batch, retries=2, retry_wait=12):
    for attempt in range(retries + 1):
        try:
            df = yf.download(batch, period="2y", group_by="ticker", auto_adjust=True, prepost=False,threads=False, progress=False)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            if attempt == retries:
                logger.error("Error definitivo en lote: %s", e)
        if attempt < retries:
            time.sleep(retry_wait * (attempt + 1))
    return pd.DataFrame()

def download_priority_benchmarks():
    ref_etfs = sorted(set(INDUSTRY_OR_SECTOR_ETF_MAP.values()))
    benchmarks = sorted(set(["SPY"] + ref_etfs))
    df_bench = download_single_batch(benchmarks, retries=3, retry_wait=10)
    if df_bench.empty or not isinstance(df_bench.columns, pd.MultiIndex):
        df_spy = download_single_batch(["SPY"], retries=3, retry_wait=12)
        return df_spy if not df_spy.empty else pd.DataFrame()
    return df_bench

def download_in_batches(tickers, batch_size=200, pause_sec=4):
    df_bench = download_priority_benchmarks()
    if df_bench.empty:
        return pd.DataFrame()

    ref_etfs = set(INDUSTRY_OR_SECTOR_ETF_MAP.values())
    excluded = {"SPY"} | ref_etfs
    remaining_tickers = [t for t in sorted(set(tickers)) if t not in excluded]

    frames = [df_bench]
    total_batches = (len(remaining_tickers) + batch_size - 1) // batch_size

    for idx in range(0, len(remaining_tickers), batch_size):
        batch = remaining_tickers[idx : idx + batch_size]
        df_batch = download_single_batch(batch, retries=2, retry_wait=12)
        if not df_batch.empty:
            frames.append(df_batch)
        if (idx // batch_size + 1) < total_batches and pause_sec > 0:
            time.sleep(pause_sec)

    combined = pd.concat(frames, axis=1)
    return combined.loc[:, ~combined.columns.duplicated()]

# ==============================================================================
# 3. CÁLCULOS TÉCNICOS Y OLS
# ==============================================================================
def calc_period_return(close_series, lookback=252):
    s = close_series.dropna()
    if len(s) <= lookback:
        return None
    prev_val = float(s.iloc[-lookback - 1])
    curr_val = float(s.iloc[-1])
    if prev_val <= 0:
        return None
    return (curr_val - prev_val) / prev_val

def ols_slope_normalized_window(close_series, n_bars, offset=0):
    s = close_series.dropna()
    if offset > 0:
        s = s.iloc[:-offset]
    sub = s.tail(n_bars)
    if len(sub) < max(5, n_bars // 2):
        return np.nan
    y = sub.to_numpy(dtype=float)
    x = np.arange(len(y), dtype=float)
    slope, _ = np.polyfit(x, y, 1)
    base = y[0] if y[0] != 0 else np.nan
    return float(slope / base) if pd.notna(base) else np.nan

def up_down_volume_ratio(df_ohlcv, n_bars=25):
    sub = df_ohlcv[["Close", "Volume"]].dropna().tail(n_bars + 1)
    if len(sub) < 2:
        return np.nan
    diff = sub["Close"].diff().iloc[1:]
    vol = sub["Volume"].iloc[1:]
    up_vol = float(vol[diff > 0].sum())
    down_vol = float(vol[diff < 0].sum())
    if down_vol <= 0:
        return np.nan
    return round(up_vol / down_vol, 4)

META_CACHE_FILE = "meta_cache.csv"


def load_meta_cache():
    """Carga la caché local de metadatos (Nombre, Sector, Industria, MarketCap)."""
    if not os.path.exists(META_CACHE_FILE):
        return {}
    try:
        df = pd.read_csv(META_CACHE_FILE)
        cache = {}
        for _, row in df.iterrows():
            t = str(row.get("Ticker", "")).strip().upper()
            if not t:
                continue
            sector = str(row.get("Sector", "Unknown")).strip()
            industry = str(row.get("Industria", "Unknown")).strip()
            mc = pd.to_numeric(row.get("MarketCap"), errors="coerce")
            cache[t] = {
                "Nombre": str(row.get("Nombre", t)).strip() or t,
                "Sector": sector if sector and sector.lower() != "nan" else "Unknown",
                "Industria": industry if industry and industry.lower() != "nan" else "Unknown",
                "MarketCap": float(mc) if pd.notna(mc) else np.nan,
            }
        logger.info("Caché de metadatos cargada: %d tickers desde %s", len(cache), META_CACHE_FILE)
        return cache
    except Exception as e:
        logger.warning("No se pudo leer %s (%s). Se iniciará caché vacía.", META_CACHE_FILE, e)
        return {}


def save_meta_cache(cache):
    """Guarda la caché actualizada en CSV."""
    if not cache:
        return
    rows = [
        {
            "Ticker": t,
            "Nombre": d["Nombre"],
            "Sector": d["Sector"],
            "Industria": d["Industria"],
            "MarketCap": d["MarketCap"] if pd.notna(d["MarketCap"]) else "",
        }
        for t, d in sorted(cache.items())
    ]
    pd.DataFrame(rows).to_csv(META_CACHE_FILE, index=False, encoding="utf-8-sig")
    logger.info("Caché de metadatos guardada: %d tickers en %s", len(rows), META_CACHE_FILE)


def get_asset_meta(ticker, meta_cache):
    """
    1. Si el ticker ya está en caché con Sector e Industria válidos, lo devuelve directo.
    2. Si es nuevo o tenía 'Unknown', consulta yfinance .info y registra el error si falla.
    """
    t = str(ticker).strip().upper()
    cached = meta_cache.get(t)

    if cached and cached["Sector"] != "Unknown" and cached["Industria"] != "Unknown":
        return (
            cached["Nombre"],
            cached["Sector"],
            cached["Industria"],
            cached["MarketCap"],
            False,
        )

    try:
        info = yf.Ticker(t).info
        name = info.get("shortName") or info.get("longName") or t
        sector = info.get("sector") or "Unknown"
        industry = info.get("industry") or "Unknown"
        market_cap = info.get("marketCap")
        market_cap = float(market_cap) if market_cap is not None else np.nan

        if sector != "Unknown" or industry != "Unknown" or pd.notna(market_cap):
            meta_cache[t] = {
                "Nombre": name,
                "Sector": sector,
                "Industria": industry,
                "MarketCap": market_cap,
            }
        else:
            logger.warning("Metadatos vacíos ('Unknown') en .info para %s", t)

        return name, sector, industry, market_cap, True
    except Exception as e:
        logger.warning("Fallo .info para %s: %s", t, e)
        return t, "Unknown", "Unknown", np.nan, True

# ==============================================================================
# 4. MODELO DE SCORING TÉCNICO
# ==============================================================================
def calc_score_aceleracion_secuencial(m0, m1, m2, m3, ar):
    if pd.isna(m0) or pd.isna(ar) or ar <= 0.0:
        return 0.0
    if pd.notna(m1) and pd.notna(m2) and pd.notna(m3) and m0 > m1 > m2 > m3 > 0:
        return 25.0
    if pd.notna(m1) and pd.notna(m2) and m0 > m1 > m2 and m0 > 0:
        return 20.0
    if pd.notna(m1) and m0 > m1:
        return 15.0 if 1.00 <= ar <= 2.00 else 12.0
    if 0.50 <= ar < 1.00:
        return 10.0
    if 0.00 < ar < 0.50:
        return 5.0
    return 0.0

def calc_score_timing_breakdown(ud_ratio, rvol_3d_20d, dist_sma50):
    if pd.isna(ud_ratio) or ud_ratio <= 1.00:
        score_ud = 0.0
    elif ud_ratio >= 2.00:
        score_ud = 11.0
    elif 1.50 <= ud_ratio < 2.00:
        score_ud = 8.0
    elif 1.20 <= ud_ratio < 1.50:
        score_ud = 5.0
    else:
        score_ud = 2.0

    if pd.isna(rvol_3d_20d) or rvol_3d_20d < 0.80:
        score_rvol = 0.0
    elif 1.10 <= rvol_3d_20d <= 1.80:
        score_rvol = 4.0
    elif 0.80 <= rvol_3d_20d < 1.10:
        score_rvol = 2.0
    else:
        score_rvol = 2.0 if (pd.notna(ud_ratio) and ud_ratio > 1.20) else 1.0

    dist_pct = dist_sma50 * 100.0 if pd.notna(dist_sma50) else -999.0
    if 0.1 <= dist_pct <= 3.0:
        score_dist = 10.0
    elif 3.0 < dist_pct <= 6.0:
        score_dist = 7.0
    elif 6.0 < dist_pct <= 10.0:
        score_dist = 3.0
    else:
        score_dist = 0.0

    return score_ud, score_rvol, score_dist, round(score_ud + score_rvol + score_dist, 1)

def calc_score_rs_breakdown(rs_vs_spy, rank_ind):
    if pd.isna(rs_vs_spy) or rs_vs_spy <= 0.00:
        score_spy = 0.0
    elif rs_vs_spy >= 0.75:
        score_spy = 20.0
    elif 0.50 <= rs_vs_spy < 0.75:
        score_spy = 15.0
    elif 0.25 <= rs_vs_spy < 0.50:
        score_spy = 10.0
    else:
        score_spy = 5.0

    score_ind = 0.0
    if pd.notna(rank_ind) and rank_ind != "":
        try:
            if 1 <= int(rank_ind) <= 3:
                score_ind = 5.0
        except ValueError:
            pass

    return score_spy, score_ind, round(score_spy + score_ind, 1)

# ==============================================================================
# 5. EARNINGS (Q0 A Q-3)
# ==============================================================================
def _empty_earnings_result_multi_q(reason):
    res = {"Score Earnings Exp": 0.0, "Score Earnings Acel": 0.0}
    for q_label in ["Q0", "Q-1", "Q-2", "Q-3"]:
        res[f"Est. EPS {q_label}"] = "N/D"
        res[f"EPS Real {q_label}"] = "N/D"
        res[f"Sorpresa {q_label} (%)"] = "N/D"
    res["EPS YoY Q0 (%)"] = "N/D"
    return res

def _fetch_finnhub_earnings(ticker, api_key, retries=2):
    symbol_fh = ticker.replace("-", ".")
    url = "https://finnhub.io/api/v1/stock/earnings"
    params = {"symbol": symbol_fh, "token": api_key}
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                time.sleep(3 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, list) and len(payload) > 0:
                sorted_items = sorted(payload, key=lambda x: str(x.get("period") or x.get("date") or ""), reverse=True)
                return [{"actual": float(item.get("actual")) if item.get("actual") is not None else np.nan,
                         "estimate": float(item.get("estimate")) if item.get("estimate") is not None else np.nan}
                        for item in sorted_items]
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None

def _fetch_yfinance_earnings_fallback(ticker):
    try:
        tk = yf.Ticker(ticker)
        ed = tk.earnings_dates
        if ed is None or ed.empty or "Reported EPS" not in ed.columns:
            return None
        df_rep = ed[ed["Reported EPS"].notna()].sort_index(ascending=False)
        est_col = "EPS Estimate" if "EPS Estimate" in df_rep.columns else None
        records = []
        for _, row in df_rep.iterrows():
            act = row["Reported EPS"]
            est = row[est_col] if est_col else np.nan
            records.append({"actual": float(act) if pd.notna(act) else np.nan,
                            "estimate": float(est) if pd.notna(est) else np.nan})
        return records if records else None
    except Exception:
        return None

def evaluate_ticker_earnings_multi_q(ticker):
    quarters = None
    if FINNHUB_API_KEY:
        quarters = _fetch_finnhub_earnings(ticker, FINNHUB_API_KEY)
        time.sleep(FINNHUB_PAUSE_SEC)
    if not quarters:
        quarters = _fetch_yfinance_earnings_fallback(ticker)
    if not quarters:
        return _empty_earnings_result_multi_q("sin datos")

    res = {}
    q_labels = ["Q0", "Q-1", "Q-2", "Q-3"]
    for i, q_label in enumerate(q_labels):
        if i < len(quarters):
            act = quarters[i]["actual"]
            est = quarters[i]["estimate"]
            res[f"Est. EPS {q_label}"] = round(est, 4) if pd.notna(est) else "N/D"
            res[f"EPS Real {q_label}"] = round(act, 4) if pd.notna(act) else "N/D"
            if pd.notna(act) and pd.notna(est) and abs(est) > 0:
                surp = (act - est) / abs(est)
                res[f"Sorpresa {q_label} (%)"] = round(surp * 100.0, 2)
            else:
                res[f"Sorpresa {q_label} (%)"] = "N/D"
        else:
            res[f"Est. EPS {q_label}"] = "N/D"
            res[f"EPS Real {q_label}"] = "N/D"
            res[f"Sorpresa {q_label} (%)"] = "N/D"

    if len(quarters) >= 5 and pd.notna(quarters[0]["actual"]) and pd.notna(quarters[4]["actual"]):
        denom = abs(quarters[4]["actual"])
        if denom > 0:
            g_q0 = (quarters[0]["actual"] - quarters[4]["actual"]) / denom
            res["EPS YoY Q0 (%)"] = round(g_q0 * 100.0, 2)
        else:
            res["EPS YoY Q0 (%)"] = "N/D"
    else:
        res["EPS YoY Q0 (%)"] = "N/D"

    score_acel = 12.5 if res["EPS YoY Q0 (%)"] != "N/D" and res["EPS YoY Q0 (%)"] >= 20.0 else 6.0
    score_exp = 12.5 if res["Sorpresa Q0 (%)"] != "N/D" and res["Sorpresa Q0 (%)"] >= 5.0 else 5.0

    res["Score Earnings Exp"] = score_exp
    res["Score Earnings Acel"] = score_acel
    return res

# ==============================================================================
# 6. MOTOR PRINCIPAL
# ==============================================================================
def scan_market():
    t0 = time.time()
    logger.info("Iniciando escáner...")
    tickers, portfolio_set = get_tickers()
    if not tickers:
        return

    data = download_in_batches(tickers, batch_size=200, pause_sec=4)
    if data.empty or not isinstance(data.columns, pd.MultiIndex):
        return

    available = set(data.columns.get_level_values(0).unique())
    if "SPY" not in available:
        return

    logger.info("Última vela diaria descargada en SPY: %s", data["SPY"]["Close"].dropna().index[-1].strftime("%Y-%m-%d"))
    spy_ret_52w = calc_period_return(data["SPY"]["Close"], lookback=252)
    spy_ret_80 = calc_period_return(data["SPY"]["Close"], lookback=80)
    
    etf_ret_80 = {}
    for etf in set(INDUSTRY_OR_SECTOR_ETF_MAP.values()):
        if etf in available:
            etf_ret_80[etf] = calc_period_return(data[etf]["Close"], lookback=80)

    candidates_pre = []

    for ticker in tickers:
        if ticker == "SPY" or ticker in INDUSTRY_OR_SECTOR_ETF_MAP.values() or ticker not in available:
            continue

        is_portfolio = ticker in portfolio_set

        try:
            df_s = data[ticker].dropna(subset=["Close"]).copy()
            df_s["Volume"] = df_s["Volume"].fillna(0)
            close = df_s["Close"]
            volume = df_s["Volume"]

            if len(close) < 50:
                continue

            price = float(close.iloc[-1])
            avg_vol_20d = float(volume.tail(20).mean())

            if not is_portfolio and (price < 10.0 or avg_vol_20d < 300_000):
                continue

            stock_ret_52w = calc_period_return(close, lookback=252)
            rs_vs_spy_52w = ((1.0 + stock_ret_52w) / (1.0 + spy_ret_52w)) - 1.0 if stock_ret_52w is not None else -0.999
            
            if not is_portfolio and rs_vs_spy_52w <= 0.0:
                continue

            avg_vol_3d = float(volume.tail(3).mean())
            rvol_3d_20d = (avg_vol_3d / avg_vol_20d) if avg_vol_20d > 0 else 0.0
            
            if not is_portfolio and rvol_3d_20d <= 0.80:
                continue

            m0 = ols_slope_normalized_window(close, n_bars=25, offset=0)
            m1 = ols_slope_normalized_window(close, n_bars=25, offset=15)
            m2 = ols_slope_normalized_window(close, n_bars=25, offset=30)
            m3 = ols_slope_normalized_window(close, n_bars=25, offset=45)
            ols_30w = ols_slope_normalized_window(close, n_bars=150, offset=0)

            ar_val = (m0 / ols_30w) if (pd.notna(m0) and pd.notna(ols_30w) and ols_30w > 0) else np.nan
            
            if not is_portfolio and (pd.isna(ar_val) or ar_val <= 0.0):
                continue

            sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else np.nan
            sma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else np.nan
            sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else np.nan

            sma200_30d_ago = float(close.iloc[:-30].rolling(200).mean().iloc[-1]) if len(close) > 230 else sma200
            sma200_slope = (sma200 / sma200_30d_ago - 1.0) if (pd.notna(sma200) and pd.notna(sma200_30d_ago) and sma200_30d_ago > 0) else 0.0
            trend_sma200 = sma200 > sma200_30d_ago if pd.notna(sma200) else False

            w52 = close.tail(252)
            high_52w, low_52w = float(w52.max()), float(w52.min())
            vs_low52 = (price - low_52w) / low_52w if low_52w > 0 else 0.0
            vs_high52 = (high_52w - price) / high_52w if high_52w > 0 else 1.0

            cond_trend = (
                pd.notna(sma200) and pd.notna(sma150) and pd.notna(sma50) and
                price > sma150 and price > sma200 and sma150 > sma200 and trend_sma200 and sma50 > sma150 and price > sma50 and vs_low52 >= 0.30 and vs_high52 <= 0.25
            )

            if not is_portfolio and not cond_trend:
                continue

            candidates_pre.append((ticker, df_s, close, volume, price, avg_vol_20d, rvol_3d_20d, sma200, sma150, sma50, sma200_slope, high_52w, low_52w, vs_low52, vs_high52, rs_vs_spy_52w, m0, m1, m2, m3, ols_30w, ar_val))
        except Exception as e:
            logger.warning("Error evaluando %s: %s", ticker, e)
            continue

    logger.info("Candidatas procesadas (incluye portafolio): %d", len(candidates_pre))

    meta_cache = load_meta_cache()
    nuevas_consultas = 0

    rows = []
    for item in candidates_pre:
        (ticker, df_s, close, volume, price, avg_vol_20d, rvol_3d_20d, sma200, sma150, sma50, sma200_slope, high_52w, low_52w, vs_low52, vs_high52, rs_vs_spy_52w, m0, m1, m2, m3, ols_30w, ar_val) = item

        avg_vol_50d = float(volume.tail(50).mean())
        avg_vol_5d = float(volume.tail(5).mean())
        dry_up_5d_vs_50d = (avg_vol_5d / avg_vol_50d) if avg_vol_50d > 0 else np.nan
        min_vol_10d_vs_50d = (float(volume.tail(10).min()) / avg_vol_50d) if avg_vol_50d > 0 else np.nan

        stock_ret_80 = calc_period_return(close, lookback=80)
        name, sector, industry, market_cap, fetched_online = get_asset_meta(ticker, meta_cache)
        if fetched_online:
            nuevas_consultas += 1
            time.sleep(0.4)
        ref_etf = INDUSTRY_OR_SECTOR_ETF_MAP.get(industry, INDUSTRY_OR_SECTOR_ETF_MAP.get(sector, "SPY"))
        ref_ret = etf_ret_80.get(ref_etf, spy_ret_80)
        rs_vs_sector = (stock_ret_80 - ref_ret) if (stock_ret_80 is not None and ref_ret is not None) else rs_vs_spy_52w

        up_down_5w = up_down_volume_ratio(df_s, n_bars=25)
        prox_sma50 = round((price - sma50) / sma50, 4) if (pd.notna(sma50) and sma50 > 0) else np.nan

        rows.append({
            "Ticker": ticker, "Nombre": name, "Sector": sector, "Industria": industry, "ETF Referencia": ref_etf,
            "Precio Actual": round(price, 2), "Vol Promedio 20d": int(round(avg_vol_20d)), "RVOL (3d/20d)": round(rvol_3d_20d, 2),
            "Dry-Up (5d/50d)": round(dry_up_5d_vs_50d, 2) if pd.notna(dry_up_5d_vs_50d) else "",
            "Min Vol Ratio (10d/50d)": round(min_vol_10d_vs_50d, 2) if pd.notna(min_vol_10d_vs_50d) else "",
            "SMA 200": round(sma200, 2) if pd.notna(sma200) else "", "SMA 150": round(sma150, 2) if pd.notna(sma150) else "",
            "SMA 50": round(sma50, 2) if pd.notna(sma50) else "", "SMA 200 Slope": round(sma200_slope, 4) if pd.notna(sma200_slope) else "",
            "High 52W": round(high_52w, 2), "Low 52W": round(low_52w, 2), "Vs Low 52": round(vs_low52, 4), "Vs High 52": round(vs_high52, 4),
            "RS vs SPY": round(rs_vs_spy_52w, 4), "RS vs Sector": round(rs_vs_sector, 4), "Rank MktCap Industria": "",
            "OLS Acel 5w": round(m0, 6) if pd.notna(m0) else "", "OLS Acel 30w": round(ols_30w, 6) if pd.notna(ols_30w) else "",
            "Vol Prom 5d": int(round(avg_vol_5d)), "Vol Prom 50d": int(round(avg_vol_50d)), "Ratio Up/Down Vol 5w": up_down_5w if pd.notna(up_down_5w) else "",
            "Prox SMA 50": prox_sma50 if pd.notna(prox_sma50) else "", "AR": round(ar_val, 4) if pd.notna(ar_val) else "",
            "_market_cap": market_cap, "_ud_ratio": up_down_5w, "_rvol_3d_20d": rvol_3d_20d, "_dist_sma50": prox_sma50,
            "_rs_vs_spy": rs_vs_spy_52w, "_ar": ar_val, "_m0": m0, "_m1": m1, "_m2": m2, "_m3": m3
        })
    logger.info("Consultas .info realizadas en esta corrida: %d", nuevas_consultas)
    save_meta_cache(meta_cache)
    
    df_out = pd.DataFrame(rows)
    output_file = "oportunidades_minervini_filtradas.csv"

    if not df_out.empty:
        valid_mc = df_out["_market_cap"].notna() & (df_out["Industria"] != "Unknown")
        ranks = pd.Series(index=df_out.index, dtype="object")
        ranks.loc[valid_mc] = df_out.loc[valid_mc].groupby("Industria")["_market_cap"].rank(ascending=False, method="min").astype(int)
        df_out["Rank MktCap Industria"] = ranks.fillna("")

        scores_acel, scores_ud, scores_rvol, scores_prox_sma50, scores_timing = [], [], [], [], []
        scores_rel_spy, scores_rel_ind, scores_rs = [], [], []

        for _, row in df_out.iterrows():
            scores_acel.append(calc_score_aceleracion_secuencial(row["_m0"], row["_m1"], row["_m2"], row["_m3"], row["_ar"]))
            s_ud, s_rvol, s_dist, s_time = calc_score_timing_breakdown(row["_ud_ratio"], row["_rvol_3d_20d"], row["_dist_sma50"])
            scores_ud.append(s_ud)
            scores_rvol.append(s_rvol)
            scores_prox_sma50.append(s_dist)
            scores_timing.append(s_time)

            s_spy, s_ind, s_rs_tot = calc_score_rs_breakdown(row["_rs_vs_spy"], row["Rank MktCap Industria"])
            scores_rel_spy.append(s_spy)
            scores_rel_ind.append(s_ind)
            scores_rs.append(s_rs_tot)

        df_out["Score Aceleracion"] = scores_acel
        df_out["Score U/D"] = scores_ud
        df_out["Score RVOL"] = scores_rvol
        df_out["Score Prox_SMA50"] = scores_prox_sma50
        df_out["Score Timing"] = scores_timing
        df_out["Score Relative_SPY"] = scores_rel_spy
        df_out["Score Relative_Industry"] = scores_rel_ind
        df_out["Score Relative Strength"] = scores_rs

        logger.info("Evaluando Earnings Q0..Q-3 para las %d acciones procesadas...", len(df_out))
        for idx in df_out.index:
            tkr = str(df_out.at[idx, "Ticker"]).strip()
            e_res = evaluate_ticker_earnings_multi_q(tkr)
            for k, v in e_res.items():
                df_out.at[idx, k] = v

        df_out["Score Total"] = (
            df_out["Score Aceleracion"] + df_out["Score Timing"] + df_out["Score Relative Strength"] +
            df_out["Score Earnings Exp"] + df_out["Score Earnings Acel"]
        ).round(1)

        df_out["Fecha Extraccion"] = datetime.now(ZoneInfo("America/Santiago")).strftime("%d-%m-%y %H:%M")

        temp_cols = ["_market_cap", "_ud_ratio", "_rvol_3d_20d", "_dist_sma50", "_rs_vs_spy", "_ar", "_m0", "_m1", "_m2", "_m3"]
        df_out = df_out.drop(columns=[c for c in temp_cols if c in df_out.columns])

        ordered_cols = [
            "Ticker", "Nombre", "Sector", "Industria", "ETF Referencia", "Precio Actual", "Vol Promedio 20d",
            "RVOL (3d/20d)", "Dry-Up (5d/50d)", "Min Vol Ratio (10d/50d)", "SMA 200", "SMA 150", "SMA 50",
            "SMA 200 Slope", "High 52W", "Low 52W", "Vs Low 52", "Vs High 52", "RS vs SPY", "RS vs Sector",
            "Rank MktCap Industria", "OLS Acel 5w", "OLS Acel 30w", "Vol Prom 5d", "Vol Prom 50d",
            "Ratio Up/Down Vol 5w", "Prox SMA 50", "AR",
            "Est. EPS Q0", "EPS Real Q0", "Sorpresa Q0 (%)",
            "Est. EPS Q-1", "EPS Real Q-1", "Sorpresa Q-1 (%)",
            "Est. EPS Q-2", "EPS Real Q-2", "Sorpresa Q-2 (%)",
            "Est. EPS Q-3", "EPS Real Q-3", "Sorpresa Q-3 (%)", "EPS YoY Q0 (%)",
            "Score Aceleracion", "Score U/D", "Score RVOL", "Score Prox_SMA50", "Score Timing",
            "Score Relative_SPY", "Score Relative_Industry", "Score Relative Strength",
            "Score Earnings Exp", "Score Earnings Acel", "Score Total", "Fecha Extraccion"
        ]

        df_out = df_out[ordered_cols].sort_values(by="Score Total", ascending=False)
        df_out.to_csv(output_file, index=False, encoding="utf-8-sig")
        logger.info("Guardadas %d candidatas procesadas en %s (%.1fs)", len(df_out), output_file, time.time() - t0)

if __name__ == "__main__":
    scan_market()
