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
# CONFIGURACIÓN DE LOGGING, PRUEBA Y PARÁMETROS DE EARNINGS (Q0)
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stock_tracker")

# --- PRE-FILTRO DE PRUEBA (Cambiar a False para universo completo) ---
USE_TEST_UNIVERSE = False
TEST_TICKERS = ["VTRS", "OGN", "OKTA", "RXO", "SG", "WAB"]

TOP_EARNINGS_COUNT = 30
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "").strip()
FINNHUB_PAUSE_SEC = 1.1  # ~54 req/min para respetar límite gratuito de 60/min

# ==============================================================================
# 1. MAPEO DE REFERENCIA SECTORIAL Y DE INDUSTRIA A ETFS BENCHMARK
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
# 2. FUNCIONES DE DESCARGA Y GESTIÓN DE DATOS HISTÓRICOS
# ==============================================================================
def get_tickers():
    """
    Si USE_TEST_UNIVERSE es True, retorna únicamente TEST_TICKERS para pruebas rápidas.
    Si es False, descarga la lista actualizada de tickers de EE. UU. desde GitHub.
    """
    if USE_TEST_UNIVERSE:
        clean_test = sorted(
            {
                t.strip().upper().replace(".", "-")
                for t in TEST_TICKERS
                if t and t.strip()
            }
        )
        logger.info("Modo PRUEBA activo: usando %d tickers (%s)", len(clean_test), clean_test)
        return clean_test

    try:
        url = "https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/main/all/all_tickers.txt"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()

        raw_tickers = [
            t.strip().upper().replace(".", "-") for t in resp.text.splitlines()
        ]
        clean_tickers = sorted(
            {
                t
                for t in raw_tickers
                if t and t.replace("-", "").isalpha() and len(t) <= 6
            }
        )
        logger.info("Tickers cargados: %d", len(clean_tickers))
        return clean_tickers
    except Exception as e:
        logger.error("Error descargando lista de tickers: %s", e)
        return []


def download_single_batch(batch, retries=2, retry_wait=12):
    """Descarga un lote de símbolos mediante yfinance con ventana de 2 años."""
    for attempt in range(retries + 1):
        try:
            df = yf.download(
                batch,
                period="2y",
                group_by="ticker",
                threads=False,
                progress=False,
            )
            if df is not None and not df.empty:
                return df
            else:
                logger.warning(
                    "Lote vacío en intento %d/%d (%d símbolos).",
                    attempt + 1,
                    retries + 1,
                    len(batch),
                )
        except Exception as e:
            if attempt == retries:
                logger.error("Error definitivo en lote (%d símbolos): %s", len(batch), e)
            else:
                logger.warning(
                    "Error en lote intento %d/%d: %s", attempt + 1, retries + 1, e
                )

        if attempt < retries:
            time.sleep(retry_wait * (attempt + 1))

    return pd.DataFrame()


def download_priority_benchmarks():
    """Descarga de forma prioritaria y aislada SPY y los ETFs de referencia."""
    ref_etfs = sorted(set(INDUSTRY_OR_SECTOR_ETF_MAP.values()))
    benchmarks = sorted(set(["SPY"] + ref_etfs))
    logger.info("Descargando benchmarks prioritarios (%d símbolos: SPY + ETFs)...", len(benchmarks))

    df_bench = download_single_batch(benchmarks, retries=3, retry_wait=10)
    if df_bench.empty or not isinstance(df_bench.columns, pd.MultiIndex):
        logger.info("Reintentando descarga individual de SPY...")
        df_spy = download_single_batch(["SPY"], retries=3, retry_wait=12)
        if not df_spy.empty:
            return df_spy
        return pd.DataFrame()

    available = set(df_bench.columns.get_level_values(0).unique())
    if "SPY" not in available:
        logger.info("SPY no vino en el lote de benchmarks; reintentando solo SPY...")
        df_spy = download_single_batch(["SPY"], retries=3, retry_wait=12)
        if not df_spy.empty:
            combined = pd.concat([df_bench, df_spy], axis=1)
            return combined.loc[:, ~combined.columns.duplicated()]

    return df_bench


def download_in_batches(tickers, batch_size=200, pause_sec=4):
    """Descarga el mercado (o universo de prueba) en lotes y concatena benchmarks."""
    df_bench = download_priority_benchmarks()
    if df_bench.empty:
        return pd.DataFrame()

    ref_etfs = set(INDUSTRY_OR_SECTOR_ETF_MAP.values())
    excluded = {"SPY"} | ref_etfs
    remaining_tickers = [t for t in sorted(set(tickers)) if t not in excluded]

    frames = [df_bench]
    total_batches = (len(remaining_tickers) + batch_size - 1) // batch_size

    for idx in range(0, len(remaining_tickers), batch_size):
        batch_num = idx // batch_size + 1
        batch = remaining_tickers[idx : idx + batch_size]
        logger.info("Lote %d/%d (%d símbolos)...", batch_num, total_batches, len(batch))
        df_batch = download_single_batch(batch, retries=2, retry_wait=12)
        if not df_batch.empty:
            frames.append(df_batch)

        if batch_num < total_batches and pause_sec > 0:
            time.sleep(pause_sec)

    combined = pd.concat(frames, axis=1)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    return combined


# ==============================================================================
# 3. FUNCIONES DE CÁLCULO ESTADÍSTICO Y MÉTRICAS TÉCNICAS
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


def ols_slope_normalized(close_series, n_bars):
    s = close_series.dropna().tail(n_bars)
    if len(s) < max(5, n_bars // 2):
        return np.nan
    y = s.to_numpy(dtype=float)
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


def get_asset_meta(ticker):
    try:
        info = yf.Ticker(ticker).info
        name = info.get("shortName") or info.get("longName") or ticker
        sector = info.get("sector") or "Unknown"
        industry = info.get("industry") or "Unknown"
        market_cap = info.get("marketCap")
        market_cap = float(market_cap) if market_cap is not None else np.nan
        return name, sector, industry, market_cap
    except Exception as e:
        logger.debug("Fallback metadata para %s: %s", ticker, e)
        return ticker, "Unknown", "Unknown", np.nan


# ==============================================================================
# 4. MODELO DE SCORING TÉCNICO BASE (MÁXIMO 75 PUNTOS)
# ==============================================================================
def calc_score_aceleracion(ar):
    if pd.isna(ar):
        return 0.0
    if 1.00 <= ar <= 1.30:
        return 20.0
    if 1.30 < ar <= 2.00:
        return 14.0
    if ar > 2.00:
        return 8.0
    if 0.00 < ar < 1.00:
        return 8.0
    return 0.0


def calc_score_timing(ud_ratio, rvol_3d_20d, dist_sma50):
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

    return round(score_ud + score_rvol + score_dist, 1)


def calc_score_rs(rs_vs_spy, rs_ind_val, rank_ind):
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
            r = int(rank_ind)
            if 1 <= r <= 3:
                score_ind = 10.0
            elif 4 <= r <= 5:
                score_ind = 5.0
            else:
                score_ind = 0.0
        except ValueError:
            pass

    if score_ind == 0.0 and pd.notna(rs_ind_val):
        if rs_ind_val >= 115:
            score_ind = 10.0
        elif 105 <= rs_ind_val < 115:
            score_ind = 5.0
        else:
            score_ind = 0.0

    return round(score_spy + score_ind, 1)


# ==============================================================================
# 5. EXTRACCIÓN Y CÁLCULO DE EARNINGS (Q0) SIN ARRASTRE DE VALORES
# ==============================================================================
def _empty_earnings_result(reason):
    """Devuelve diccionario con N/D y 0 pts sin reutilizar valores anteriores."""
    logger.warning("Earnings Q0 no disponible (%s) -> asignando N/D y 0 pts.", reason)
    return {
        "EPS YoY Q0 (%)": "N/D",
        "Score Earnings Acel": 0.0,
        "Est. EPS Q0": "N/D",
        "EPS Real Q0": "N/D",
        "Sorpresa Q0 (%)": "N/D",
        "Score Earnings Exp": 0.0,
    }


def _fetch_finnhub_earnings(ticker, api_key, retries=2):
    """Consulta Finnhub /stock/earnings ordenado del trimestre más reciente hacia atrás."""
    symbol_fh = ticker.replace("-", ".")
    url = "https://finnhub.io/api/v1/stock/earnings"
    params = {"symbol": symbol_fh, "token": api_key}

    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                wait_s = 3 * (attempt + 1)
                logger.warning("Finnhub rate limit (429) en %s; esperando %ds...", ticker, wait_s)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, list) and len(payload) > 0:
                sorted_items = sorted(
                    payload,
                    key=lambda x: str(x.get("period") or x.get("date") or ""),
                    reverse=True,
                )
                normalized = []
                for item in sorted_items:
                    actual = item.get("actual")
                    estimate = item.get("estimate")
                    normalized.append(
                        {
                            "actual": float(actual) if actual is not None else np.nan,
                            "estimate": float(estimate) if estimate is not None else np.nan,
                        }
                    )
                return normalized
            else:
                return None
        except Exception as e:
            if attempt == retries:
                logger.warning("Fallo definitivo Finnhub para %s: %s", ticker, e)
            else:
                time.sleep(1.5 * (attempt + 1))

    return None


def _fetch_yfinance_earnings_fallback(ticker):
    """Respaldo en yfinance para obtener historial trimestral reportado y estimaciones."""
    try:
        tk = yf.Ticker(ticker)
        ed = tk.earnings_dates
        if ed is None or ed.empty:
            return None

        if "Reported EPS" not in ed.columns:
            return None
        df_rep = ed[ed["Reported EPS"].notna()].copy()
        if df_rep.empty:
            return None

        df_rep = df_rep.sort_index(ascending=False)
        est_col = "EPS Estimate" if "EPS Estimate" in df_rep.columns else None

        records = []
        for _, row in df_rep.iterrows():
            actual_val = row["Reported EPS"]
            est_val = row[est_col] if est_col else np.nan
            records.append(
                {
                    "actual": float(actual_val) if pd.notna(actual_val) else np.nan,
                    "estimate": float(est_val) if pd.notna(est_val) else np.nan,
                }
            )
        return records if records else None
    except Exception as e:
        logger.warning("Fallback yfinance earnings falló para %s: %s", ticker, e)
        return None


def score_acceleration_q0(quarters):
    """Calcula g_Q0 (YoY) y Score Earnings Acel (0-15 pts) sin solapamientos."""
    needed = 7
    if not quarters or len(quarters) < needed:
        return (
            None,
            0.0,
            f"historial insuficiente para g_Q0/g_Q-1/g_Q-2 (posee {len(quarters) if quarters else 0}, requiere {needed})",
        )

    eps = [q["actual"] for q in quarters[:needed]]
    if any(pd.isna(v) for v in eps):
        return None, 0.0, "EPS real faltante en trimestres requeridos para YoY"

    def calc_g(idx_curr, idx_prev4):
        denom = abs(eps[idx_prev4])
        if denom == 0 or np.isclose(denom, 0.0):
            return None
        return (eps[idx_curr] - eps[idx_prev4]) / denom

    g_q0 = calc_g(0, 4)
    g_q1 = calc_g(1, 5)
    g_q2 = calc_g(2, 6)

    if g_q0 is None or g_q1 is None or g_q2 is None:
        return None, 0.0, "denominador |EPS_{t-4}| igual a 0 en cálculo YoY"

    delta_g_q0 = g_q0 - g_q1

    if (g_q0 >= 0.25) and (delta_g_q0 > 0.10) and (g_q1 > g_q2):
        score_acel = 15.0
    elif (g_q0 >= 0.20) and (delta_g_q0 > 0.0):
        score_acel = 11.0
    elif (g_q0 >= 0.20) and (-0.05 <= delta_g_q0 <= 0.0):
        score_acel = 7.0
    elif (g_q0 > 0.0) and (delta_g_q0 > 0.0) and (g_q0 < 0.20):
        score_acel = 4.0
    else:
        score_acel = 0.0

    return g_q0, score_acel, None


def score_expectations_q0(quarters):
    """
    Calcula Est. EPS Q0, EPS Real Q0, Sorpresa Q0 y Score Earnings Exp (0-15 pts).
    B_4Q se calcula adaptativamente sobre los trimestres disponibles con estimación válida.
    """
    if not quarters or len(quarters) < 1:
        return None, None, None, 0.0, "sin datos del último Q0"

    q0_actual = quarters[0]["actual"]
    q0_est = quarters[0]["estimate"]

    if pd.isna(q0_actual) or pd.isna(q0_est):
        return (
            None if pd.isna(q0_est) else q0_est,
            None if pd.isna(q0_actual) else q0_actual,
            None,
            0.0,
            "falta EPS Real Q0 o Est. EPS Q0",
        )

    denom_q0 = abs(q0_est)
    if denom_q0 == 0 or np.isclose(denom_q0, 0.0):
        return q0_est, q0_actual, None, 0.0, "Est. EPS Q0 es 0 (sorpresa indefinida)"

    s_q0 = (q0_actual - q0_est) / denom_q0

    weights = [2.0, 1.0, 1.0, 1.0]
    weighted_beats = 0.0
    total_weight_possible = 0.0
    valid_quarters_count = 0

    max_eval = min(4, len(quarters))
    for idx in range(max_eval):
        act_k = quarters[idx]["actual"]
        est_k = quarters[idx]["estimate"]
        if pd.notna(act_k) and pd.notna(est_k) and abs(est_k) > 0:
            w = weights[idx]
            total_weight_possible += w
            valid_quarters_count += 1
            s_k = (act_k - est_k) / abs(est_k)
            if s_k > 0:
                weighted_beats += w

    b_4q = (weighted_beats / total_weight_possible) if total_weight_possible > 0 else 0.0

    if (s_q0 >= 0.08) and (b_4q >= 0.60):
        score_exp = 15.0
    elif (s_q0 >= 0.03) and (b_4q >= 0.40):
        score_exp = 11.0
    elif (0.0 < s_q0 < 0.03) or ((s_q0 >= 0.03) and (b_4q < 0.40)):
        score_exp = 6.0
    elif (-0.02 <= s_q0 <= 0.0):
        score_exp = 2.0
    else:
        score_exp = 0.0

    reason = None
    if valid_quarters_count < 4:
        reason = f"B_4Q evaluado con {valid_quarters_count}/4 trimestres disponibles (B_4Q = {b_4q:.2f})"

    return q0_est, q0_actual, s_q0, score_exp, reason


def evaluate_ticker_earnings_q0(ticker):
    """Obtiene datos trimestrales de Earnings y calcula métricas y scores de Q0."""
    quarters = None
    source_used = None

    if FINNHUB_API_KEY:
        quarters = _fetch_finnhub_earnings(ticker, FINNHUB_API_KEY)
        if quarters:
            source_used = "Finnhub"
        else:
            logger.info("Sin datos en Finnhub para %s; probando fallback yfinance...", ticker)
        time.sleep(FINNHUB_PAUSE_SEC)
    else:
        logger.debug("FINNHUB_API_KEY no configurada; usando yfinance para %s.", ticker)

    if not quarters:
        quarters = _fetch_yfinance_earnings_fallback(ticker)
        if quarters:
            source_used = "yfinance"

    if not quarters:
        return _empty_earnings_result(f"sin respuesta de fuentes para {ticker}")

    g_q0, score_acel, err_acel = score_acceleration_q0(quarters)
    q0_est, q0_actual, s_q0, score_exp, info_exp = score_expectations_q0(quarters)

    if err_acel:
        logger.warning("[%s | %s] Aceleración Q0: %s -> Score Earnings Acel = 0", ticker, source_used, err_acel)
    if info_exp:
        logger.info("[%s | %s] Expectativas Q0: %s", ticker, source_used, info_exp)

    return {
        "EPS YoY Q0 (%)": round(g_q0 * 100.0, 2) if g_q0 is not None else "N/D",
        "Est. EPS Q0": round(float(q0_est), 4) if q0_est is not None else "N/D",
        "EPS Real Q0": round(float(q0_actual), 4) if q0_actual is not None else "N/D",
        "Sorpresa Q0 (%)": round(s_q0 * 100.0, 2) if s_q0 is not None else "N/D",
        "Score Earnings Exp": round(float(score_exp), 1),
        "Score Earnings Acel": round(float(score_acel), 1),
    }


# ==============================================================================
# 6. MOTOR PRINCIPAL DEL ESCÁNER Y EXPORTACIÓN DEL CSV
# ==============================================================================
def scan_market():
    t0 = time.time()
    logger.info("Iniciando escáner (Benchmarks prioritarios + Filtros cuantitativos)...")
    tickers = get_tickers()
    if not tickers:
        return

    data = download_in_batches(tickers, batch_size=200, pause_sec=4)
    if data.empty or not isinstance(data.columns, pd.MultiIndex):
        logger.error("No se obtuvieron datos históricos válidos.")
        return

    available = set(data.columns.get_level_values(0).unique())
    if "SPY" not in available:
        logger.error("Falta SPY en los datos descargados.")
        return

    spy_ret_52w = calc_period_return(data["SPY"]["Close"], lookback=252)
    spy_ret_80 = calc_period_return(data["SPY"]["Close"], lookback=80)
    if spy_ret_52w is None:
        logger.error("Historial insuficiente de SPY.")
        return

    etf_ret_80 = {}
    for etf in set(INDUSTRY_OR_SECTOR_ETF_MAP.values()):
        if etf in available:
            etf_ret_80[etf] = calc_period_return(data[etf]["Close"], lookback=80)

    candidates_pre = []

    for ticker in tickers:
        if (
            ticker == "SPY"
            or ticker in INDUSTRY_OR_SECTOR_ETF_MAP.values()
            or ticker not in available
        ):
            continue

        try:
            df_s = data[ticker].dropna(subset=["Close", "Volume"])
            close = df_s["Close"]
            volume = df_s["Volume"]

            if len(close) < 200:
                logger.info("[%s] Descartado: historial < 200 ruedas (%d)", ticker, len(close))
                continue

            price = float(close.iloc[-1])
            avg_vol_20d = float(volume.tail(20).mean())

            if price < 10.0 or avg_vol_20d < 300_000:
                logger.info(
                    "[%s] Descartado: precio=%.2f (<10) o vol20d=%.0f (<300k)",
                    ticker,
                    price,
                    avg_vol_20d,
                )
                continue

            stock_ret_52w = calc_period_return(close, lookback=252)
            if stock_ret_52w is None:
                logger.info("[%s] Descartado: retorno 52w no calculable", ticker)
                continue
            rs_vs_spy_52w = ((1.0 + stock_ret_52w) / (1.0 + spy_ret_52w)) - 1.0
            if rs_vs_spy_52w <= 0.0:
                logger.info("[%s] Descartado: RS vs SPY 52w <= 0 (%.4f)", ticker, rs_vs_spy_52w)
                continue

            avg_vol_3d = float(volume.tail(3).mean())
            rvol_3d_20d = (avg_vol_3d / avg_vol_20d) if avg_vol_20d > 0 else 0.0
            if rvol_3d_20d <= 0.80:
                logger.info("[%s] Descartado: RVOL 3d/20d <= 0.80 (%.2f)", ticker, rvol_3d_20d)
                continue

            ols_5w = ols_slope_normalized(close, n_bars=25)
            ols_30w = ols_slope_normalized(close, n_bars=150)
            if pd.isna(ols_5w) or pd.isna(ols_30w) or ols_30w <= 0:
                ar_val = np.nan
            else:
                ar_val = ols_5w / ols_30w

            if pd.isna(ar_val) or ar_val <= 0.0:
                logger.info("[%s] Descartado: AR <= 0 o inválido (%s)", ticker, ar_val)
                continue

            sma200 = float(close.rolling(200).mean().iloc[-1])
            sma150 = float(close.rolling(150).mean().iloc[-1])
            sma50 = float(close.rolling(50).mean().iloc[-1])

            if any(pd.isna(x) for x in (sma200, sma150, sma50)):
                continue

            if len(close) > 230:
                sma200_30d_ago = float(close.iloc[:-30].rolling(200).mean().iloc[-1])
                sma200_slope = (
                    (sma200 / sma200_30d_ago - 1.0) if sma200_30d_ago > 0 else 0.0
                )
                trend_sma200 = sma200 > sma200_30d_ago
            else:
                sma200_slope = 0.0
                trend_sma200 = False

            w52 = close.tail(252)
            high_52w = float(w52.max())
            low_52w = float(w52.min())

            vs_low52 = (price - low_52w) / low_52w if low_52w > 0 else 0.0
            vs_high52 = (high_52w - price) / high_52w if high_52w > 0 else 1.0

            cond_trend = (
                (price > sma150)
                and (price > sma200)
                and (sma150 > sma200)
                and trend_sma200
                and (sma50 > sma150)
                and (price > sma50)
                and (vs_low52 >= 0.30)
                and (vs_high52 <= 0.25)
            )

            if not cond_trend:
                logger.info(
                    "[%s] Descartado en Trend Template (vsLow52=%.2f, vsHigh52=%.2f, p>s50=%s, s50>s150=%s, s150>s200=%s, slope200=%s)",
                    ticker,
                    vs_low52,
                    vs_high52,
                    price > sma50,
                    sma50 > sma150,
                    sma150 > sma200,
                    trend_sma200,
                )
                continue

            candidates_pre.append(
                (
                    ticker,
                    df_s,
                    close,
                    volume,
                    price,
                    avg_vol_20d,
                    rvol_3d_20d,
                    sma200,
                    sma150,
                    sma50,
                    sma200_slope,
                    high_52w,
                    low_52w,
                    vs_low52,
                    vs_high52,
                    rs_vs_spy_52w,
                    ols_5w,
                    ols_30w,
                    ar_val,
                )
            )
        except Exception as e:
            logger.warning("Error evaluando %s: %s", ticker, e)
            continue

    logger.info("Candidatas tras filtros rápidos: %d", len(candidates_pre))

    rows = []
    for item in candidates_pre:
        (
            ticker,
            df_s,
            close,
            volume,
            price,
            avg_vol_20d,
            rvol_3d_20d,
            sma200,
            sma150,
            sma50,
            sma200_slope,
            high_52w,
            low_52w,
            vs_low52,
            vs_high52,
            rs_vs_spy_52w,
            ols_5w,
            ols_30w,
            ar_val,
        ) = item

        try:
            avg_vol_50d = float(volume.tail(50).mean())
            avg_vol_5d = float(volume.tail(5).mean())

            dry_up_5d_vs_50d = (
                (avg_vol_5d / avg_vol_50d) if avg_vol_50d > 0 else np.nan
            )
            min_vol_10d_vs_50d = (
                (float(volume.tail(10).min()) / avg_vol_50d)
                if avg_vol_50d > 0
                else np.nan
            )

            stock_ret_80 = calc_period_return(close, lookback=80)

            name, sector, industry, market_cap = get_asset_meta(ticker)
            ref_etf = INDUSTRY_OR_SECTOR_ETF_MAP.get(
                industry, INDUSTRY_OR_SECTOR_ETF_MAP.get(sector, "SPY")
            )
            ref_ret = etf_ret_80.get(ref_etf, spy_ret_80)
            rs_vs_sector = (
                (stock_ret_80 - ref_ret)
                if (stock_ret_80 is not None and ref_ret is not None)
                else rs_vs_spy_52w
            )

            up_down_5w = up_down_volume_ratio(df_s, n_bars=25)
            prox_sma50 = round((price - sma50) / sma50, 4) if sma50 > 0 else np.nan

            rows.append(
                {
                    "Ticker": ticker,
                    "Nombre": name,
                    "Sector": sector,
                    "Industria": industry,
                    "ETF Referencia": ref_etf,
                    "Precio Actual": round(price, 2),
                    "Vol Promedio 20d": int(round(avg_vol_20d)),
                    "RVOL (3d/20d)": round(rvol_3d_20d, 2),
                    "Dry-Up (5d/50d)": round(dry_up_5d_vs_50d, 2)
                    if pd.notna(dry_up_5d_vs_50d)
                    else "",
                    "Min Vol Ratio (10d/50d)": round(min_vol_10d_vs_50d, 2)
                    if pd.notna(min_vol_10d_vs_50d)
                    else "",
                    "SMA 200": round(sma200, 2),
                    "SMA 150": round(sma150, 2),
                    "SMA 50": round(sma50, 2),
                    "SMA 200 Slope": round(sma200_slope, 4),
                    "High 52W": round(high_52w, 2),
                    "Low 52W": round(low_52w, 2),
                    "Vs Low 52": round(vs_low52, 4),
                    "Vs High 52": round(vs_high52, 4),
                    "RS vs SPY": round(rs_vs_spy_52w, 4),
                    "RS vs Sector": round(rs_vs_sector, 4),
                    "Rank MktCap Industria": "",
                    "OLS Acel 5w": round(ols_5w, 6) if pd.notna(ols_5w) else "",
                    "OLS Acel 30w": round(ols_30w, 6) if pd.notna(ols_30w) else "",
                    "Vol Prom 5d": int(round(avg_vol_5d)),
                    "Vol Prom 50d": int(round(avg_vol_50d)),
                    "Ratio Up/Down Vol 5w": up_down_5w
                    if pd.notna(up_down_5w)
                    else "",
                    "Prox SMA 50": prox_sma50 if pd.notna(prox_sma50) else "",
                    "AR": round(ar_val, 4) if pd.notna(ar_val) else "",
                    "_market_cap": market_cap,
                    "_ud_ratio": up_down_5w,
                    "_rvol_3d_20d": rvol_3d_20d,
                    "_dist_sma50": prox_sma50,
                    "_rs_vs_spy": rs_vs_spy_52w,
                    "_ar": ar_val,
                }
            )
        except Exception as e:
            logger.warning("Error ensamblando fila para %s: %s", ticker, e)
            continue

    df_out = pd.DataFrame(rows)
    output_file = "oportunidades_minervini_filtradas.csv"

    if not df_out.empty:
        valid_mc = df_out["_market_cap"].notna() & (df_out["Industria"] != "Unknown")
        ranks = pd.Series(index=df_out.index, dtype="object")
        ranks.loc[valid_mc] = (
            df_out.loc[valid_mc]
            .groupby("Industria")["_market_cap"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
        df_out["Rank MktCap Industria"] = ranks.fillna("")

        q0_metric_cols = [
            "EPS YoY Q0 (%)",
            "Est. EPS Q0",
            "EPS Real Q0",
            "Sorpresa Q0 (%)",
        ]
        for col in q0_metric_cols:
            df_out[col] = "N/D"

        df_out["Score Earnings Exp"] = 0.0
        df_out["Score Earnings Acel"] = 0.0

        scores_acel = []
        scores_timing = []
        scores_rs = []

        for _, row in df_out.iterrows():
            scores_acel.append(calc_score_aceleracion(row["_ar"]))
            scores_timing.append(
                calc_score_timing(row["_ud_ratio"], row["_rvol_3d_20d"], row["_dist_sma50"])
            )
            scores_rs.append(
                calc_score_rs(row["_rs_vs_spy"], np.nan, row["Rank MktCap Industria"])
            )

        df_out["Score Aceleracion"] = scores_acel
        df_out["Score Timing"] = scores_timing
        df_out["Score Relative Strength"] = scores_rs

        df_out["_score_previo"] = (
            df_out["Score Aceleracion"]
            + df_out["Score Timing"]
            + df_out["Score Relative Strength"]
        )
        df_out = df_out.sort_values(by="_score_previo", ascending=False).reset_index(drop=True)

        top_n = min(TOP_EARNINGS_COUNT, len(df_out))
        logger.info("Evaluando Earnings Q0 para el Top %d...", top_n)

        for idx in range(top_n):
            tkr = str(df_out.at[idx, "Ticker"]).strip()
            e_res = evaluate_ticker_earnings_q0(tkr)
            df_out.at[idx, "EPS YoY Q0 (%)"] = e_res["EPS YoY Q0 (%)"]
            df_out.at[idx, "Est. EPS Q0"] = e_res["Est. EPS Q0"]
            df_out.at[idx, "EPS Real Q0"] = e_res["EPS Real Q0"]
            df_out.at[idx, "Sorpresa Q0 (%)"] = e_res["Sorpresa Q0 (%)"]
            df_out.at[idx, "Score Earnings Exp"] = float(e_res["Score Earnings Exp"])
            df_out.at[idx, "Score Earnings Acel"] = float(e_res["Score Earnings Acel"])

        df_out["Score Total"] = (
            df_out["Score Aceleracion"]
            + df_out["Score Timing"]
            + df_out["Score Relative Strength"]
            + df_out["Score Earnings Exp"]
            + df_out["Score Earnings Acel"]
        ).round(1)

        fecha_extraccion = datetime.now(ZoneInfo("America/New_York")).strftime("%d-%m-%y %H:%M")
        df_out["Fecha Extraccion"] = fecha_extraccion

        temp_cols = [
            "_market_cap",
            "_ud_ratio",
            "_rvol_3d_20d",
            "_dist_sma50",
            "_rs_vs_spy",
            "_ar",
            "_score_previo",
        ]
        df_out = df_out.drop(columns=[c for c in temp_cols if c in df_out.columns])

        ordered_cols = [
            "Ticker",
            "Nombre",
            "Sector",
            "Industria",
            "ETF Referencia",
            "Precio Actual",
            "Vol Promedio 20d",
            "RVOL (3d/20d)",
            "Dry-Up (5d/50d)",
            "Min Vol Ratio (10d/50d)",
            "SMA 200",
            "SMA 150",
            "SMA 50",
            "SMA 200 Slope",
            "High 52W",
            "Low 52W",
            "Vs Low 52",
            "Vs High 52",
            "RS vs SPY",
            "RS vs Sector",
            "Rank MktCap Industria",
            "OLS Acel 5w",
            "OLS Acel 30w",
            "Vol Prom 5d",
            "Vol Prom 50d",
            "Ratio Up/Down Vol 5w",
            "Prox SMA 50",
            "AR",
            "EPS YoY Q0 (%)",
            "Est. EPS Q0",
            "EPS Real Q0",
            "Sorpresa Q0 (%)",
            "Score Aceleracion",
            "Score Timing",
            "Score Relative Strength",
            "Score Earnings Exp",
            "Score Earnings Acel",
            "Score Total",
            "Fecha Extraccion",
        ]

        df_out = df_out[ordered_cols].sort_values(by="Score Total", ascending=False)
        df_out.to_csv(output_file, index=False, encoding="utf-8-sig")

        logger.info(
            "Guardadas %d candidatas (Top %d con Earnings Q0) en %s (%.1fs)",
            len(df_out),
            top_n,
            output_file,
            time.time() - t0,
        )
    else:
        logger.warning(
            "Ninguna acción cumplió los filtros en esta corrida (%.1fs).",
            time.time() - t0,
        )


if __name__ == "__main__":
    scan_market()
