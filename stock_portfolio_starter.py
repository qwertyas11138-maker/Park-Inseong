#!/usr/bin/env python3
"""
stock_portfolio_starter.py

초보자용 단일/다중 종목 데이터 수집 + 간단 시그널 + 성과 요약 스크립트.
- yfinance로 가격 다운로드
- 20/50일 이동평균선 교차 시그널 계산 (1=매수 유지, -1=매도 유지)
- 차트 PNG와 CSV 저장
- ^GSPC(미 S&P 500)과 누적수익률 비교 요약 저장

사용법 예시:
    python stock_portfolio_starter.py --tickers AAPL MSFT NVDA --period 1y
    python stock_portfolio_starter.py  # 기본값: AAPL, 기간 6mo

출력 폴더:
    data/       → 각 종목별 CSV (지표/시그널 포함)
    charts/     → 각 종목별 차트 PNG
    reports/    → signals_today.csv (오늘 시그널 요약), performance_summary.csv (성과 요약)

주의:
- 이 스크립트는 시뮬레이션/연습용입니다. 실제 매매 책임은 사용자에게 있습니다.
- Git 커밋/푸시는 자동으로 하지 않습니다(처음엔 수동으로 해보세요).
"""

import argparse
import os
from datetime import datetime
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


DEFAULT_TICKERS = ["AAPL"]
DEFAULT_PERIOD = "6mo"  # '1y', '2y' 등으로 변경 가능


def ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("charts", exist_ok=True)
    os.makedirs("reports", exist_ok=True)


def download_prices(ticker: str, period: str) -> pd.DataFrame:
    df = yf.download(ticker, period=period, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data downloaded for {ticker}. Check ticker or period.")
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["SMA20"] = out["Close"].rolling(20).mean()
    out["SMA50"] = out["Close"].rolling(50).mean()
    # 시그널: 1(매수 유지) / -1(매도 유지)
    out["Signal"] = 0
    out.loc[out["SMA20"] > out["SMA50"], "Signal"] = 1
    out.loc[out["SMA20"] < out["SMA50"], "Signal"] = -1
    # 포지션은 하루 늦게 진입했다고 가정(미래데이터 누수 방지)
    out["Position"] = out["Signal"].shift(1).fillna(0)
    out["Return"] = out["Close"].pct_change().fillna(0)
    out["StrategyRet"] = out["Return"] * out["Position"]
    out["BuyHoldCum"] = (1 + out["Return"]).cumprod() - 1
    out["StrategyCum"] = (1 + out["StrategyRet"]).cumprod() - 1
    return out


def save_chart(ticker: str, df: pd.DataFrame):
    plt.figure(figsize=(12, 6))
    plt.title(f"{ticker} Close with SMA20/SMA50")
    plt.plot(df.index, df["Close"], label="Close")
    plt.plot(df.index, df["SMA20"], label="SMA20")
    plt.plot(df.index, df["SMA50"], label="SMA50")
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join("charts", f"{ticker}_chart.png")
    plt.savefig(out_path, dpi=144)
    plt.close()
    return out_path


def summarize_today(ticker: str, df: pd.DataFrame) -> dict:
    # 인덱스 위치 결정
    last_i = -1
    prev_i = -2 if len(df) >= 2 else -1

    # 항상 '스칼라 float 또는 None'만 반환하도록 강제
    def pick_float(series: pd.Series, idx: int):
        try:
            val = series.iloc[idx]  # 무조건 iloc로 스칼라 추출
            return float(val) if pd.notna(val) else None
        except Exception:
            return None

    # 스칼라로 추출
    last_close = pick_float(df["Close"], last_i)
    last_sma20 = pick_float(df["SMA20"], last_i)
    last_sma50 = pick_float(df["SMA50"], last_i)
    prev_sma20 = pick_float(df["SMA20"], prev_i)
    prev_sma50 = pick_float(df["SMA50"], prev_i)
    buycum     = pick_float(df["BuyHoldCum"], last_i)
    stratcum   = pick_float(df["StrategyCum"], last_i)

    # 정수형 시그널/포지션도 스칼라로 추출
    try:
        signal = int(df["Signal"].iloc[last_i])
    except Exception:
        signal = 0
    try:
        position = int(df["Position"].iloc[last_i])
    except Exception:
        position = 0

    # 교차 감지(스칼라끼리만 비교)
    cross = ""
    if None not in (prev_sma20, prev_sma50, last_sma20, last_sma50):
        if (prev_sma20 <= prev_sma50) and (last_sma20 > last_sma50):
            cross = "GOLDEN"
        elif (prev_sma20 >= prev_sma50) and (last_sma20 < last_sma50):
            cross = "DEATH"

    return {
        "ticker": ticker,
        "date": df.index[last_i].strftime("%Y-%m-%d"),
        "close": round(last_close, 4) if last_close is not None else None,
        "SMA20": round(last_sma20, 4) if last_sma20 is not None else None,
        "SMA50": round(last_sma50, 4) if last_sma50 is not None else None,
        "signal": signal,
        "position": position,
        "crossover": cross,
        "buyhold_cum%": round(buycum * 100, 2) if buycum is not None else None,
        "strategy_cum%": round(stratcum * 100, 2) if stratcum is not None else None,
    }

def benchmark_compare(period: str) -> pd.Series:
    """^GSPC 다운로드 후 누적수익률(series) 반환."""
    spx = yf.download("^GSPC", period=period, auto_adjust=True)
    if spx.empty:
        return pd.Series(dtype=float)
    spx["Return"] = spx["Close"].pct_change().fillna(0)
    spx["Cum"] = (1 + spx["Return"]).cumprod() - 1
    return spx["Cum"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS, help="분석할 티커 목록")
    parser.add_argument("--period", default=DEFAULT_PERIOD, help="다운로드 기간(예: 6mo, 1y, 2y)")
    args = parser.parse_args()

    ensure_dirs()
    all_summaries = []

    for t in args.tickers:
        df_raw = download_prices(t, args.period)
        df = add_indicators(df_raw)

        # 저장
        csv_path = os.path.join("data", f"{t}_data.csv")
        df.to_csv(csv_path, index=True)
        chart_path = save_chart(t, df)

        summary = summarize_today(t, df)
        summary["csv"] = csv_path
        summary["chart"] = chart_path
        all_summaries.append(summary)

    # 요약 저장
    sig_df = pd.DataFrame(all_summaries)
    sig_df = sig_df[[
        "date", "ticker", "close", "SMA20", "SMA50", "signal", "position", "crossover",
        "buyhold_cum%", "strategy_cum%", "csv", "chart"
    ]]
    sig_df.sort_values(["ticker"], inplace=True)

    signals_path = os.path.join("reports", "signals_today.csv")
    sig_df.to_csv(signals_path, index=False)

    # 벤치마크 비교(같은 기간)
    spx_cum = benchmark_compare(args.period)
    if not spx_cum.empty:
        spx_latest = round(float(spx_cum.iloc[-1]) * 100, 2)
    else:
        spx_latest = None

    # 포트폴리오(동일가중) 전략/바이앤홀드 평균 누적수익률
    # 각 티커의 누적수익률 마지막 값 평균
    strat_avg, bh_avg = None, None
    if len(all_summaries) > 0:
        strat_vals = [s["strategy_cum%"] for s in all_summaries if s["strategy_cum%"] is not None]
        bh_vals = [s["buyhold_cum%"] for s in all_summaries if s["buyhold_cum%"] is not None]
        strat_avg = round(sum(strat_vals) / len(strat_vals), 2) if strat_vals else None
        bh_avg = round(sum(bh_vals) / len(bh_vals), 2) if bh_vals else None

    perf = pd.DataFrame([
        {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "tickers": ",".join(args.tickers),
            "period": args.period,
            "strategy_avg_cum%": strat_avg,
            "buyhold_avg_cum%": bh_avg,
            "sp500_cum%": spx_latest,
            "signals_file": os.path.relpath(signals_path),
        }
    ])
    perf_path = os.path.join("reports", "performance_summary.csv")
    if os.path.exists(perf_path):
        prev = pd.read_csv(perf_path)
        perf = pd.concat([prev, perf], ignore_index=True)
    perf.to_csv(perf_path, index=False)

    print("\n=== Done ===")
    print(f"Signals → {signals_path}")
    print(f"Performance → {perf_path}")
    for s in all_summaries:
        print(f"  - {s['ticker']}: signal={s['signal']} cross={s['crossover']} strat_cum%={s['strategy_cum%']}")


if __name__ == "__main__":
    main()

