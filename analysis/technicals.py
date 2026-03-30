import pandas as pd
import numpy as np

MIN_BARS = 50


class TechnicalAnalyzer:
    def score(self, df: pd.DataFrame) -> tuple[float, dict]:
        if df is None or len(df) < MIN_BARS:
            return 50.0, {"trend": 50, "momentum": 50, "volatility": 50}

        try:
            import pandas_ta as ta
        except ImportError:
            return 50.0, {"trend": 50, "momentum": 50, "volatility": 50}

        df = df.copy()

        trend_signals = []
        if len(df) >= 200:
            df.ta.sma(length=50, append=True)
            df.ta.sma(length=200, append=True)
            sma50 = df["SMA_50"].iloc[-1]
            sma200 = df["SMA_200"].iloc[-1]
            if pd.notna(sma50) and pd.notna(sma200):
                trend_signals.append(1 if sma50 > sma200 else -1)

        df.ta.ema(length=20, append=True)
        ema20 = df["EMA_20"].dropna()
        if len(ema20) >= 5:
            slope = (ema20.iloc[-1] - ema20.iloc[-5]) / ema20.iloc[-5]
            trend_signals.append(1 if slope > 0.005 else (-1 if slope < -0.005 else 0))

        momentum_signals = []
        df.ta.rsi(length=14, append=True)
        rsi = df["RSI_14"].dropna()
        if len(rsi) > 0:
            last_rsi = rsi.iloc[-1]
            if last_rsi < 30:
                momentum_signals.append(1)
            elif last_rsi > 70:
                momentum_signals.append(-1)
            else:
                momentum_signals.append(0)

        df.ta.macd(fast=12, slow=26, signal=9, append=True)
        macdh_cols = [c for c in df.columns if c.startswith("MACDh_")]
        macd_line_cols = [c for c in df.columns if c.startswith("MACD_") and not c.startswith("MACDh_") and not c.startswith("MACDs_")]
        if macdh_cols and macd_line_cols:
            hist = df[macdh_cols[0]].dropna()
            macd_line = df[macd_line_cols[0]].dropna()
            if len(hist) >= 2 and len(macd_line) > 0:
                # Use histogram crossover for signal, but weight by MACD line direction
                if hist.iloc[-2] < 0 and hist.iloc[-1] > 0:
                    momentum_signals.append(1)
                elif hist.iloc[-2] > 0 and hist.iloc[-1] < 0:
                    momentum_signals.append(-1)
                else:
                    # MACD line direction is more reliable than histogram sign alone
                    momentum_signals.append(1 if macd_line.iloc[-1] > 0 else -1)

        volatility_signals = []
        df.ta.bbands(length=20, std=2, append=True)
        bbu_cols = [c for c in df.columns if c.startswith("BBU_")]
        bbl_cols = [c for c in df.columns if c.startswith("BBL_")]
        if bbu_cols and bbl_cols:
            close = df["Close"].iloc[-1]
            bbu = df[bbu_cols[0]].iloc[-1]
            bbl = df[bbl_cols[0]].iloc[-1]
            if pd.notna(bbu) and pd.notna(bbl):
                bb_pct = (close - bbl) / (bbu - bbl) if (bbu - bbl) > 0 else 0.5
                if bb_pct < 0.2:
                    volatility_signals.append(1)
                elif bb_pct > 0.8:
                    volatility_signals.append(-1)
                else:
                    volatility_signals.append(0)

        def signals_to_score(signals: list[int]) -> float:
            if not signals:
                return 50.0
            avg = np.mean(signals)
            return round(50.0 + avg * 50.0, 1)

        trend_score = signals_to_score(trend_signals)
        momentum_score = signals_to_score(momentum_signals)
        volatility_score = signals_to_score(volatility_signals)

        composite = round(
            trend_score * 0.40 + momentum_score * 0.40 + volatility_score * 0.20, 1
        )
        return composite, {"trend": trend_score, "momentum": momentum_score, "volatility": volatility_score}
