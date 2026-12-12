import streamlit as st
import requests
import pandas as pd
import numpy as np
from google import genai
import json

st.set_page_config(page_title="XAUUSD MTF AI Scanner", page_icon="🥇", layout="centered")

st.title("🥇 XAU/USD AI Scanner (Scalp & Swing)")
st.caption("Multi-Timeframe • Zon Heatmap • Engulfing • Fibonacci Golden Zone")

with st.expander("⚙️ Tetapan API Key", expanded=False):
    gemini_key = st.text_input("Gemini API Key", type="password", value=st.secrets.get("GEMINI_API_KEY", ""))
    td_key = st.text_input("TwelveData API Key", type="password", value=st.secrets.get("TWELVEDATA_API_KEY", ""))

col1, col2 = st.columns(2)
with col1:
    symbol = st.selectbox("Pair Fokus", ["XAU/USD", "EUR/USD", "GBP/USD", "BTC/USD"])
with col2:
    trade_mode = st.selectbox("Gaya Trade", ["Scalping (H1 → M15)", "Swing (H4 → H1)"])

# Tentukan Higher Timeframe (HTF) & Lower Timeframe (LTF) berdasarkan mod
if "Scalping" in trade_mode:
    htf, ltf = "1h", "15min"
    mode_label = "SCALPING"
else:
    htf, ltf = "4h", "1h"
    mode_label = "SWING"

def get_market_data(sym, tf, api_key, size=80):
    url = f"https://api.twelvedata.com/time_series?symbol={sym}&interval={tf}&outputsize={size}&apikey={api_key}"
    res = requests.get(url).json()
    if "values" not in res:
        return None, res.get("message", f"Ralat data {tf}")
    df = pd.DataFrame(res["values"]).iloc[::-1].reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(1.0) if "volume" in df.columns else 1.0
    return df, None

def detect_engulfing(df):
    if len(df) < 3:
        return "NONE"
    # Semak candle terakhir (closed/terkini) dan candle sebelumnya
    for idx in [-1, -2]:
        prev = df.iloc[idx - 1]
        curr = df.iloc[idx]
        tag = "TERKINI" if idx == -1 else "SEBELUMNYA"

        if prev["close"] < prev["open"] and curr["close"] > curr["open"]:
            if curr["close"] >= prev["open"] and curr["open"] <= prev["close"]:
                return f"BULLISH_ENGULFING ({tag})"

        if prev["close"] > prev["open"] and curr["close"] < curr["open"]:
            if curr["open"] >= prev["close"] and curr["close"] <= prev["open"]:
                return f"BEARISH_ENGULFING ({tag})"
    return "NONE"

def build_heatmap_zones(df, sym, bins=18, top_n=3):
    low_min, high_max = df["low"].min(), df["high"].max()
    if high_max <= low_min:
        return []
    decimals = 2 if "XAU" in sym else 5
    edges = np.linspace(low_min, high_max, bins + 1)
    zones = []

    for i in range(bins):
        z_low, z_high = edges[i], edges[i + 1]
        touches = df[(df["high"] >= z_low) & (df["low"] <= z_high)]
        count = len(touches)
        vol_sum = touches["volume"].sum() if count > 0 else 0
        score = count * (1 + np.log1p(vol_sum))
        zones.append({
            "zone_low": round(float(z_low), decimals),
            "zone_high": round(float(z_high), decimals),
            "touches": int(count),
            "heat_score": round(float(score), 2)
        })
    return sorted(zones, key=lambda x: x["heat_score"], reverse=True)[:top_n]

def analyze_mtf_with_ai(df_htf, df_ltf, sym, mode, htf_name, ltf_name, eng_htf, eng_ltf, heat_htf, heat_ltf, api_key):
    client = genai.Client(api_key=api_key)
    htf_candles = df_htf.tail(20)[["datetime", "open", "high", "low", "close", "volume"]].to_dict(orient="records")
    ltf_candles = df_ltf.tail(25)[["datetime", "open", "high", "low", "close", "volume"]].to_dict(orient="records")

    prompt = f"""
    Bertindak sebagai penganalisis teknikal institusi untuk {sym} dalam mod {mode} (Multi-Timeframe: {htf_name} sebagai arah utama, {ltf_name} sebagai zon entry).
    Gunakan Pure Price Action, Market Structure, Zon Heatmap (kepadatan harga/volume), Engulfing Candle, dan Fibonacci Golden Zone (0.5 - 0.618). Jangan guna Moving Average.

    DATA HIGHER TIMEFRAME ({htf_name} - Arah & Zon Besar):
    - Status Engulfing {htf_name}: {eng_htf}
    - Top 3 Zon Heatmap {htf_name}: {json.dumps(heat_htf)}
    - 20 Candle Terkini {htf_name}: {json.dumps(htf_candles)}

    DATA LOWER TIMEFRAME ({ltf_name} - Trigger Entry):
    - Status Engulfing {ltf_name}: {eng_ltf}
    - Top 3 Zon Heatmap {ltf_name}: {json.dumps(heat_ltf)}
    - 25 Candle Terkini {ltf_name}: {json.dumps(ltf_candles)}

    Peraturan Analisa ({mode}):
    1. Selaraskan arah struktur {htf_name} dengan reaksi di {ltf_name}. Elak melawan trend utama {htf_name} kecuali ada penolakan kuat di Zon Heatmap {htf_name} + Engulfing.
    2. Semak sama ada harga membuat pullback ke Zon Heatmap atau Fibonacci Golden Zone (0.5 - 0.618) dan disahkan oleh Engulfing.
    3. Jika mod SCALPING, berikan julat SL & TP yang lebih ketat dan realistik untuk {ltf_name}. Jika mod SWING, sasarkan struktur ayunan {htf_name}.
    4. Jika belum sampai zon atau tiada pengesahan kukuh, keluarkan WAIT.

    Jawab dalam Bahasa Melayu yang kemas dan padat:
    - **Mod & Keputusan:** [{mode} — BUY / SELL / WAIT]
    - **Kadar Keyakinan:** [0-100%]
    - **Zon Entry:** [Harga / Julat]
    - **Stop Loss (SL):** [Harga]
    - **Take Profit 1 (TP1):** [Harga]
    - **Take Profit 2 (TP2):** [Harga]
    - **Analisa MTF ({htf_name} & {ltf_name}):** [3-4 ayat padat menerangkan struktur HTF, pertemuan Zon Heatmap, Engulfing, dan Fibonacci]
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text

if st.button(f"🔍 Scan {mode_label} Sekarang", use_container_width=True, type="primary"):
    if not gemini_key or not td_key:
        st.error("Sila masukkan Gemini API Key dan TwelveData API Key dahulu.")
    else:
        with st.spinner(f"Menganalisa {symbol} [{htf} → {ltf}]..."):
            df_htf, err1 = get_market_data(symbol, htf, td_key)
            df_ltf, err2 = get_market_data(symbol, ltf, td_key)

            if err1 or err2:
                st.error(f"Gagal tarik data: {err1 or err2}")
            else:
                decimals = 2 if "XAU" in symbol else 5
                latest_price = round(float(df_ltf.iloc[-1]["close"]), decimals)
                eng_htf = detect_engulfing(df_htf)
                eng_ltf = detect_engulfing(df_ltf)
                heat_htf = build_heatmap_zones(df_htf, symbol)
                heat_ltf = build_heatmap_zones(df_ltf, symbol)

                c1, c2, c3 = st.columns(3)
                c1.metric("Harga Semasa", latest_price)
                c2.metric(f"Engulf ({htf})", eng_htf.split(" ")[0])
                c3.metric(f"Engulf ({ltf})", eng_ltf.split(" ")[0])

                tab1, tab2 = st.tabs([f"🔥 Zon Heatmap {htf}", f"⚡ Zon Heatmap {ltf}"])
                with tab1:
                    st.dataframe(pd.DataFrame(heat_htf), use_container_width=True, hide_index=True)
                with tab2:
                    st.dataframe(pd.DataFrame(heat_ltf), use_container_width=True, hide_index=True)

                try:
                    result = analyze_mtf_with_ai(
                        df_htf, df_ltf, symbol, mode_label, htf, ltf,
                        eng_htf, eng_ltf, heat_htf, heat_ltf, gemini_key
                    )
                    st.success("Analisa Selesai!")
                    st.markdown(result)
                except Exception as e:
                    st.error(f"Ralat AI: {e}")
