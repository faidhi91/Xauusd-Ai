import streamlit as st
import requests
import pandas as pd
import numpy as np
from google import genai
import plotly.graph_objects as go
import json
import re

st.set_page_config(page_title="XAUUSD MTF AI Scanner", page_icon="🥇", layout="centered")

st.title("🥇 XAU/USD AI Scanner (Scalp & Swing)")
st.caption("Multi-Timeframe • Spread Broker • Engulfing Marker • Fibonacci Golden Zone")

with st.expander("⚙️ Tetapan API Key", expanded=False):
    gemini_key = st.text_input("Gemini API Key", type="password", value=st.secrets.get("GEMINI_API_KEY", ""))
    td_key = st.text_input("TwelveData API Key", type="password", value=st.secrets.get("TWELVEDATA_API_KEY", ""))

col1, col2 = st.columns(2)
with col1:
    symbol = st.selectbox("Pair Fokus", ["XAU/USD", "EUR/USD", "GBP/USD", "BTC/USD"])
with col2:
    trade_mode = st.selectbox("Gaya Trade", ["Scalping (H1 → M15)", "Swing (H4 → H1)"])

# Tetapan Spread Broker (dalam points: contoh XAUUSD 35-37 points)
default_spread = 36 if "XAU" in symbol else (15 if "EUR" in symbol or "GBP" in symbol else 200)
col_s1, col_s2 = st.columns(2)
with col_s1:
    spread_points = st.number_input(
        "Spread Broker (points)",
        min_value=0.0,
        max_value=5000.0,
        value=float(default_spread),
        step=1.0,
        help="Contoh XAU/USD: 35–37 points (0.35–0.37 USD)"
    )
with col_s2:
    max_spread_scalp = st.number_input(
        "Had Max Spread Scalp (pts)",
        min_value=5.0,
        max_value=5000.0,
        value=60.0 if "XAU" in symbol else 300.0,
        step=5.0
    )

if "Scalping" in trade_mode:
    htf, ltf = "1h", "15min"
    mode_label = "SCALPING"
else:
    htf, ltf = "4h", "1h"
    mode_label = "SWING"

def get_price_config(sym):
    if "XAU" in sym:
        return 2, 0.01   # 2 titik perpuluhan, 1 point = 0.01
    elif "BTC" in sym:
        return 2, 0.01
    else:
        return 5, 0.00001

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

def find_all_engulfings(df):
    markers = []
    if len(df) < 2:
        return markers

    for i in range(1, len(df)):
        prev = df.iloc[i - 1]
        curr = df.iloc[i]

        if prev["close"] < prev["open"] and curr["close"] > curr["open"]:
            if curr["close"] >= prev["open"] and curr["open"] <= prev["close"]:
                markers.append({
                    "index": i,
                    "datetime": curr["datetime"],
                    "price": curr["low"],
                    "type": "BULLISH_ENGULFING"
                })

        if prev["close"] > prev["open"] and curr["close"] < curr["open"]:
            if curr["open"] >= prev["close"] and curr["close"] <= prev["open"]:
                markers.append({
                    "index": i,
                    "datetime": curr["datetime"],
                    "price": curr["high"],
                    "type": "BEARISH_ENGULFING"
                })
    return markers

def extract_ai_levels(text, decimals):
    levels = {"entry": None, "sl": None, "tp1": None, "tp2": None}
    num_pattern = r"(\d+(?:\.\d+)?)"

    patterns = {
        "entry": [r"Zon Entry[:\s\*]*[^\d\n]*" + num_pattern, r"Entry[:\s\*]*[^\d\n]*" + num_pattern],
        "sl": [r"Stop Loss \(SL\)[:\s\*]*[^\d\n]*" + num_pattern, r"\bSL\b[:\s\*]*[^\d\n]*" + num_pattern],
        "tp1": [r"Take Profit 1 \(TP1\)[:\s\*]*[^\d\n]*" + num_pattern, r"\bTP1\b[:\s\*]*[^\d\n]*" + num_pattern],
        "tp2": [r"Take Profit 2 \(TP2\)[:\s\*]*[^\d\n]*" + num_pattern, r"\bTP2\b[:\s\*]*[^\d\n]*" + num_pattern],
    }

    for key, pat_list in patterns.items():
        for pat in pat_list:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                val = round(float(m.group(1)), decimals)
                if val > 0:
                    levels[key] = val
                    break
    return levels

def build_chart(df, sym, tf_label, markers, ai_levels=None):
    df_plot = df.tail(45).copy()
    valid_indices = set(df_plot.index)

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df_plot["datetime"],
        open=df_plot["open"],
        high=df_plot["high"],
        low=df_plot["low"],
        close=df_plot["close"],
        name=f"{sym} ({tf_label})"
    ))

    bull_x, bull_y = [], []
    bear_x, bear_y = [], []

    for m in markers:
        if m["index"] in valid_indices:
            row = df.loc[m["index"]]
            if m["type"] == "BULLISH_ENGULFING":
                bull_x.append(row["datetime"])
                bull_y.append(row["low"])
            elif m["type"] == "BEARISH_ENGULFING":
                bear_x.append(row["datetime"])
                bear_y.append(row["high"])

    if bull_x:
        fig.add_trace(go.Scatter(
            x=bull_x,
            y=bull_y,
            mode="markers+text",
            name="Bullish Engulfing",
            text=["▲ BE" for _ in bull_x],
            textposition="bottom center",
            marker=dict(symbol="triangle-up", size=11, color="#00E676"),
            textfont=dict(color="#00E676", size=10)
        ))

    if bear_x:
        fig.add_trace(go.Scatter(
            x=bear_x,
            y=bear_y,
            mode="markers+text",
            name="Bearish Engulfing",
            text=["▼ SE" for _ in bear_x],
            textposition="top center",
            marker=dict(symbol="triangle-down", size=11, color="#FF5252"),
            textfont=dict(color="#FF5252", size=10)
        ))

    if ai_levels:
        level_styles = [
            ("entry", "Entry AI", "#29B6F6", "dash"),
            ("sl", "SL AI", "#FF5252", "dot"),
            ("tp1", "TP1 AI", "#66BB6A", "dashdot"),
            ("tp2", "TP2 AI", "#AEEA00", "dashdot"),
        ]
        for key, label, color, dash_style in level_styles:
            val = ai_levels.get(key)
            if val is not None:
                fig.add_hline(
                    y=val,
                    line_width=1.5,
                    line_dash=dash_style,
                    line_color=color,
                    annotation_text=f"{label}: {val}",
                    annotation_position="top left",
                    annotation_font_color=color
                )

    fig.update_layout(
        title=dict(text=f"{sym} — {tf_label}", y=0.98, x=0.02, xanchor="left"),
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=440,
        margin=dict(l=10, r=10, t=75, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0)
    )
    return fig

def analyze_mtf_with_ai(df_htf, df_ltf, sym, mode, htf_name, ltf_name, markers_htf, markers_ltf, spread_pts, spread_price, spread_warning, api_key):
    client = genai.Client(api_key=api_key)
    htf_candles = df_htf.tail(20)[["datetime", "open", "high", "low", "close", "volume"]].to_dict(orient="records")
    ltf_candles = df_ltf.tail(25)[["datetime", "open", "high", "low", "close", "volume"]].to_dict(orient="records")

    last_htf_eng = markers_htf[-1]["type"] if markers_htf else "NONE"
    last_ltf_eng = markers_ltf[-1]["type"] if markers_ltf else "NONE"

    prompt = f"""
    Bertindak sebagai penganalisis teknikal institusi untuk {sym} dalam mod {mode} (Multi-Timeframe: {htf_name} sebagai arah utama, {ltf_name} sebagai zon entry).
    Gunakan Pure Price Action, Market Structure, Support & Resistance / Supply & Demand, Engulfing Candle, dan Fibonacci Golden Zone (0.5 - 0.618). Jangan guna Moving Average.

    MAKLUMAT SPREAD BROKER:
    - Spread Tetapan: {spread_pts} points (~{spread_price} pergerakan harga)
    - Status Amaran Spread: {spread_warning}

    DATA HIGHER TIMEFRAME ({htf_name}):
    - Engulfing Terakhir {htf_name}: {last_htf_eng}
    - 20 Candle Terkini {htf_name}: {json.dumps(htf_candles)}

    DATA LOWER TIMEFRAME ({ltf_name}):
    - Engulfing Terakhir {ltf_name}: {last_ltf_eng}
    - 25 Candle Terkini {ltf_name}: {json.dumps(ltf_candles)}

    Peraturan Analisa ({mode}):
    1. Selaraskan arah struktur {htf_name} dengan reaksi pullback di {ltf_name}.
    2. Semak sama ada wujud pengesahan Engulfing pada struktur / pullback / Fibonacci Golden Zone (0.5 - 0.618).
    3. Ambil kira spread broker ({spread_price}) supaya SL mempunyai ruang/penampan munasabah dan tidak terlalu rapat dengan noise spread. Jika spread tinggi untuk scalping, beri WAIT atau lebih berhati-hati.
    4. Jika belum sampai zon atau tiada pengesahan kukuh, beri keputusan WAIT (dan letakkan 0 pada aras jika WAIT).

    Jawab dalam Bahasa Melayu yang kemas dan padat mengikut format tepat ini:
    - **Mod & Keputusan:** [{mode} — BUY / SELL / WAIT]
    - **Kadar Keyakinan:** [0-100%]
    - **Zon Entry:** [Nombor harga sahaja atau julat]
    - **Stop Loss (SL):** [Nombor harga sahaja]
    - **Take Profit 1 (TP1):** [Nombor harga sahaja]
    - **Take Profit 2 (TP2):** [Nombor harga sahaja]
    - **Analisa MTF ({htf_name} & {ltf_name}):** [3-4 ayat padat menerangkan struktur HTF, pullback/Fibonacci, engulfing, dan kesan spread]
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

if st.button(f"🔍 Scan {mode_label} Sekarang", use_container_width=True, type="primary"):
    if not gemini_key or not td_key:
        st.error("Sila masukkan Gemini API Key dan TwelveData API Key dahulu.")
    else:
        decimals, point_size = get_price_config(symbol)
        spread_price = round(float(spread_points) * point_size, decimals)
        is_high_spread = (mode_label == "SCALPING" and spread_points > max_spread_scalp)
        spread_warning = (
            f"AMARAN: Spread ({spread_points} pts) melebihi had {max_spread_scalp} pts untuk scalping."
            if is_high_spread else "NORMAL"
        )

        if is_high_spread:
            st.warning(f"⚠️ Spread ({spread_points} pts / {spread_price}) melebihi had scalping ({max_spread_scalp} pts). Risiko kos spread tinggi.")

        with st.spinner(f"Menganalisa {symbol} [{htf} → {ltf}] | Spread: {spread_points} pts..."):
            df_htf, err1 = get_market_data(symbol, htf, td_key)
            df_ltf, err2 = get_market_data(symbol, ltf, td_key)

            if err1 or err2:
                st.error(f"Gagal tarik data: {err1 or err2}")
            else:
                latest_price = round(float(df_ltf.iloc[-1]["close"]), decimals)
                markers_htf = find_all_engulfings(df_htf)
                markers_ltf = find_all_engulfings(df_ltf)

                last_htf = markers_htf[-1]["type"] if markers_htf else "NONE"
                last_ltf = markers_ltf[-1]["type"] if markers_ltf else "NONE"

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Harga", latest_price)
                c2.metric("Spread", f"{int(spread_points)}pt")
                c3.metric(f"Eng ({htf})", last_htf.replace("_ENGULFING", ""))
                c4.metric(f"Eng ({ltf})", last_ltf.replace("_ENGULFING", ""))

                try:
                    result = analyze_mtf_with_ai(
                        df_htf, df_ltf, symbol, mode_label, htf, ltf,
                        markers_htf, markers_ltf, spread_points, spread_price, spread_warning, gemini_key
                    )
                    ai_levels = extract_ai_levels(result, decimals)

                    st.success("Analisa Selesai!")
                    st.markdown(result)

                    tab1, tab2 = st.tabs([f"📊 Chart {ltf} (Entry & AI)", f"📈 Chart {htf} (Struktur)"])
                    with tab1:
                        st.plotly_chart(
                            build_chart(df_ltf, symbol, ltf, markers_ltf, ai_levels=ai_levels),
                            use_container_width=True
                        )
                    with tab2:
                        st.plotly_chart(
                            build_chart(df_htf, symbol, htf, markers_htf, ai_levels=None),
                            use_container_width=True
                        )

                except Exception as e:
                    st.error(f"Ralat AI: {e}")
                    st.plotly_chart(build_chart(df_ltf, symbol, ltf, markers_ltf), use_container_width=True)
