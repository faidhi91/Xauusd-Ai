import streamlit as st
import requests
import pandas as pd
import numpy as np
from google import genai
import plotly.graph_objects as go
import json
import re

st.set_page_config(page_title="XAUUSD AI OrderFlow & S&R Scanner", page_icon="🥇", layout="centered")

st.title("🥇 XAU/USD AI Scanner (Order Block & Order Flow)")
st.caption("Arah: W, D1, H4 • Entry: H4, H1, M30 (Engulfing & Doji Dimakan) • S&R • Kekuatan BUY/SELL")

with st.expander("⚙️ Tetapan API Key", expanded=False):
    gemini_key = st.text_input("Gemini API Key", type="password", value=st.secrets.get("GEMINI_API_KEY", ""))
    td_key = st.text_input("TwelveData API Key", type="password", value=st.secrets.get("TWELVEDATA_API_KEY", ""))

col1, col2 = st.columns(2)
with col1:
    symbol = st.selectbox("Pair Fokus", ["XAU/USD", "EUR/USD", "GBP/USD", "BTC/USD"])
with col2:
    entry_tf_choice = st.selectbox("TF Trigger & Entry", ["30min", "1h", "4h"], index=1)

default_spread = 36 if "XAU" in symbol else (15 if "EUR" in symbol or "GBP" in symbol else 200)
col_s1, col_s2 = st.columns(2)
with col_s1:
    spread_points = st.number_input("Spread Broker (points)", min_value=0.0, max_value=5000.0, value=float(default_spread), step=1.0)
with col_s2:
    max_spread_warn = st.number_input("Had Max Spread (pts)", min_value=5.0, max_value=5000.0, value=60.0 if "XAU" in symbol else 300.0, step=5.0)

def get_price_config(sym):
    if "XAU" in sym or "BTC" in sym:
        return 2, 0.01
    return 5, 0.00001

def get_market_data(sym, tf, api_key, size=90):
    url = f"https://api.twelvedata.com/time_series?symbol={sym}&interval={tf}&outputsize={size}&apikey={api_key}"
    res = requests.get(url).json()
    if "values" not in res:
        return None, res.get("message", f"Ralat data {tf}")
    df = pd.DataFrame(res["values"]).iloc[::-1].reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(1.0) if "volume" in df.columns else 1.0
    return df, None

def is_doji(row):
    rng = row["high"] - row["low"]
    if rng <= 0:
        return False
    body = abs(row["close"] - row["open"])
    return (body / rng) <= 0.15

def find_patterns(df):
    """Kesan Engulfing biasa dan Doji Dimakan Candle (doji pada i-1 ditelan penuh oleh candle i)."""
    markers = []
    if len(df) < 3:
        return markers

    for i in range(1, len(df)):
        prev = df.iloc[i - 1]
        curr = df.iloc[i]

        # 1. Doji dimakan candle seterusnya
        if is_doji(prev):
            curr_high_body = max(curr["open"], curr["close"])
            curr_low_body = min(curr["open"], curr["close"])
            prev_high_body = max(prev["open"], prev["close"])
            prev_low_body = min(prev["open"], prev["close"])
            if curr_high_body >= prev_high_body and curr_low_body <= prev_low_body:
                direction = "BULLISH" if curr["close"] > curr["open"] else ("BEARISH" if curr["close"] < curr["open"] else "NEUTRAL")
                markers.append({
                    "index": i,
                    "datetime": curr["datetime"],
                    "price": curr["low"] if direction == "BULLISH" else curr["high"],
                    "type": f"DOJI_DIMAKAN_{direction}"
                })
                continue

        # 2. Bullish Engulfing
        if prev["close"] < prev["open"] and curr["close"] > curr["open"]:
            if curr["close"] >= prev["open"] and curr["open"] <= prev["close"]:
                markers.append({
                    "index": i,
                    "datetime": curr["datetime"],
                    "price": curr["low"],
                    "type": "BULLISH_ENGULFING"
                })

        # 3. Bearish Engulfing
        if prev["close"] > prev["open"] and curr["close"] < curr["open"]:
            if curr["open"] >= prev["close"] and curr["close"] <= prev["open"]:
                markers.append({
                    "index": i,
                    "datetime": curr["datetime"],
                    "price": curr["high"],
                    "type": "BEARISH_ENGULFING"
                })

    return markers

def calculate_snr_and_ob(df, decimals):
    """Kira paras S&R dan Order Block (Bullish/Bearish OB) tanpa Fibonacci."""
    window = df.tail(60).copy().reset_index(drop=True)
    swing_highs, swing_lows = [], []

    for i in range(2, len(window) - 2):
        h = window.loc[i, "high"]
        l = window.loc[i, "low"]
        if h >= window.loc[i-1, "high"] and h >= window.loc[i-2, "high"] and h >= window.loc[i+1, "high"] and h >= window.loc[i+2, "high"]:
            swing_highs.append(round(float(h), decimals))
        if l <= window.loc[i-1, "low"] and l <= window.loc[i-2, "low"] and l <= window.loc[i+1, "low"] and l <= window.loc[i+2, "low"]:
            swing_lows.append(round(float(l), decimals))

    current_price = float(window.iloc[-1]["close"])
    all_levels = sorted(list(set(swing_highs + swing_lows)))
    supports = sorted([lvl for lvl in all_levels if lvl <= current_price], reverse=True)[:3]
    resistances = sorted([lvl for lvl in all_levels if lvl > current_price])[:3]

    # Kira Order Block asas berdasarkan impuls kuat (displacement)
    ranges = (window["high"] - window["low"]).replace(0, np.nan)
    avg_rng = ranges.mean() if not ranges.isna().all() else 1.0

    bullish_obs = []
    bearish_obs = []

    for i in range(1, len(window) - 1):
        prev = window.iloc[i - 1]
        imp = window.iloc[i]
        imp_rng = imp["high"] - imp["low"]
        imp_body = abs(imp["close"] - imp["open"])

        # Bullish OB: candle bearish sebelum impuls bullish kuat yang menembusi high sebelumnya
        if prev["close"] < prev["open"] and imp["close"] > imp["open"] and imp_rng >= 1.5 * avg_rng and imp_body > 0.55 * imp_rng and imp["high"] > prev["high"]:
            bullish_obs.append({
                "low": round(float(prev["low"]), decimals),
                "high": round(float(prev["high"]), decimals)
            })

        # Bearish OB: candle bullish sebelum impuls bearish kuat yang menembusi low sebelumnya
        if prev["close"] > prev["open"] and imp["close"] < imp["open"] and imp_rng >= 1.5 * avg_rng and imp_body > 0.55 * imp_rng and imp["low"] < prev["low"]:
            bearish_obs.append({
                "low": round(float(prev["low"]), decimals),
                "high": round(float(prev["high"]), decimals)
            })

    return {
        "supports": supports,
        "resistances": resistances,
        "bullish_obs": bullish_obs[-2:],
        "bearish_obs": bearish_obs[-2:],
        "bias_structure": "BULLISH" if current_price > np.mean(all_levels[-4:]) if len(all_levels) >= 4 else (
            "BULLISH" if window.iloc[-1]["close"] >= window.iloc[0]["open"] else "BEARISH"
        )
    }

def calculate_order_flow_strength(df):
    """Kira anggaran kekuatan BUY vs SELL (%) berdasarkan order flow (delta tekanan close, volume & momentum)."""
    sub = df.tail(20).copy()
    buy_power = 0.0
    sell_power = 0.0

    for idx, (_, row) in enumerate(sub.iterrows()):
        rng = row["high"] - row["low"]
        vol = float(row["volume"]) if float(row["volume"]) > 0 else 1.0
        weight = np.log1p(vol) * (1.0 + 0.08 * idx)  # pemberat lebih tinggi untuk candle terkini

        if rng > 0:
            # Kedudukan close dalam julat candle (0 = paling bawah/sell, 1 = paling atas/buy)
            buy_ratio = (row["close"] - row["low"]) / rng
            sell_ratio = 1.0 - buy_ratio
        else:
            buy_ratio, sell_ratio = 0.5, 0.5

        buy_power += buy_ratio * weight
        sell_power += sell_ratio * weight

    total = buy_power + sell_power
    if total <= 0:
        return 50.0, 50.0, "SEIMBANG"

    buy_pct = round(float((buy_power / total) * 100), 1)
    sell_pct = round(float(100.0 - buy_pct), 1)

    if buy_pct >= 56.0:
        dominant = "DOMINAN BUY"
    elif sell_pct >= 56.0:
        dominant = "DOMINAN SELL"
    else:
        dominant = "SEIMBANG / BERCAMPUR"

    return buy_pct, sell_pct, dominant

def infer_tf_direction(df):
    if df is None or len(df) < 5:
        return "TIDAK JELAS"
    first_open = df.iloc[0]["open"]
    last_close = df.iloc[-1]["close"]
    recent_mid = df.tail(5)["close"].mean()
    older_mid = df.iloc[-15:-5]["close"].mean() if len(df) >= 15 else df.head(5)["close"].mean()

    if last_close > first_open and recent_mid > older_mid:
        return "BULLISH"
    elif last_close < first_open and recent_mid < older_mid:
        return "BEARISH"
    return "RANGING / SIDEWAYS"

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

def build_chart(df, sym, tf_label, markers, snr_ob, ai_levels=None):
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

    # Lukis Order Blocks (Bullish OB hijau muda, Bearish OB merah muda)
    for ob in snr_ob.get("bullish_obs", []):
        fig.add_hrect(
            y0=ob["low"], y1=ob["high"],
            fillcolor="rgba(0, 230, 118, 0.12)",
            line_width=1, line_dash="dot", line_color="rgba(0, 230, 118, 0.6)",
            annotation_text="Bull OB", annotation_position="top right", annotation_font_color="#00E676"
        )
    for ob in snr_ob.get("bearish_obs", []):
        fig.add_hrect(
            y0=ob["low"], y1=ob["high"],
            fillcolor="rgba(255, 82, 82, 0.12)",
            line_width=1, line_dash="dot", line_color="rgba(255, 82, 82, 0.6)",
            annotation_text="Bear OB", annotation_position="bottom right", annotation_font_color="#FF5252"
        )

    # Paras S&R
    for s in snr_ob["supports"]:
        fig.add_hline(y=s, line_width=1, line_dash="dot", line_color="#4DB6AC", annotation_text=f"S: {s}", annotation_position="bottom left", annotation_font_color="#4DB6AC")
    for r in snr_ob["resistances"]:
        fig.add_hline(y=r, line_width=1, line_dash="dot", line_color="#F06292", annotation_text=f"R: {r}", annotation_position="top left", annotation_font_color="#F06292")

    # Penanda Engulfing & Doji Dimakan Candle
    bull_x, bull_y, bull_lbl = [], [], []
    bear_x, bear_y, bear_lbl = [], [], []

    for m in markers:
        if m["index"] in valid_indices:
            row = df.loc[m["index"]]
            mtype = m["type"]
            if "BULLISH" in mtype:
                bull_x.append(row["datetime"])
                bull_y.append(row["low"])
                bull_lbl.append("▲ DOJI-BE" if "DOJI" in mtype else "▲ BE")
            elif "BEARISH" in mtype:
                bear_x.append(row["datetime"])
                bear_y.append(row["high"])
                bear_lbl.append("▼ DOJI-SE" if "DOJI" in mtype else "▼ SE")

    if bull_x:
        fig.add_trace(go.Scatter(
            x=bull_x, y=bull_y, mode="markers+text", name="Bullish Engulf / Doji Dimakan",
            text=bull_lbl, textposition="bottom center",
            marker=dict(symbol="triangle-up", size=11, color="#00E676"),
            textfont=dict(color="#00E676", size=9)
        ))
    if bear_x:
        fig.add_trace(go.Scatter(
            x=bear_x, y=bear_y, mode="markers+text", name="Bearish Engulf / Doji Dimakan",
            text=bear_lbl, textposition="top center",
            marker=dict(symbol="triangle-down", size=11, color="#FF5252"),
            textfont=dict(color="#FF5252", size=9)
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
                    y=val, line_width=1.5, line_dash=dash_style, line_color=color,
                    annotation_text=f"{label}: {val}", annotation_position="top left", annotation_font_color=color
                )

    fig.update_layout(
        title=dict(text=f"{sym} — {tf_label}", y=0.98, x=0.02, xanchor="left"),
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=460,
        margin=dict(l=10, r=10, t=75, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0)
    )
    return fig

def analyze_with_ai(sym, entry_tf, dir_summary, entry_patterns_summary, snr_ob_summary, of_summary, spread_pts, spread_price, spread_warning, api_key):
    client = genai.Client(api_key=api_key)

    prompt = f"""
    Anda ialah penganalisis teknikal institusi untuk {sym}. JANGAN gunakan Fibonacci.
    Gunakan:
    - Arah struktur TF besar (W, D1, H4)
    - Trigger Engulfing dan "Doji Dimakan Candle" pada TF H4, H1, M30 (fokus pada {entry_tf})
    - Support & Resistance (S&R), Order Block (OB), dan Order Flow (kekuatan BUY vs SELL)
    - Validasi ketat sama ada setup VALID atau TIDAK VALID.

    SPREAD BROKER:
    - {spread_pts} points (~{spread_price} pergerakan harga) | {spread_warning}

    ARAH TF BESAR (W, D1, H4):
    - {json.dumps(dir_summary)}

    CORAK ENGULFING & DOJI DIMAKAN CANDLE (H4, H1, M30):
    - {json.dumps(entry_patterns_summary)}

    S&R & ORDER BLOCK:
    - {json.dumps(snr_ob_summary)}

    ORDER FLOW (KEKUATAN BUY vs SELL):
    - {json.dumps(of_summary)}

    PERATURAN VALIDASI KETAT:
    1. Setup hanya VALID (BUY / SELL) jika arah selari dengan struktur TF besar (W/D1/H4), mendapat pengesahan Engulfing atau Doji Dimakan Candle pada TF entry (H4/H1/M30), berhampiran S&R atau Order Block, dan kekuatan Order Flow (BUY/SELL) menyokong arah tersebut.
    2. Jika syarat tidak cukup, berlawanan arah tanpa penolakan jelas, atau spread terlalu tinggi untuk setup semasa, beri keputusan WAIT dan status TIDAK VALID, serta letakkan 0 pada Entry/SL/TP.

    Jawab dalam Bahasa Melayu mengikut format tepat ini:
    - **Status Validasi:** [VALID / TIDAK VALID]
    - **Keputusan Signal:** [{entry_tf} — BUY / SELL / WAIT]
    - **Kekuatan Pasaran:** [BUY XX% | SELL YY% — Dominan...]
    - **Kadar Keyakinan:** [0-100%]
    - **Zon Entry:** [Harga atau 0]
    - **Stop Loss (SL):** [Harga atau 0]
    - **Take Profit 1 (TP1):** [Harga atau 0]
    - **Take Profit 2 (TP2):** [Harga atau 0]
    - **Analisa Menyeluruh:** [4-5 ayat padat mengenai arah W/D1/H4, Engulfing/Doji Dimakan di H4/H1/M30, S&R/Order Block, Order Flow BUY/SELL, dan sebab VALID atau WAIT]
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

if st.button(f"🔍 Scan & Validasi ({entry_tf_choice})", use_container_width=True, type="primary"):
    if not gemini_key or not td_key:
        st.error("Sila masukkan Gemini API Key dan TwelveData API Key dahulu.")
    else:
        decimals, point_size = get_price_config(symbol)
        spread_price = round(float(spread_points) * point_size, decimals)
        is_high_spread = spread_points > max_spread_warn
        spread_warning = (
            f"AMARAN: Spread ({spread_points} pts) melebihi had {max_spread_warn} pts."
            if is_high_spread else "NORMAL"
        )
        if is_high_spread:
            st.warning(f"⚠️ Spread ({spread_points} pts / {spread_price}) melebihi had ({max_spread_warn} pts).")

        with st.spinner(f"Menarik W, D1, H4, H1, M30 & mengira Order Block + Order Flow untuk {symbol}..."):
            tfs_needed = ["1week", "1day", "4h", "1h", "30min"]
            data_map = {}
            err_msg = None

            for tf in tfs_needed:
                df_tmp, err_tmp = get_market_data(symbol, tf, td_key, size=80)
                if err_tmp:
                    err_msg = f"{tf}: {err_tmp}"
                    break
                data_map[tf] = df_tmp

            if err_msg:
                st.error(f"Gagal tarik data: {err_msg}")
            else:
                df_w = data_map["1week"]
                df_d1 = data_map["1day"]
                df_h4 = data_map["4h"]
                df_h1 = data_map["1h"]
                df_m30 = data_map["30min"]

                # 1. Arah W, D1, H4
                dir_summary = {
                    "W (1week)": infer_tf_direction(df_w),
                    "D1 (1day)": infer_tf_direction(df_d1),
                    "H4 (4h)": infer_tf_direction(df_h4),
                }

                # 2. Engulfing & Doji Dimakan Candle pada H4, H1, M30
                markers_h4 = find_patterns(df_h4)
                markers_h1 = find_patterns(df_h1)
                markers_m30 = find_patterns(df_m30)

                entry_patterns_summary = {
                    "H4": markers_h4[-2:] if markers_h4 else [],
                    "H1": markers_h1[-2:] if markers_h1 else [],
                    "M30": markers_m30[-2:] if markers_m30 else [],
                }

                # 3. S&R & Order Block pada TF utama & TF pilihan
                snr_ob_h4 = calculate_snr_and_ob(df_h4, decimals)
                snr_ob_entry = calculate_snr_and_ob(data_map[entry_tf_choice], decimals)

                snr_ob_summary = {
                    "H4_SNR_OB": snr_ob_h4,
                    f"{entry_tf_choice}_SNR_OB": snr_ob_entry,
                }

                # 4. Order Flow (Kekuatan BUY vs SELL)
                buy_h1, sell_h1, dom_h1 = calculate_order_flow_strength(df_h1)
                buy_ent, sell_ent, dom_ent = calculate_order_flow_strength(data_map[entry_tf_choice])

                of_summary = {
                    f"{entry_tf_choice}_order_flow": {"buy_pct": buy_ent, "sell_pct": sell_ent, "status": dom_ent},
                    "H1_order_flow": {"buy_pct": buy_h1, "sell_pct": sell_h1, "status": dom_h1},
                }

                latest_price = round(float(data_map[entry_tf_choice].iloc[-1]["close"]), decimals)

                # Paparan pantas Arah & Kekuatan BUY vs SELL
                st.markdown("#### Arah TF Besar (W / D1 / H4)")
                d1, d2, d3 = st.columns(3)
                d1.metric("W", dir_summary["W (1week)"])
                d2.metric("D1", dir_summary["D1 (1day)"])
                d3.metric("H4", dir_summary["H4 (4h)"])

                st.markdown(f"#### Kekuatan Order Flow ({entry_tf_choice}) — Harga: {latest_price}")
                o1, o2, o3 = st.columns(3)
                o1.metric("Kekuatan BUY", f"{buy_ent}%")
                o2.metric("Kekuatan SELL", f"{sell_ent}%")
                o3.metric("Aliran", dom_ent)

                try:
                    result = analyze_with_ai(
                        symbol, entry_tf_choice, dir_summary, entry_patterns_summary,
                        snr_ob_summary, of_summary, spread_points, spread_price, spread_warning, gemini_key
                    )
                    ai_levels = extract_ai_levels(result, decimals)

                    st.success("Analisa Selesai!")
                    st.markdown(result)

                    tab1, tab2, tab3 = st.tabs([f"📊 {entry_tf_choice} (Entry & OB)", "📈 H1 (OB & Corak)", "🧭 H4 (Arah & OB)"])
                    with tab1:
                        st.plotly_chart(
                            build_chart(data_map[entry_tf_choice], symbol, entry_tf_choice, find_patterns(data_map[entry_tf_choice]), snr_ob_entry, ai_levels=ai_levels),
                            use_container_width=True
                        )
                    with tab2:
                        st.plotly_chart(
                            build_chart(df_h1, symbol, "1h", markers_h1, calculate_snr_and_ob(df_h1, decimals), ai_levels=None),
                            use_container_width=True
                        )
                    with tab3:
                        st.plotly_chart(
                            build_chart(df_h4, symbol, "4h", markers_h4, snr_ob_h4, ai_levels=None),
                            use_container_width=True
                        )

                except Exception as e:
                    st.error(f"Ralat AI: {e}")
