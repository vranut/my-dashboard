import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from pathlib import Path

# ==========================================
# 🛠️ UTILS: SMART PATH FINDER
# ==========================================
def find_data_file(filename):
    """ค้นหาไฟล์ data ไม่ว่าจะรันจากโฟลเดอร์ไหน"""
    # รายชื่อ Folder ที่เป็นไปได้
    possible_dirs = [
        Path("data"),                   # อยู่ข้างๆ
        Path("PVD/data"),               # อยู่ใน subfolder
        Path("../data"),                # อยู่ข้างนอก
        Path.cwd() / "data",            # path ปัจจุบัน
        Path(__file__).parent / "data"  # path เดียวกับไฟล์นี้
    ]
    
    for d in possible_dirs:
        file_path = d / filename
        if file_path.exists():
            return file_path
    return None

# ==========================================
# 🧠 LOGIC 1: PVD SMART HYBRID (Embedded)
# ==========================================
class PVDSmartHybrid_Embedded:
    """ ยก Logic มาไว้ที่นี่เลย เพื่อตัดปัญหา Import ไม่เจอ """
    def __init__(self):
        self.lookback = 3
        self.vol_window = 6
        self.target_vol = 0.20
        self.cap_thai = 0.50
        self.cap_global = 1.00
        self.threshold = -0.03
    
    def run(self):
        # 1. Load Data with Smart Finder
        f_thai = find_data_file("EGAT2_THAI.csv")
        f_world = find_data_file("EGAT5_GLOBAL.csv")
        f_bond = find_data_file("EGAT1_BOND.csv")
        
        if not all([f_thai, f_world, f_bond]):
            missing = []
            if not f_thai: missing.append("EGAT2_THAI.csv")
            if not f_world: missing.append("EGAT5_GLOBAL.csv")
            if not f_bond: missing.append("EGAT1_BOND.csv")
            return f"MISSING_FILES: {', '.join(missing)}"

        try:
            df_th = pd.read_csv(f_thai, index_col=0, parse_dates=True)
            df_gl = pd.read_csv(f_world, index_col=0, parse_dates=True)
            df_bd = pd.read_csv(f_bond, index_col=0, parse_dates=True)
            
            # Merge & Adjust Div
            monthly_factor = (1 + 0.03) ** (1/12)
            df = pd.DataFrame({
                'THAI': df_th['Close'] * [monthly_factor ** i for i in range(len(df_th))],
                'GLOBAL': df_gl['Close'],
                'BOND': df_bd['Close']
            }).dropna()
            df = df[df.index >= '2000-01-01']
            
            # 2. Indicators
            df['Ret_TH'] = df['THAI'].pct_change(self.lookback)
            df['Ret_GL'] = df['GLOBAL'].pct_change(self.lookback)
            df['Vol_TH'] = df['THAI'].pct_change().rolling(self.vol_window).std() * np.sqrt(12)
            df['Vol_GL'] = df['GLOBAL'].pct_change().rolling(self.vol_window).std() * np.sqrt(12)
            
            # 3. Loop Strategy
            allocations = [] 
            nav = [100.0]
            
            for i in range(len(df)):
                if i == 0:
                    allocations.append((0.0, 0.0, 1.0))
                    continue
                
                # NAV Update
                prev_w = allocations[-1]
                r_th = df['THAI'].iloc[i] / df['THAI'].iloc[i-1] - 1
                r_gl = df['GLOBAL'].iloc[i] / df['GLOBAL'].iloc[i-1] - 1
                r_bd = df['BOND'].iloc[i] / df['BOND'].iloc[i-1] - 1
                port_ret = prev_w[0]*r_th + prev_w[1]*r_gl + prev_w[2]*r_bd
                nav.append(nav[-1] * (1 + port_ret))
                
                # Logic
                if i < max(self.lookback, self.vol_window):
                    allocations.append((0.0, 0.0, 1.0))
                    continue
                    
                row = df.iloc[i]
                w_th, w_gl = 0.0, 0.0
                
                if row['Ret_TH'] > row['Ret_GL']:
                    if row['Ret_TH'] > self.threshold:
                        w_th = min(self.target_vol/row['Vol_TH'] if row['Vol_TH']>0 else 1, self.cap_thai)
                        if (1-w_th) > 0.01 and row['Ret_GL'] > self.threshold:
                            w_gl = min(self.target_vol/row['Vol_GL'] if row['Vol_GL']>0 else 1, 1-w_th)
                else:
                    if row['Ret_GL'] > self.threshold:
                        w_gl = min(self.target_vol/row['Vol_GL'] if row['Vol_GL']>0 else 1, self.cap_global)
                
                allocations.append((w_th, w_gl, 1.0 - w_th - w_gl))
                
            df['Strategy_NAV'] = nav
            df['W_TH'] = [a[0] for a in allocations]
            df['W_GL'] = [a[1] for a in allocations]
            df['Signal'] = np.where(df['W_TH'] > df['W_GL'], 'THAI Hybrid', 
                           np.where(df['W_GL'] > 0.01, 'GLOBAL', 'BOND'))
            return df
            
        except Exception as e:
            return f"PROCESS_ERROR: {str(e)}"

# ==========================================
# 🧠 LOGIC 2: BREAKOUT STRATEGY (Synced)
# ==========================================
def run_breakout_logic(df, ema_fast, ema_slow, breakout_period, stddev_period, stop_multiplier, risk_capital, vol_target):
    df = df.copy()
    
    # Indicators
    df['EMA_Fast'] = df['Close'].ewm(span=ema_fast, adjust=False).mean()
    df['EMA_Slow'] = df['Close'].ewm(span=ema_slow, adjust=False).mean()
    df['Bull_Market'] = (df['EMA_Fast'] > df['EMA_Slow']).astype(int)
    df['Highest_High'] = df['High'].rolling(window=breakout_period).max().shift(1)
    df['Breakout'] = (df['Close'] > df['Highest_High']).astype(int)
    df['Daily_Vol'] = df['Close'].pct_change().rolling(window=stddev_period).std()
    
    # Simulation
    n = len(df)
    stop_curve = np.full(n, np.nan)
    pos_status = np.zeros(n)
    buy_sig = np.full(n, np.nan)
    sell_sig = np.full(n, np.nan)
    pos_size_hist = np.zeros(n)
    
    in_pos = False
    peak = 0.0
    stop = 0.0
    size_units = 0.0
    
    closes = df['Close'].values
    highs = df['High'].values
    bulls = df['Bull_Market'].values
    breaks = df['Breakout'].values
    vols = df['Daily_Vol'].fillna(0).values
    
    for i in range(1, n):
        vol_price = vols[i] * closes[i]
        
        if not in_pos:
            if bulls[i] and breaks[i]:
                in_pos = True
                peak = highs[i]
                stop = peak - (stop_multiplier * vol_price)
                stop_curve[i] = stop
                pos_status[i] = 1
                buy_sig[i] = closes[i]
                
                # Calculate Size
                if vols[i] > 0:
                    size_usd = (risk_capital * vol_target) / vols[i]
                    size_units = size_usd / closes[i]
                pos_size_hist[i] = size_units
            else:
                pos_status[i] = 0
        else:
            if highs[i] > peak:
                peak = highs[i]
                stop = peak - (stop_multiplier * vol_price)
            
            if closes[i] < stop or not bulls[i]:
                in_pos = False
                peak = 0.0
                stop_curve[i] = stop
                pos_status[i] = 0
                sell_sig[i] = closes[i]
                size_units = 0.0
            else:
                stop_curve[i] = stop
                pos_status[i] = 1
                pos_size_hist[i] = size_units
                
    df['Stop_Price'] = stop_curve
    df['In_Position'] = pos_status
    df['Buy_Signal'] = buy_sig
    df['Sell_Signal'] = sell_sig
    df['Size_Units'] = pos_size_hist
    return df

# ==========================================
# 🎨 UI: DASHBOARD LAYOUT
# ==========================================
st.set_page_config(page_title="GhostForge Command Center", page_icon="🦅", layout="wide")
st.title("🦅 GhostForge Command Center")
st.markdown("---")

# --- PART 1: PVD ---
st.header("1️⃣ PVD Smart Hybrid Portfolio")

# Load PVD
pvd_sys = PVDSmartHybrid_Embedded()
df_pvd = pvd_sys.run()

if isinstance(df_pvd, str):
    if "MISSING_FILES" in df_pvd:
        st.error(f"❌ {df_pvd}")
        st.warning("📂 กรุณาตรวจสอบว่ามีโฟลเดอร์ 'data' และไฟล์ CSV (EGAT1, 2, 5) อยู่ข้างๆ ไฟล์นี้หรือไม่")
    else:
        st.error(f"❌ Error: {df_pvd}")
else:
    # Show Metrics
    st.subheader("📊 Asset Performance (Last 3 Months)")
    if len(df_pvd) >= 4:
        r_th = df_pvd['THAI'].iloc[-1]/df_pvd['THAI'].iloc[-4] - 1
        r_gl = df_pvd['GLOBAL'].iloc[-1]/df_pvd['GLOBAL'].iloc[-4] - 1
        r_bd = df_pvd['BOND'].iloc[-1]/df_pvd['BOND'].iloc[-4] - 1
    else:
        r_th, r_gl, r_bd = 0,0,0
        
    c1, c2, c3 = st.columns(3)
    c1.metric("🇹🇭 THAI (3M)", f"{r_th*100:+.2f}%")
    c2.metric("🌎 GLOBAL (3M)", f"{r_gl*100:+.2f}%")
    c3.metric("🛡️ BOND (3M)", f"{r_bd*100:+.2f}%")
    
    # Show History Table
    st.subheader("📜 Recent Adjustments")
    hist = df_pvd.tail(3).copy()
    disp = pd.DataFrame({
        'Date': hist.index.strftime('%Y-%m-%d'),
        'Signal': hist['Signal'],
        'Thai %': (hist['W_TH']*100).map('{:.1f}%'.format),
        'Global %': (hist['W_GL']*100).map('{:.1f}%'.format),
        'Bond %': ((1-hist['W_TH']-hist['W_GL'])*100).map('{:.1f}%'.format),
        'NAV': hist['Strategy_NAV'].map('{:,.2f}'.format)
    })
    st.table(disp.reset_index(drop=True))

st.markdown("---")

# --- PART 2: BREAKOUT TRADER ---
st.header("2️⃣ Breakout Trader (Position Sizing)")

with st.sidebar:
    st.header("🛠️ Trading Config")
    symbol = st.text_input("Symbol", "BTC-USD")
    capital = st.number_input("Portfolio Capital ($)", 10000.0)
    vol_target = st.slider("Vol Target (Annual)", 0.1, 1.0, 0.40)
    
    st.caption("Strategy Params")
    p_fast, p_slow = 50, 120
    p_break, p_mult, p_std = 30, 6.0, 40

# Load Market Data
@st.cache_data(ttl=3600)
def get_market_data(sym):
    try:
        df = yf.download(sym, period='1y', interval='1h', progress=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        agg = {'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}
        if not all(c in df.columns for c in agg): return None
        return df.resample('4h').agg(agg).dropna()
    except: return None

data = get_market_data(symbol)

if data is not None and not data.empty:
    daily_vol_tgt = vol_target / np.sqrt(365)
    res = run_breakout_logic(data, p_fast, p_slow, p_break, p_std, p_mult, capital, daily_vol_tgt)
    last = res.iloc[-1]
    
    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    is_bull = last['Bull_Market'] == 1
    in_pos = last['In_Position'] == 1
    
    c1.metric("Trend", "BULLISH 🐂" if is_bull else "BEARISH 🐻")
    c2.metric("Status", "🟢 HOLDING" if in_pos else "⚪ WAITING")
    
    # Position Sizing Display
    curr_price = last['Close']
    curr_vol = last['Daily_Vol']
    
    if in_pos:
        # Holding
        units = last['Size_Units']
        value = units * curr_price
        stop = last['Stop_Price']
        dist = curr_price - stop
        
        c3.metric("Trailing Stop", f"${stop:,.2f}", delta=f"-${dist:,.2f}")
        c4.metric("Current Size", f"{units:,.4f} Units", help=f"Value: ${value:,.2f}")
        st.success(f"✅ **HOLDING:** คุณควรถือครอง **{units:,.4f} {symbol.split('-')[0]}** (มูลค่าประมาณ ${value:,.2f})")
        
    else:
        # Waiting -> Calculate Next Trade
        if curr_vol > 0:
            next_usd = (capital * daily_vol_tgt) / curr_vol
            next_units = next_usd / curr_price
        else: next_units = 0
        
        next_brk = last['Highest_High']
        c3.metric("Watch Breakout", f"${next_brk:,.2f}")
        c4.metric("Next Trade Size", f"{next_units:,.4f} Units", help=f"Est Value: ${next_usd:,.2f}")
        
        if is_bull:
            st.info(f"👀 **WAITING:** ถ้าราคา Breakout ทะลุ **${next_brk:,.2f}** ให้เข้าซื้อจำนวน **{next_units:,.4f} Units**")
        else:
            st.warning(f"🐻 **BEARISH:** ตลาดเป็นขาลง ห้ามเข้าซื้อ (Trend Filter is Red)")

    # Chart
    st.subheader(f"System View: {symbol}")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=res.index, open=res['Open'], high=res['High'], low=res['Low'], close=res['Close'], name='Price'))
    fig.add_trace(go.Scatter(x=res.index, y=res['EMA_Fast'], line=dict(color='orange', width=1), name='EMA 50'))
    fig.add_trace(go.Scatter(x=res.index, y=res['EMA_Slow'], line=dict(color='blue', width=1), name='EMA 120'))
    
    # Stop & Markers
    mask_pos = res['In_Position'] == 1
    fig.add_trace(go.Scatter(x=res[mask_pos].index, y=res[mask_pos]['Stop_Price'], mode='markers', marker=dict(color='red', size=3), name='Stop'))
    
    buys = res[~res['Buy_Signal'].isna()]
    fig.add_trace(go.Scatter(x=buys.index, y=buys['Buy_Signal']*0.98, mode='markers', marker=dict(color='green', size=10, symbol='triangle-up'), name='Buy'))
    
    sells = res[~res['Sell_Signal'].isna()]
    fig.add_trace(go.Scatter(x=sells.index, y=sells['Sell_Signal']*1.02, mode='markers', marker=dict(color='red', size=10, symbol='triangle-down'), name='Sell'))
    
    fig.update_layout(height=600, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, width="stretch")

else:
    st.error("Cannot load market data.")