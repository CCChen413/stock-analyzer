import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import linregress
import warnings
import plotly.graph_objects as go
warnings.filterwarnings('ignore')

# ==========================================
# 1. 核心量化分析引擎 (負責算數學與邏輯)
# ==========================================
class PureQuantAnalyzer:
    def __init__(self, ticker: str):
        self.ticker = ticker.upper()
        if self.ticker.endswith(".TW") or self.ticker.endswith(".TWO"):
            self.market = "台股 (TW)"
            self.benchmark_ticker = "^TWII"
        else:
            self.market = "美股 (US)"
            self.benchmark_ticker = "SPY"

        self.df = self._fetch_data(self.ticker)
        self.benchmark = self._fetch_data(self.benchmark_ticker)
        
        self.pattern_signal = None
        self.w_bottom_found = False
        self.total_score = 0
        self.score_details = []
        self.buy_zone = (0.0, 0.0)
        self.target = 0.0
        self.stop = 0.0

    def _fetch_data(self, ticker: str) -> pd.DataFrame:
        df = yf.download(ticker, period="1y", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.dropna(inplace=True)
        return df

    def build_all_indicators(self):
        df = self.df
        df['TR'] = np.maximum(df['High'] - df['Low'], np.abs(df['High'] - df['Close'].shift(1)))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        df['Vol_SMA20'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Surge'] = df['Volume'] > (df['Vol_SMA20'] * 1.5)
        
        df['SMA_5'] = df['Close'].rolling(window=5).mean()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['Golden_Cross'] = (df['SMA_5'] > df['SMA_20']) & (df['SMA_5'].shift(1) <= df['SMA_20'].shift(1))
        df['Death_Cross'] = (df['SMA_5'] < df['SMA_20']) & (df['SMA_5'].shift(1) >= df['SMA_20'].shift(1))
        
        body = df['Close'] - df['Open']
        range_tot = df['High'] - df['Low'] + 1e-8
        df['Big_Yang'] = (body > 0) & ((np.abs(body) / range_tot) > 0.7)
        
        df['Resistance'] = df['High'].rolling(window=20).max()
        df['Support'] = df['Low'].rolling(window=20).min()
        df['Breakout'] = (df['Close'] > df['Resistance'].shift(1))
        
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        df['RSI'] = 100 - (100 / (1 + (gain / loss)))
        
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist'] = df['MACD'] - df['Signal_Line']

        stock_ret = df['Close'].pct_change(20)
        bench_ret = self.benchmark['Close'].pct_change(20).reindex(df.index).ffill().fillna(0)
        df['RS_Score'] = stock_ret - bench_ret

    def detect_geometry_patterns(self):
        prices = self.df['Close'].values
        lookback = 90
        peaks, _ = find_peaks(prices[-lookback:], distance=5)
        troughs, _ = find_peaks(-prices[-lookback:], distance=5)
        
        if len(peaks) >= 2 and len(troughs) >= 2:
            slope_high, _, _, _, _ = linregress(peaks, prices[-lookback:][peaks])
            slope_low, _, _, _, _ = linregress(troughs, prices[-lookback:][troughs])
            if slope_high < 0 and slope_low < 0 and abs(slope_high) > abs(slope_low):
                self.pattern_signal = "下降楔形 (潛在看漲)"
            elif slope_high > 0 and slope_low > 0 and slope_high < slope_low:
                self.pattern_signal = "上升楔形 (潛在看跌)"

        if len(troughs) >= 2 and len(peaks) >= 1:
            L1_idx, L2_idx = troughs[-2], troughs[-1]
            L1_price, L2_price = prices[-lookback:][L1_idx], prices[-lookback:][L2_idx]
            peaks_between = [p for p in peaks if L1_idx < p < L2_idx]
            
            if peaks_between and (abs(L1_price - L2_price) / L1_price < 0.03):
                H1_idx = max(peaks_between, key=lambda x: prices[-lookback:][x])
                neckline = prices[-lookback:][H1_idx]
                bottom = min(L1_price, L2_price)
                
                self.w_bottom_found = True
                self.buy_zone = (neckline * 0.99, neckline * 1.02)
                self.target = neckline + (neckline - bottom)
                self.stop = bottom * 0.98

    def decision_scoring_engine(self):
        self.build_all_indicators()
        self.detect_geometry_patterns()
        latest = self.df.iloc[-1]
        current_price = latest['Close']
        
        score = 0
        details = []

        if self.w_bottom_found:
            score += 30
            details.append("[+30分] 歷史走勢顯示 W底型態成型。")
        elif latest['Breakout'] and latest['Big_Yang']:
            score += 20
            details.append("[+20分] 近期出現大陽線帶量突破壓力線。")
        elif self.pattern_signal == "下降楔形 (潛在看漲)":
            score += 15
            details.append("[+15分] 歷史型態呈現下降楔形。")

        if latest['MACD_Hist'] > 0 and latest['MACD'] > latest['Signal_Line']:
            score += 15
            details.append("[+15分] MACD 呈多頭排列。")
        if latest['RS_Score'] > 0.01:
            score += 15
            details.append(f"[+15分] 走勢強於大盤 ({self.benchmark_ticker})。")
            
        self.total_score = score
        self.score_details = details
        
        if not self.w_bottom_found:
            self.buy_zone = (current_price - latest['ATR'] * 0.5, current_price + latest['ATR'] * 0.2)
            self.target = current_price + (latest['ATR'] * 2.5)
            self.stop = current_price - (latest['ATR'] * 1.5)

        potential_profit = self.target - current_price
        potential_loss = current_price - self.stop
        if potential_loss <= 0: potential_loss = 1e-5
        self.rrr = potential_profit / potential_loss

        self.action_signal = "⚪ 觀望 (Wait)"
        self.action_reason = "缺乏明顯動能，或目前價位盈虧比不佳。"

        if latest['Death_Cross'] or (current_price < latest['Support']):
            self.action_signal = "🔴 賣出 / 停損"
            self.action_reason = "趨勢轉弱或跌破重要支撐，應立即控制風險。"
        elif current_price >= self.target:
            self.action_signal = "🟡 停利 / 觀望"
            self.action_reason = f"現價已達或超過目標價！風險極高，切勿追高，可考慮獲利了結。"
        elif self.rrr < 1.0 and current_price > self.buy_zone[1]:
            self.action_signal = "⚪ 觀望等待拉回"
            self.action_reason = f"現價偏離最佳買點，實時盈虧比僅 {self.rrr:.2f} (風險大於獲利)，建議等待回測。"
        elif self.total_score >= 45 and self.rrr >= 1.5 and (self.buy_zone[0] <= current_price <= self.buy_zone[1]):
            self.action_signal = "🟢 絕佳進場"
            self.action_reason = f"技術面偏多且落入完美買區，實時盈虧比達 {self.rrr:.2f}。"
        elif self.rrr >= 1.0:
            self.action_signal = "🟢 試單進場"
            self.action_reason = f"現價盈虧比為 {self.rrr:.2f}，尚有上漲空間，可考慮小部位試單。"

        return latest


# ==========================================
# 2. 網頁渲染區 (Streamlit 負責畫面呈現)
# ==========================================
st.set_page_config(page_title="股票波段決策雷達", layout="centered")
st.title("🎯 股票波段決策雷達")
st.markdown("輸入股票代碼（美股直接輸入，台股上市加 `.TW`），系統將自動計算進出場位階與盈虧比。")

# 建立輸入框
ticker_input = st.text_input("🔍 請輸入股票代碼", value="TSLA").upper()
analyze_button = st.button("執行量化分析")

if analyze_button and ticker_input:
    with st.spinner(f'正在運算 {ticker_input} 的數據與型態...'):
        try:
            # 1. 呼叫我們寫好的引擎
            analyzer = PureQuantAnalyzer(ticker_input)
            latest = analyzer.decision_scoring_engine()
            current_price = latest['Close']
            
            # 2. 開始繪製網頁畫面
            st.divider()
            st.subheader(f"📊 {ticker_input} ({analyzer.market}) - 現價: ${current_price:.2f}")
            
            # --- 行動指南 (彩色提示框) ---
            if "買進" in analyzer.action_signal or "試單" in analyzer.action_signal or "絕佳" in analyzer.action_signal:
                st.success(f"**行動燈號：{analyzer.action_signal}**\n\n**解析**：{analyzer.action_reason}")
            elif "賣出" in analyzer.action_signal or "停損" in analyzer.action_signal:
                st.error(f"**行動燈號：{analyzer.action_signal}**\n\n**解析**：{analyzer.action_reason}")
            else:
                st.warning(f"**行動燈號：{analyzer.action_signal}**\n\n**解析**：{analyzer.action_reason}")
            
            # --- 實戰操作區間 (並排顯示) ---
            st.markdown("### 🎯 實戰操作區間")
            col1, col2, col3 = st.columns(3)
            col1.metric("買進防區 (Buy Zone)", f"${analyzer.buy_zone[0]:.2f} - ${analyzer.buy_zone[1]:.2f}")
            col2.metric("目標停利 (Target)", f"${analyzer.target:.2f}")
            col3.metric("嚴格停損 (Stop Loss)", f"${analyzer.stop:.2f}")
            
            # --- 數據儀表板 ---
            st.markdown("### ⚖️ 當下進出場指標")
            col_a, col_b = st.columns(2)
            col_a.metric("實時盈虧比 (RRR)", f"{analyzer.rrr:.2f}", help="大於 1.5 為佳，小於 1 代表風險高於潛在獲利。")
            col_b.metric("基礎多空分數", f"{analyzer.total_score} / 100", help="代表歷史趨勢強度。")
            
            # --- 底層評分明細 ---
            with st.expander("📝 展開查看底層技術面評分明細"):
                for detail in analyzer.score_details:
                    st.write(detail)

            # ==========================================
            # 🎨 新增：互動式 K 線圖與均線繪製區塊
            # ==========================================
            st.markdown("---")
            st.markdown("### 📊 實時技術線圖 (K線 + 均線)")
            
            # 建立圖表物件
            fig = go.Figure()

            # 1. 畫出 K 線圖 (Candlestick)
            fig.add_trace(go.Candlestick(
                x=analyzer.df.index,
                open=analyzer.df['Open'],
                high=analyzer.df['High'],
                low=analyzer.df['Low'],
                close=analyzer.df['Close'],
                name='K線',
                increasing_line_color='#ef5350', # 上漲紅色 (符合台股習慣，美股習慣可改為綠色)
                decreasing_line_color='#26a69a'  # 下跌綠色
            ))

            # 2. 畫出 5 日均線 (SMA 5)
            fig.add_trace(go.Scatter(
                x=analyzer.df.index,
                y=analyzer.df['SMA_5'],
                line=dict(color='orange', width=1.5),
                name='5日均線'
            ))

            # 3. 畫出 20 日均線 (SMA 20)
            fig.add_trace(go.Scatter(
                x=analyzer.df.index,
                y=analyzer.df['SMA_20'],
                line=dict(color='blue', width=1.5),
                name='20日均線'
            ))

            # 4. 如果有偵測到買進區間，畫出防守底線 (Stop Loss)
            if analyzer.stop > 0:
                fig.add_hline(y=analyzer.stop, line_dash="dash", line_color="red", 
                              annotation_text="嚴格停損線", annotation_position="bottom right")

            # 5. 美化圖表排版
            fig.update_layout(
                title=f"{ticker_input} 近期走勢",
                yaxis_title='股價',
                xaxis_title='日期',
                xaxis_rangeslider_visible=False, # 隱藏底部的拉桿，讓主圖更大
                height=500, # 設定圖表高度
                margin=dict(l=0, r=0, t=40, b=0),
                hovermode='x unified' # 滑鼠游標對齊顯示所有數據
            )

            # 在 Streamlit 網頁上顯示這張圖表
            st.plotly_chart(fig, use_container_width=True)
                    
        except Exception as e:
            st.error(f"分析過程中發生錯誤，請確認股票代碼是否正確。錯誤詳情: {e}")
