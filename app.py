import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from openai import OpenAI
import pdfplumber
import io
import requests
import smtplib
import ssl
import base64
import traceback

st.set_page_config(page_title="국내 주식 대시보드", page_icon="📈", layout="wide")

STOCKS = {
    "삼성전자": "005930.KS",
    "SK하이닉스": "000660.KS",
    "NAVER": "035420.KS",
    "카카오": "035720.KS",
    "LG전자": "066570.KS",
    "현대자동차": "005380.KS",
    "POSCO홀딩스": "005490.KS",
    "셀트리온": "068270.KS",
    "KB금융": "105560.KS",
    "삼성바이오로직스": "207940.KS",
    "한솔제지": "213500.KS",
    "클래시스": "214150.KS",
    "위메이드": "112040.KQ",
    "RISE KIS국고채30년Enhanced": "385560.KS",
}

st.title("📈 국내 주식 대시보드")
st.markdown("---")

# 사이드바 설정
st.sidebar.header("⚙️ 설정")

# API Key 입력
st.sidebar.markdown("### 🤖 AI 챗봇")
api_key = st.sidebar.text_input(
    "OpenAI API Key",
    type="password",
    placeholder="sk-...",
    help="GPT-4o-mini 챗봇 사용을 위한 OpenAI API 키를 입력하세요.",
)

st.sidebar.markdown("### 🏛️ DART 공시")
dart_api_key = st.sidebar.text_input(
    "DART API Key",
    value="d210f90b4f252e82f4dd208e5450acfd9fc37f02",
    type="password",
    help="금융감독원 DART OpenAPI 키 (https://opendart.fss.or.kr)",
)

st.sidebar.markdown("### 📧 메일 발송 (SMTP)")
smtp_sender = st.sidebar.text_input(
    "발신 계정 (Gmail)",
    placeholder="example@gmail.com",
    help="Gmail 주소를 입력하세요.",
)
smtp_app_pw = st.sidebar.text_input(
    "앱 비밀번호",
    type="password",
    placeholder="앱 비밀번호 16자리",
    help="Google 계정 → 보안 → 앱 비밀번호에서 발급",
)
smtp_recipient = st.sidebar.text_input(
    "수신 이메일",
    placeholder="받는 사람 이메일",
)

uploaded_pdf = st.sidebar.file_uploader(
    "📄 PDF 파일 업로드 (선택)",
    type=["pdf"],
    help="업로드한 PDF 내용을 챗봇 컨텍스트에 포함합니다.",
)

st.sidebar.markdown("---")
period_options = {"1개월": "1mo", "3개월": "3mo", "6개월": "6mo", "1년": "1y", "2년": "2y"}
selected_period_label = st.sidebar.selectbox("조회 기간", list(period_options.keys()), index=2)
selected_period = period_options[selected_period_label]

selected_stocks = st.sidebar.multiselect(
    "종목 선택",
    list(STOCKS.keys()),
    default=list(STOCKS.keys())[:10] + ["한솔제지"],
)


@st.cache_data(ttl=300)
def load_data(tickers: dict, period: str):
    data = {}
    for name, ticker in tickers.items():
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period)
            if not hist.empty:
                fi = stock.fast_info
                info = {
                    "market_cap": getattr(fi, "market_cap", None),
                    "shares": getattr(fi, "shares", None),
                }
                data[name] = {"history": hist, "info": info, "ticker": ticker}
        except Exception:
            pass
    return data


def extract_pdf_text(file) -> str:
    """업로드된 PDF에서 텍스트 추출 (최대 10,000자)"""
    text_parts = []
    with pdfplumber.open(io.BytesIO(file.read())) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
    full_text = "\n".join(text_parts)
    # 토큰 초과 방지: 10,000자 제한
    if len(full_text) > 10000:
        full_text = full_text[:10000] + "\n...(이하 생략)"
    return full_text


# ── DART 공시 함수 ─────────────────────────────────────────

CORPCODE_CSV = "corpcode.csv"

@st.cache_data(show_spinner=False)
def load_corp_codes_csv() -> pd.DataFrame:
    """로컬 corpcode.csv에서 기업 코드 목록 로드"""
    df = pd.read_csv(CORPCODE_CSV, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df


def find_corp_code(corp_name: str) -> str | None:
    """종목명으로 corp_code 검색 — 정확일치 → 앞 4글자 부분일치"""
    df = load_corp_codes_csv()
    exact = df[df["corp_name"] == corp_name]
    if not exact.empty:
        return exact.iloc[0]["corp_code"]
    partial = df[df["corp_name"].str.contains(corp_name[:4], na=False)]
    if not partial.empty:
        return partial.iloc[0]["corp_code"]
    return None


@st.cache_data(ttl=600, show_spinner=False)
def load_dart_filings(dart_key: str, corp_code: str, bgn_de: str, end_de: str, pblntf_ty: str) -> list:
    """DART 공시 목록 조회"""
    url = "https://opendart.fss.or.kr/api/list.json"
    params = {
        "crtfc_key": dart_key,
        "corp_code": corp_code,
        "bgn_de": bgn_de,
        "end_de": end_de,
        "pblntf_ty": pblntf_ty,
        "page_count": 20,
        "sort": "date",
        "sort_mth": "desc",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != "000":
        return []
    return data.get("list", [])


def build_dart_context(dart_filings: dict) -> str:
    """챗봇에 전달할 공시 컨텍스트 생성"""
    if not dart_filings:
        return ""
    lines = []
    for name, filings in dart_filings.items():
        if not filings:
            continue
        lines.append(f"\n[{name} 공시]")
        for f in filings[:5]:
            lines.append(f"- [{f.get('rcept_dt','')}] {f.get('report_nm','')} (제출: {f.get('flr_nm','')})")
    return "\n".join(lines)


def build_news_context(all_news: dict) -> str:
    """챗봇에 전달할 뉴스 컨텍스트 생성"""
    if not all_news:
        return ""
    lines = []
    for name, articles in all_news.items():
        if not articles:
            continue
        lines.append(f"\n[{name} 뉴스]")
        for a in articles:
            lines.append(f"- [{a['pub_time']}] {a['title']}")
            if a["summary"]:
                lines.append(f"  요약: {a['summary'][:300]}")
    return "\n".join(lines)


def build_stock_context(stock_data: dict, period_label: str) -> str:
    """챗봇에 전달할 주식 데이터 요약 컨텍스트 생성"""
    lines = [f"[현재 조회 기간: {period_label}]\n"]
    for name, data in stock_data.items():
        hist = data["history"]
        if len(hist) < 2:
            continue
        current = hist["Close"].iloc[-1]
        prev = hist["Close"].iloc[-2]
        change_pct = (current - prev) / prev * 100
        total_return = (current / hist["Close"].iloc[0] - 1) * 100
        high = hist["High"].max()
        low = hist["Low"].min()
        avg_vol = hist["Volume"].mean()
        volatility = hist["Close"].pct_change().std() * 100
        lines.append(
            f"- {name}: 현재가 {current:,.0f}원, 전일대비 {change_pct:+.2f}%, "
            f"기간수익률 {total_return:+.2f}%, 기간최고 {high:,.0f}원, "
            f"기간최저 {low:,.0f}원, 평균거래량 {avg_vol:,.0f}주, "
            f"일변동성 {volatility:.2f}%"
        )
    return "\n".join(lines)


with st.spinner("주식 데이터를 불러오는 중..."):
    selected_tickers = {k: STOCKS[k] for k in selected_stocks}
    stock_data = load_data(selected_tickers, selected_period)

if not stock_data:
    st.error("데이터를 불러올 수 없습니다. 잠시 후 다시 시도해주세요.")
    st.stop()

# ── 요약 카드 ──────────────────────────────────────────────
st.subheader("📊 종목 요약")
cols = st.columns(min(len(stock_data), 5))
items = list(stock_data.items())

for i, (name, data) in enumerate(items[:5]):
    hist = data["history"]
    if len(hist) < 2:
        continue
    current = hist["Close"].iloc[-1]
    prev = hist["Close"].iloc[-2]
    change_pct = (current - prev) / prev * 100
    color = "🔴" if change_pct < 0 else "🟢"
    with cols[i % 5]:
        st.metric(label=f"{color} {name}", value=f"₩{current:,.0f}", delta=f"{change_pct:+.2f}%")

if len(items) > 5:
    cols2 = st.columns(min(len(items) - 5, 5))
    for i, (name, data) in enumerate(items[5:]):
        hist = data["history"]
        if len(hist) < 2:
            continue
        current = hist["Close"].iloc[-1]
        prev = hist["Close"].iloc[-2]
        change_pct = (current - prev) / prev * 100
        color = "🔴" if change_pct < 0 else "🟢"
        with cols2[i % 5]:
            st.metric(label=f"{color} {name}", value=f"₩{current:,.0f}", delta=f"{change_pct:+.2f}%")

st.markdown("---")

# ── 주가 비교 차트 ─────────────────────────────────────────
st.subheader("📉 주가 추이 비교 (기준일 = 100)")
fig_compare = go.Figure()
for name, data in stock_data.items():
    hist = data["history"]
    normalized = hist["Close"] / hist["Close"].iloc[0] * 100
    fig_compare.add_trace(go.Scatter(x=hist.index, y=normalized, name=name, mode="lines"))
fig_compare.update_layout(
    xaxis_title="날짜",
    yaxis_title="상대 수익률 (%)",
    hovermode="x unified",
    height=450,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig_compare, use_container_width=True)

st.markdown("---")

# ── 개별 종목 상세 ─────────────────────────────────────────
st.subheader("🔍 개별 종목 상세")
selected_detail = st.selectbox("종목 선택", list(stock_data.keys()))

if selected_detail in stock_data:
    detail_data = stock_data[selected_detail]
    hist = detail_data["history"]
    col1, col2 = st.columns([2, 1])

    with col1:
        fig_candle = go.Figure(data=[go.Candlestick(
            x=hist.index,
            open=hist["Open"], high=hist["High"],
            low=hist["Low"], close=hist["Close"],
            name=selected_detail,
            increasing_line_color="#FF4B4B",
            decreasing_line_color="#1E90FF",
        )])
        fig_candle.update_layout(
            title=f"{selected_detail} 캔들스틱 차트",
            xaxis_title="날짜", yaxis_title="가격 (원)",
            height=400, xaxis_rangeslider_visible=False,
        )
        st.plotly_chart(fig_candle, use_container_width=True)

    with col2:
        st.markdown("#### 📋 기본 정보")
        current_price = hist["Close"].iloc[-1]
        info_df = pd.DataFrame({
            "항목": ["현재가", "기간 최고가", "기간 최저가", "평균 거래량"],
            "값": [
                f"₩{current_price:,.0f}",
                f"₩{hist['High'].max():,.0f}",
                f"₩{hist['Low'].min():,.0f}",
                f"{hist['Volume'].mean():,.0f}주",
            ],
        })
        st.dataframe(info_df, hide_index=True, use_container_width=True)
        returns = hist["Close"].pct_change().dropna()
        total_return = (hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100
        st.markdown(f"**기간 수익률:** `{total_return:+.2f}%`")
        st.markdown(f"**일 변동성:** `{returns.std() * 100:.2f}%`")

    fig_vol = px.bar(
        x=hist.index, y=hist["Volume"],
        title=f"{selected_detail} 거래량",
        labels={"x": "날짜", "y": "거래량"},
        color=hist["Close"].diff().apply(lambda x: "상승" if x >= 0 else "하락"),
        color_discrete_map={"상승": "#FF4B4B", "하락": "#1E90FF"},
    )
    fig_vol.update_layout(height=250, showlegend=False)
    st.plotly_chart(fig_vol, use_container_width=True)

st.markdown("---")

# ── 전체 데이터 테이블 ─────────────────────────────────────
st.subheader("📄 전체 종목 데이터")
summary_rows = []
for name, data in stock_data.items():
    hist = data["history"]
    if len(hist) < 2:
        continue
    current = hist["Close"].iloc[-1]
    prev = hist["Close"].iloc[-2]
    change_pct = (current - prev) / prev * 100
    total_return = (current / hist["Close"].iloc[0] - 1) * 100
    summary_rows.append({
        "종목명": name,
        "현재가 (원)": f"{current:,.0f}",
        "전일대비 (%)": f"{change_pct:+.2f}%",
        f"기간수익률 ({selected_period_label})": f"{total_return:+.2f}%",
        "기간최고가 (원)": f"{hist['High'].max():,.0f}",
        "기간최저가 (원)": f"{hist['Low'].min():,.0f}",
        "평균거래량": f"{hist['Volume'].mean():,.0f}",
    })
if summary_rows:
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)

st.markdown("---")

# ── 기업 뉴스 ─────────────────────────────────────────────
st.subheader("📰 기업 관련 뉴스")

@st.cache_data(ttl=600)
def load_news(ticker: str) -> list:
    try:
        stock = yf.Ticker(ticker)
        news = stock.news or []
        results = []
        for item in news[:10]:
            content = item.get("content", {})
            title = content.get("title", "")
            # 링크
            click_url = content.get("clickThroughUrl", {})
            link = (click_url.get("url") if isinstance(click_url, dict) else "") or ""
            if not link:
                canonical = content.get("canonicalUrl", {})
                link = (canonical.get("url") if isinstance(canonical, dict) else "") or ""
            # 발행처 & 시간
            provider = content.get("provider", {})
            publisher = provider.get("displayName", "") if isinstance(provider, dict) else ""
            pub_time = content.get("pubDate", "")
            if pub_time:
                try:
                    pub_time = datetime.strptime(pub_time[:19], "%Y-%m-%dT%H:%M:%S").strftime("%Y-%m-%d %H:%M")
                except Exception:
                    pass
            # 요약
            summary = content.get("summary", "")
            if title:
                results.append({
                    "title": title,
                    "link": link,
                    "publisher": publisher,
                    "pub_time": pub_time,
                    "summary": summary,
                })
        return results
    except Exception:
        return []

news_col1, news_col2 = st.columns([1, 2])
with news_col1:
    news_stock = st.selectbox("뉴스 조회 종목", list(stock_data.keys()), key="news_stock")
    news_count = st.slider("표시 기사 수", min_value=3, max_value=10, value=5)

ticker_for_news = STOCKS[news_stock]

with st.spinner(f"{news_stock} 뉴스 불러오는 중..."):
    news_items = load_news(ticker_for_news)

if not news_items:
    st.warning(f"**{news_stock}** 관련 뉴스를 불러오지 못했습니다.")
else:
    for i, article in enumerate(news_items[:news_count]):
        with st.container():
            col_meta, col_body = st.columns([1, 4])
            with col_meta:
                st.caption(article["pub_time"] or "")
                st.caption(article["publisher"] or "")
            with col_body:
                title_display = (
                    f"[{article['title']}]({article['link']})"
                    if article["link"]
                    else article["title"]
                )
                st.markdown(f"**{title_display}**")
                if article["summary"]:
                    st.caption(article["summary"][:200] + ("..." if len(article["summary"]) > 200 else ""))
            st.divider()

# 챗봇용 전체 종목 뉴스 수집 (백그라운드)
all_news: dict = {}
for _name, _data in stock_data.items():
    _articles = load_news(_data["ticker"])
    if _articles:
        all_news[_name] = _articles

st.markdown("---")

# ── DART 공시 정보 ────────────────────────────────────────
st.subheader("🏛️ DART 공시 정보")

dart_filings_for_chat: dict = {}

if not dart_api_key:
    st.info("좌측 사이드바에 DART API Key를 입력하면 공시 정보를 조회할 수 있습니다.")
else:
    # 조회 옵션
    dart_col1, dart_col2, dart_col3, dart_col4 = st.columns([2, 1, 1, 1])
    with dart_col1:
        dart_stock = st.selectbox("공시 조회 종목", list(stock_data.keys()), key="dart_stock")
    with dart_col2:
        dart_period = st.selectbox("조회 기간", ["1개월", "3개월", "6개월", "1년"], index=1, key="dart_period")
    with dart_col3:
        pblntf_options = {
            "전체": "A",
            "정기공시": "A001",
            "주요사항": "B",
            "발행공시": "C",
            "지분공시": "D",
            "기타공시": "E",
        }
        pblntf_label = st.selectbox("공시 유형", list(pblntf_options.keys()), key="dart_type")
        pblntf_ty = pblntf_options[pblntf_label]
    with dart_col4:
        dart_count = st.slider("표시 건수", min_value=3, max_value=20, value=10, key="dart_count")

    # 날짜 범위 계산
    end_de = datetime.now().strftime("%Y%m%d")
    period_days = {"1개월": 30, "3개월": 90, "6개월": 180, "1년": 365}
    from datetime import timedelta
    bgn_date = datetime.now() - timedelta(days=period_days[dart_period])
    bgn_de = bgn_date.strftime("%Y%m%d")

    # CSV에서 corp_code 조회
    corp_code = find_corp_code(dart_stock)

    if not corp_code:
        st.warning(f"**{dart_stock}**의 DART 기업 코드를 찾지 못했습니다. (ETF·외국기업은 미지원)")
    else:
        with st.spinner(f"{dart_stock} 공시 조회 중..."):
            try:
                filings = load_dart_filings(dart_api_key, corp_code, bgn_de, end_de, pblntf_ty)
            except Exception as e:
                filings = []
                st.error(f"공시 조회 실패: {e}")

        if not filings:
            st.warning(f"**{dart_stock}** — 해당 기간 공시 내역이 없습니다.")
        else:
            dart_filings_for_chat[dart_stock] = filings
            st.success(f"**{dart_stock}** 공시 {len(filings)}건 조회됨")

            for filing in filings[:dart_count]:
                rcept_no = filing.get("rcept_no", "")
                report_nm = filing.get("report_nm", "")
                rcept_dt  = filing.get("rcept_dt", "")
                flr_nm    = filing.get("flr_nm", "")
                rmk       = filing.get("rmk", "").strip()

                try:
                    dt_str = datetime.strptime(rcept_dt, "%Y%m%d").strftime("%Y-%m-%d")
                except Exception:
                    dt_str = rcept_dt

                dart_url = f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={rcept_no}"

                with st.container():
                    c1, c2 = st.columns([1, 5])
                    with c1:
                        st.caption(dt_str)
                        if rmk:
                            st.caption(f"🔖 {rmk}")
                    with c2:
                        st.markdown(f"**[{report_nm}]({dart_url})**")
                        st.caption(f"제출인: {flr_nm}")
                    st.divider()

    # 챗봇용: 선택된 전 종목 공시 수집
    for _name in stock_data:
        if _name in dart_filings_for_chat:
            continue
        _cc = find_corp_code(_name)
        if _cc:
            try:
                _f = load_dart_filings(dart_api_key, _cc, bgn_de, end_de, "A")
                if _f:
                    dart_filings_for_chat[_name] = _f
            except Exception:
                pass

st.markdown("---")

# ── AI 챗봇 ───────────────────────────────────────────────
st.subheader("🤖 AI 주식 분석 챗봇")

# PDF 처리
pdf_text = ""
if uploaded_pdf is not None:
    # 파일이 바뀌었을 때만 재추출
    if st.session_state.get("pdf_name") != uploaded_pdf.name:
        with st.spinner("PDF 텍스트 추출 중..."):
            try:
                pdf_text = extract_pdf_text(uploaded_pdf)
                st.session_state["pdf_text"] = pdf_text
                st.session_state["pdf_name"] = uploaded_pdf.name
                st.session_state["messages"] = []  # PDF 교체 시 대화 초기화
            except Exception as e:
                st.error(f"PDF 읽기 오류: {e}")
    else:
        pdf_text = st.session_state.get("pdf_text", "")

    if pdf_text:
        st.success(f"📄 **{uploaded_pdf.name}** 업로드 완료 — PDF 내용을 챗봇이 참고합니다.")
        with st.expander("PDF 추출 텍스트 미리보기"):
            st.text(pdf_text[:2000] + ("..." if len(pdf_text) > 2000 else ""))
else:
    st.session_state.pop("pdf_text", None)
    st.session_state.pop("pdf_name", None)

# 컨텍스트 안내
context_parts = ["주식 데이터"]
if all_news:
    context_parts.append("뉴스")
if dart_filings_for_chat:
    context_parts.append("DART 공시")
if pdf_text:
    context_parts.append("PDF 문서")
st.caption(f"참고 컨텍스트: **{' + '.join(context_parts)}** — GPT-4o-mini가 답변합니다.")

if not api_key:
    st.info("좌측 사이드바에 OpenAI API Key를 입력하면 챗봇을 사용할 수 있습니다.")
else:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    hints = []
    if all_news:
        hints.append("뉴스")
    if dart_filings_for_chat:
        hints.append("공시")
    if pdf_text:
        hints.append("PDF")
    placeholder = (
        f"주식·{'·'.join(hints)} 내용에 대해 질문하세요."
        if hints else
        "주식에 대해 질문해보세요. (예: 가장 수익률이 좋은 종목은?)"
    )

    if prompt := st.chat_input(placeholder):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        stock_context = build_stock_context(stock_data, selected_period_label)
        news_context = build_news_context(all_news)
        dart_context = build_dart_context(dart_filings_for_chat)

        news_section = f"\n=== 기업 뉴스 ===\n{news_context}\n=================" if news_context else ""
        dart_section = f"\n=== DART 공시 정보 ===\n{dart_context}\n=====================" if dart_context else ""
        pdf_section = f"\n=== PDF 문서 내용 ===\n{pdf_text}\n===================" if pdf_text else ""

        system_prompt = f"""당신은 주식 데이터, 최신 뉴스, DART 공시, 문서를 종합 분석하는 전문 AI 어시스턴트입니다.
아래 제공된 데이터를 기반으로 질문에 답하세요.
제공된 데이터에 없는 정보는 모른다고 솔직하게 말하세요.
답변은 한국어로 하고, 수치·뉴스·공시 출처를 구체적으로 언급하세요.

=== 주식 데이터 ({selected_period_label}) ===
{stock_context}
==================={news_section}{dart_section}{pdf_section}"""

        with st.chat_message("assistant"):
            with st.spinner("분석 중..."):
                try:
                    client = OpenAI(api_key=api_key)
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            *[{"role": m["role"], "content": m["content"]}
                              for m in st.session_state.messages],
                        ],
                        temperature=0.7,
                    )
                    answer = response.choices[0].message.content
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"오류가 발생했습니다: {str(e)}")

    if st.session_state.get("messages"):
        if st.button("🗑️ 대화 초기화"):
            st.session_state.messages = []
            st.rerun()

st.markdown("---")

# ── 보고서 작성 & 메일 발송 ────────────────────────────────
st.subheader("📧 주식 보고서 메일 발송")


def generate_report_html(
    stock_data: dict,
    all_news: dict,
    period_label: str,
    api_key: str,
) -> str:
    """GPT로 보고서 본문 생성 후 HTML로 래핑"""
    stock_ctx = build_stock_context(stock_data, period_label)
    news_ctx = build_news_context(all_news)

    prompt = f"""다음 주식 데이터와 뉴스를 바탕으로 전문적인 주식 시장 분석 보고서를 작성하세요.

[작성 규칙]
- 보고서 제목, 작성일 포함
- 섹션: 시장 요약 / 종목별 분석 (수익률·변동성 언급) / 주요 뉴스 해석 / 투자 시사점
- 전문적이고 객관적인 어조, 한국어 작성
- 분량: 600~900자

=== 주식 데이터 ({period_label}) ===
{stock_ctx}
===========================
=== 최신 뉴스 ===
{news_ctx if news_ctx else '(뉴스 없음)'}
================
"""
    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
    )
    report_text = resp.choices[0].message.content

    # 종목 요약 테이블 HTML 생성
    rows_html = ""
    for name, data in stock_data.items():
        hist = data["history"]
        if len(hist) < 2:
            continue
        cur = hist["Close"].iloc[-1]
        prev = hist["Close"].iloc[-2]
        chg = (cur - prev) / prev * 100
        ret = (cur / hist["Close"].iloc[0] - 1) * 100
        color = "#c0392b" if chg < 0 else "#27ae60"
        rows_html += f"""
        <tr>
          <td style="padding:6px 12px;">{name}</td>
          <td style="padding:6px 12px; text-align:right;">₩{cur:,.0f}</td>
          <td style="padding:6px 12px; text-align:right; color:{color};">{chg:+.2f}%</td>
          <td style="padding:6px 12px; text-align:right; color:{color};">{ret:+.2f}%</td>
        </tr>"""

    now_str = datetime.now().strftime("%Y년 %m월 %d일 %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head><meta charset="UTF-8">
<style>
  body {{ font-family: 'Malgun Gothic', Arial, sans-serif; color: #222; background: #f7f9fc; margin:0; padding:0; }}
  .wrap {{ max-width: 700px; margin: 30px auto; background: #fff; border-radius: 10px;
           box-shadow: 0 2px 12px rgba(0,0,0,.08); overflow: hidden; }}
  .header {{ background: #1a3c5e; color: #fff; padding: 28px 32px; }}
  .header h1 {{ margin: 0 0 4px; font-size: 22px; }}
  .header p {{ margin: 0; font-size: 13px; opacity: .75; }}
  .body {{ padding: 28px 32px; }}
  h2 {{ font-size: 15px; color: #1a3c5e; border-left: 4px solid #1a3c5e;
        padding-left: 10px; margin: 24px 0 10px; }}
  pre {{ white-space: pre-wrap; font-family: inherit; font-size: 14px;
         line-height: 1.8; margin: 0; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
  thead tr {{ background: #1a3c5e; color: #fff; }}
  thead th {{ padding: 8px 12px; text-align: left; }}
  tbody tr:nth-child(even) {{ background: #f0f4f8; }}
  .footer {{ background: #f0f4f8; color: #888; font-size: 11px;
             padding: 14px 32px; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>📈 국내 주식 분석 보고서</h1>
    <p>작성일: {now_str} &nbsp;|&nbsp; 조회 기간: {period_label}</p>
  </div>
  <div class="body">
    <h2>AI 분석 요약</h2>
    <pre>{report_text}</pre>
    <h2>종목 현황</h2>
    <table>
      <thead><tr>
        <th>종목명</th><th style="text-align:right">현재가</th>
        <th style="text-align:right">전일대비</th><th style="text-align:right">기간수익률</th>
      </tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>
  <div class="footer">본 보고서는 AI가 자동 생성한 참고용 자료이며 투자 권유가 아닙니다. | 데이터 출처: Yahoo Finance</div>
</div>
</body></html>"""
    return html, report_text


def send_email(sender: str, app_pw: str, recipient: str, subject: str, html_body: str):
    # 모든 문자열을 바이트 레벨에서 조립 — smtplib ASCII 제약 완전 우회
    subj_b64  = base64.b64encode(subject.encode("utf-8")).decode()
    body_b64  = base64.b64encode(html_body.encode("utf-8")).decode()
    # RFC 2045: 76자마다 CRLF
    wrapped = b"\r\n".join(
        body_b64[i:i+76].encode() for i in range(0, len(body_b64), 76)
    )

    header = (
        f"From: {sender}\r\n"
        f"To: {recipient}\r\n"
        f"Subject: =?utf-8?b?{subj_b64}?=\r\n"
        f"MIME-Version: 1.0\r\n"
        f"Content-Type: text/html; charset=utf-8\r\n"
        f"Content-Transfer-Encoding: base64\r\n"
        f"\r\n"
    ).encode("ascii")   # 헤더는 순수 ASCII

    raw_bytes = header + wrapped + b"\r\n"

    ctx = ssl.create_default_context()
    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.ehlo()
        server.starttls(context=ctx)
        server.ehlo()

        # smtplib.login()은 내부에서 encode('ascii')를 호출해 한글 포함 환경에서 깨짐
        # → AUTH PLAIN 명령을 직접 조립해 우회
        auth_payload = base64.b64encode(
            f"\x00{sender}\x00{app_pw}".encode("utf-8")
        ).decode("ascii")
        code, resp = server.docmd("AUTH", f"PLAIN {auth_payload}")
        if code != 235:
            raise smtplib.SMTPAuthenticationError(code, resp)

        server.docmd("MAIL", f"FROM:<{sender}>")
        server.docmd("RCPT", f"TO:<{recipient}>")
        server.docmd("DATA")
        server.send(raw_bytes + b"\r\n.")  # DATA 종료 시퀀스


mail_ready = smtp_sender and smtp_app_pw and smtp_recipient

if not mail_ready:
    st.info("좌측 사이드바에 발신 계정, 앱 비밀번호, 수신 이메일을 모두 입력하면 보고서 메일 발송이 활성화됩니다.")
elif not api_key:
    st.warning("보고서 생성을 위해 OpenAI API Key도 입력해주세요.")
else:
    col_rep1, col_rep2 = st.columns([3, 1])
    with col_rep1:
        report_subject = st.text_input(
            "메일 제목",
            value=f"[주식 보고서] {datetime.now().strftime('%Y-%m-%d')} 국내 주요 종목 분석",
        )
    with col_rep2:
        st.markdown("<br>", unsafe_allow_html=True)
        generate_btn = st.button("📝 보고서 생성 & 발송", use_container_width=True, type="primary")

    if generate_btn:
        with st.spinner("GPT로 보고서 작성 중..."):
            try:
                html_body, report_text = generate_report_html(
                    stock_data, all_news, selected_period_label, api_key
                )
                st.session_state["last_report_html"] = html_body
                st.session_state["last_report_text"] = report_text
            except Exception as e:
                st.error(f"보고서 생성 실패: {e}")
                html_body = None

        if html_body:
            with st.spinner(f"{smtp_recipient} 으로 발송 중..."):
                try:
                    send_email(smtp_sender, smtp_app_pw, smtp_recipient, report_subject, html_body)
                    st.success(f"✅ 보고서가 **{smtp_recipient}** 으로 발송되었습니다!")
                except smtplib.SMTPAuthenticationError:
                    st.error("인증 실패: Gmail 앱 비밀번호를 확인해주세요.")
                except Exception as e:
                    st.error(f"메일 발송 실패: {e}")
                    st.code(traceback.format_exc(), language="text")

    # 마지막 생성 보고서 미리보기
    if st.session_state.get("last_report_text"):
        with st.expander("📄 마지막 생성 보고서 미리보기"):
            st.markdown(st.session_state["last_report_text"])

st.caption(f"마지막 업데이트: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 데이터 출처: Yahoo Finance")
