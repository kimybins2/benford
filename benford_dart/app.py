"""
벤포드 법칙 재무제표 검사 앱

실행:  streamlit run app.py
DART에 접속하지 않고 data/summary_*.csv.gz 만 읽는다.
→ API 키가 필요 없고, 해외에 있는 Streamlit Cloud 서버에서도 동작한다.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from benford import BENFORD_1, DIGITS_1, benford_from_counts, digit_table
from core import D1, fraud_info, fraud_test, label_fraud, load_fraud, load_summary, search

st.set_page_config(page_title="벤포드 재무제표 검사", page_icon="🔢", layout="wide")

ORANGE, BLUE, AQUA, GRAY = "#f47230", "#257de0", "#00b894", "#bdbdbd"


@st.cache_data
def get_data():
    return load_summary(), load_fraud()


df, fraud = get_data()
if df.empty:
    st.error("data/ 폴더에 요약 파일(summary_연도.csv.gz)이 없습니다. build_summary.py를 먼저 실행하세요.")
    st.stop()

years = sorted(df["year"].unique())
st.title("🔢 벤포드 법칙 재무제표 검사")
st.caption(f"DART 사업보고서 재무제표 · 상장사 {df['stock_code'].nunique():,}곳 · "
           f"사업연도 {years[0]}~{years[-1]} · 벤포드 이탈은 분식의 증거가 아니라 "
           "'더 들여다볼 곳'을 고르는 신호입니다.")

tab1, tab2, tab3 = st.tabs(["회사 검색", "분식 기업 비교", "방법 설명"])

# =============================================================================
# 탭 1. 회사 검색
# =============================================================================
with tab1:
    q = st.text_input("회사 이름 또는 종목코드", placeholder="예: 삼성전자, 005930")
    hits = search(df, q)
    if q and hits.empty:
        st.warning("검색 결과가 없습니다.")
    if not hits.empty:
        opts = hits["stock_code"].tolist()
        names = dict(zip(hits["stock_code"], hits["corp_name"] + " (" + hits["stock_code"] + ")"))
        code = st.selectbox(f"검색 결과 {len(hits)}건", opts, format_func=names.get)
        c = df[df["stock_code"] == code].sort_values("year")
        name = c["corp_name"].iloc[-1]

        fi = fraud_info(fraud, code, name)
        if fi is not None:
            st.warning(f"**증선위 조치 기업** · 위반 기간 {fi['fraud_start']}~{fi['fraud_end']} · "
                       f"{fi['violation']} ({fi['sfc_decision']})")

        last = c.iloc[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{last['year']} 금액 개수", f"{last['n']}개", help=f"{last['fs']}재무제표 기준")
        m2.metric("MAD", f"{last['mad']:.4f}")
        m3.metric("시뮬레이션 p", f"{last['p_sim']:.3f}",
                  help="진짜 벤포드 데이터라면 이만큼 벗어날 확률. 0.05보다 작으면 이탈 신호.")
        m4.metric("같은 해 상장사 중 이탈 순위", f"상위 {(1 - last['pct_year']) * 100:.0f}%",
                  help="이탈 정도(excess MAD)가 큰 순서. 상위 5%면 100곳 중 5번째 안.")

        left, right = st.columns(2)
        with left:
            st.markdown("**첫 자릿수 분포** (모든 연도 합산)")
            counts = c[D1].sum().to_numpy()
            r = benford_from_counts(counts)
            chart_df = pd.DataFrame({"첫 자릿수": DIGITS_1, "벤포드": BENFORD_1,
                                     name: r["obs_prop"]})
            bars = alt.Chart(chart_df).mark_bar(color=GRAY, size=28).encode(
                x=alt.X("첫 자릿수:O", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("벤포드:Q", axis=alt.Axis(format="%", title="비율")),
                tooltip=[alt.Tooltip("첫 자릿수:O"), alt.Tooltip("벤포드:Q", format=".1%")])
            line = alt.Chart(chart_df).mark_line(color=BLUE, point=alt.OverlayMarkDef(size=60)).encode(
                x="첫 자릿수:O", y=alt.Y(f"{name}:Q"),
                tooltip=[alt.Tooltip("첫 자릿수:O"), alt.Tooltip(f"{name}:Q", format=".1%", title="관측")])
            st.altair_chart((bars + line).properties(height=300), use_container_width=True)
            st.caption("회색 막대 = 벤포드 기대 비율, 파란 선 = 이 회사")

        with right:
            st.markdown("**연도별 이탈 순위** (같은 해 상장사 안에서, 위로 갈수록 많이 벗어남)")
            yd = c[["year", "pct_year", "excess_mad", "p_sim", "n"]].copy()
            yd["순위"] = yd["pct_year"]
            base = alt.Chart(yd).encode(x=alt.X("year:O", title="사업연도", axis=alt.Axis(labelAngle=0)))
            layers = []
            if fi is not None:
                band = pd.DataFrame({"s": [int(fi["fraud_start"])], "e": [int(fi["fraud_end"])]})
                inside = [y for y in yd["year"] if band.s[0] <= y <= band.e[0]]
                if inside:
                    layers.append(alt.Chart(pd.DataFrame({"year": inside})).mark_bar(
                        color="#f0f0f0", size=40).encode(x="year:O", y=alt.datum(1)))
            layers.append(alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
                color="#9e9e9e", strokeDash=[4, 4]).encode(y="y:Q"))
            layers.append(base.mark_line(color=ORANGE, point=alt.OverlayMarkDef(size=70)).encode(
                y=alt.Y("순위:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title="이탈 순위 백분위")),
                tooltip=["year", alt.Tooltip("순위:Q", format=".0%"),
                         alt.Tooltip("excess_mad:Q", format=".4f"), alt.Tooltip("p_sim:Q", format=".3f"), "n"]))
            st.altair_chart(alt.layer(*layers).properties(height=300), use_container_width=True)
            st.caption("점선 50% = 상장사 평균. 회색 칸 = 증선위가 밝힌 위반 기간." if fi is not None
                       else "점선 50% = 상장사 평균.")

        st.markdown("**연도별 결과**")
        show = c[["year", "fs", "n", "mad", "excess_mad", "p_sim", "pct_year", "pct_industry",
                  "industry_name"]].rename(columns={
            "year": "사업연도", "fs": "재무제표", "n": "금액 개수", "excess_mad": "excess MAD",
            "p_sim": "시뮬레이션 p", "pct_year": "전체 순위", "pct_industry": "업종 내 순위",
            "industry_name": "업종"})
        st.dataframe(show.style.format({"mad": "{:.4f}", "excess MAD": "{:+.4f}", "시뮬레이션 p": "{:.3f}",
                                        "전체 순위": "{:.0%}", "업종 내 순위": "{:.0%}"}, na_rep="-"),
                     hide_index=True, use_container_width=True)

        with st.expander("숫자별 상세 (모든 연도 합산)"):
            st.caption("z가 1.96보다 크면 그 숫자가 기대보다 유의하게 많거나 적습니다(5% 수준).")
            st.dataframe(digit_table(r), hide_index=True, use_container_width=True)

# =============================================================================
# 탭 2. 분식 기업 비교
# =============================================================================
with tab2:
    st.markdown("증선위가 고의 분식으로 고발한 기업이 **위반 기간에** 같은 해 다른 상장사보다 "
                "벤포드에서 더 벗어났는지 확인합니다.")
    labeled = label_fraud(df, fraud)
    res = fraud_test(labeled)

    if res["n"] == 0:
        st.info("불러온 연도에 위반 기간이 겹치는 기업이 없습니다. 위반 기간 연도의 자료를 추가하세요.")
    else:
        dots = labeled[labeled["label"] != "그 외 상장사"]
        rng = np.random.default_rng(0)
        ref = labeled[labeled["label"] == "그 외 상장사"].sample(
            n=min(1500, (labeled["label"] == "그 외 상장사").sum()), random_state=0)
        plot = pd.concat([ref, dots])
        plot["jitter"] = rng.uniform(-0.3, 0.3, len(plot))
        order = ["부정기업·위반기간", "부정기업·정상기간", "그 외 상장사"]
        ch = alt.Chart(plot).mark_circle(size=55, stroke="white", strokeWidth=1).encode(
            y=alt.Y("label:N", sort=order, title=None),
            yOffset="jitter:Q",
            x=alt.X("pct_year:Q", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", title="같은 해 상장사 중 이탈 순위 (오른쪽일수록 많이 벗어남)")),
            color=alt.Color("label:N", sort=order, legend=None,
                            scale=alt.Scale(domain=order, range=[ORANGE, AQUA, GRAY])),
            opacity=alt.condition(alt.datum.label == "그 외 상장사", alt.value(0.25), alt.value(0.95)),
            tooltip=["corp_name", "year", alt.Tooltip("pct_year:Q", format=".0%"),
                     alt.Tooltip("excess_mad:Q", format=".4f")])
        st.altair_chart(ch.properties(height=320), use_container_width=True)
        st.caption("'그 외 상장사'는 화면 속도를 위해 최대 1,500개만 무작위로 표시합니다.")

        st.markdown("**회사별 위반 기간 평균 순위**")
        st.dataframe(res["per_company"].style.format({"평균순위": "{:.0%}", "평균excess": "{:+.4f}"}),
                     hide_index=True, use_container_width=True)
        if "p" in res:
            st.markdown(f"Wilcoxon 부호순위 검정 (H1: 위반 기간 평균 순위 > 50%): "
                        f"W = {res['W']:.1f}, 단측 p = **{res['p']:.4f}** (기업 {res['n']}곳)")
        else:
            st.info(f"위반 기간 자료가 있는 기업이 {res['n']}곳이라 검정은 하지 않았습니다(5곳 이상 필요). "
                    "위반 기간 연도의 자료를 더 추가하면 검정 결과가 나옵니다.")

# =============================================================================
# 탭 3. 방법 설명
# =============================================================================
with tab3:
    st.markdown("""
**벤포드 법칙**: 자연스럽게 생긴 숫자 모음에서는 첫 자릿수가 1인 경우가 약 30%, 9인 경우는 약 5%입니다
(P(d) = log₁₀(1 + 1/d)). 사람이 숫자를 지어내면 이 비율이 흐트러지기 쉬워 감사에서 이상 거래를 고르는 데 씁니다.

**데이터**: DART 재무정보 일괄다운로드(사업보고서). 상장사만, 연결재무제표가 있으면 연결, 없으면 별도.
재무상태표·포괄손익계산서·현금흐름표의 당기 금액을 쓰고, 한 회사 안에서 같은 금액은 한 번만 셉니다.

**지표**
- **MAD**: 관측 비율과 벤포드 비율 차이의 평균. 표본이 커도 과민해지지 않아 카이제곱 대신 씁니다.
- **excess MAD**: 회사 하나의 금액은 100개 안팎이라 우연만으로도 MAD가 커집니다.
  같은 개수를 벤포드 분포에서 4,000번 뽑았을 때의 평균 MAD를 뺀 값입니다.
- **시뮬레이션 p**: 진짜 벤포드 데이터라면 이만큼 벗어날 확률.
- **이탈 순위**: 같은 해 전체 상장사 중 excess MAD 순위. 실제 재무제표는 소계·합계처럼 서로 연결된 숫자가 많아
  순수한 벤포드 데이터보다 원래 조금 더 들쭉날쭉합니다. 그래서 이론값보다 **같은 해 다른 회사들과의 비교**가 더 공정합니다.

**한계**
- 재무제표는 수많은 거래를 합산한 숫자라, 분식이 있어도 첫 자릿수에 흔적이 잘 남지 않을 수 있습니다.
  감사인은 거래 단위(분개장, JET)에 벤포드를 적용합니다.
- 분식이 적발된 뒤 회사가 재무제표를 정정하면 이 자료에는 정정 후 숫자가 들어 있을 수 있습니다.
""")
