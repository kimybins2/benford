"""
앱의 계산 부분 (화면 코드와 분리해서 Streamlit 없이도 테스트할 수 있게 함)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from benford import BENFORD_1, mad_conformity, mad_null

ROOT = Path(__file__).resolve().parent
D1 = [f"d{i}" for i in range(1, 10)]
D2 = [f"dd{i}" for i in range(10, 100)]


def load_summary(data_dir: Path = ROOT / "data") -> pd.DataFrame:
    files = sorted(data_dir.glob("summary_*.csv.gz"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype={"stock_code": str, "industry_code": str})
                    for f in files], ignore_index=True)
    return add_metrics(df)


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    회사-연도마다:
      mad          관측 비율과 벤포드 비율 차이의 평균
      excess_mad   mad - (같은 개수 n에서 벤포드가 기대하는 mad)
      p_sim        진짜 벤포드 데이터라면 이만큼 벗어날 확률 (시뮬레이션)
      pct_year     같은 연도 전체 상장사 중 이탈 정도 순위 (1에 가까울수록 많이 벗어남)
      pct_industry 같은 연도·같은 업종 안에서의 순위 (업종 회사가 5곳 미만이면 비움)
    """
    df = df.copy()
    obs = df[D1].to_numpy(float) / df["n"].to_numpy(float)[:, None]
    mad = np.abs(obs - BENFORD_1).mean(axis=1)

    exp_mad, p_sim = np.empty(len(df)), np.empty(len(df))
    for n in np.unique(df["n"]):
        idx = np.where(df["n"].to_numpy() == n)[0]
        null = mad_null(int(n))
        exp_mad[idx] = null.mean()
        p_sim[idx] = (null[None, :] >= mad[idx, None]).mean(axis=1)

    extra = pd.DataFrame({
        "mad": mad,
        "excess_mad": mad - exp_mad,
        "p_sim": p_sim,
        "nigrini": [mad_conformity(m) for m in mad],
    }, index=df.index)
    df = pd.concat([df, extra], axis=1)
    df["pct_year"] = df.groupby("year")["excess_mad"].rank(pct=True)
    size = df.groupby(["year", "industry_code"])["excess_mad"].transform("size")
    df["pct_industry"] = (df.groupby(["year", "industry_code"])["excess_mad"]
                            .rank(pct=True).where(size >= 5))
    return df


def search(df: pd.DataFrame, query: str) -> pd.DataFrame:
    q = query.strip()
    if not q:
        return df.iloc[0:0]
    latest = df.sort_values("year").drop_duplicates("stock_code", keep="last")
    hit = latest[latest["corp_name"].str.contains(q, case=False, regex=False)
                 | (latest["stock_code"] == q)]
    # 정확히 같은 이름을 맨 위로
    return hit.assign(_exact=hit["corp_name"] != q).sort_values(["_exact", "corp_name"])


def load_fraud(path: Path = ROOT / "fraud_list.csv") -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"stock_code": str}).fillna("")


def fraud_info(fraud: pd.DataFrame, stock_code: str, corp_name: str):
    if fraud.empty:
        return None
    m = fraud[(fraud["stock_code"] == stock_code) | (fraud["corp_name"] == corp_name)]
    return None if m.empty else m.iloc[0]


def label_fraud(df: pd.DataFrame, fraud: pd.DataFrame) -> pd.DataFrame:
    """부정 기업의 위반기간/정상기간, 나머지는 '그 외 상장사'로 표시."""
    df = df.copy()
    df["label"] = "그 외 상장사"
    for _, f in fraud.iterrows():
        m = (df["stock_code"] == f["stock_code"]) if f["stock_code"] else (df["corp_name"] == f["corp_name"])
        inside = df["year"].between(int(f["fraud_start"]), int(f["fraud_end"]))
        df.loc[m & inside, "label"] = "부정기업·위반기간"
        df.loc[m & ~inside, "label"] = "부정기업·정상기간"
        df.loc[m, "fraud_name"] = f["corp_name"]
    return df


def fraud_test(labeled: pd.DataFrame) -> dict:
    """
    질문: 부정 기업은 위반 기간에 '같은 해 상장사 중 이탈 순위'가 평균(0.5)보다 높았나?

    pct_year는 정상이라면 0~1에 고르게 퍼져 있어야 하므로(평균 0.5),
    회사마다 위반기간 평균 순위를 구하고 0.5와 비교한다.
      H0: 순위 - 0.5 의 중앙값 = 0
      H1: 0보다 크다 (단측)  → Wilcoxon 부호순위 검정
    회사를 한 번씩만 세므로, 같은 회사의 여러 연도를 독립 표본처럼 세는 문제가 없다.
    """
    fp = labeled[labeled["label"] == "부정기업·위반기간"]
    per = fp.groupby("fraud_name").agg(위반연도수=("year", "size"),
                                       평균순위=("pct_year", "mean"),
                                       평균excess=("excess_mad", "mean")).reset_index()
    out = {"per_company": per, "n": len(per)}
    if len(per) >= 5:
        r = stats.wilcoxon(per["평균순위"] - 0.5, alternative="greater")
        out.update(W=float(r.statistic), p=float(r.pvalue))
    return out
