"""
벤포드 법칙 검정 모듈

- first_digits()   : 금액 → 첫 자릿수(또는 첫 두 자릿수)
- benford_test()   : 카이제곱 검정 + MAD + 자릿수별 Z 통계량을 한 번에 계산
- mad_conformity() : Nigrini(2012) 기준으로 MAD를 '적합/부적합' 등급으로 변환

벤포드 분포:  P(첫 자릿수 = d) = log10(1 + 1/d)
  → 1이 약 30.1%, 2가 17.6%, ... 9가 4.6%
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# 1. 기대 분포
# ---------------------------------------------------------------------------
DIGITS_1 = np.arange(1, 10)        # 1~9
DIGITS_2 = np.arange(10, 100)      # 10~99 (첫 두 자릿수)

BENFORD_1 = np.log10(1 + 1 / DIGITS_1)   # 합계 = 1
BENFORD_2 = np.log10(1 + 1 / DIGITS_2)   # 합계 = 1

# Nigrini, "Benford's Law" (2012) 의 MAD 적합성 기준
#   (상한값, 등급) 순서. 상한값 이하이면 해당 등급.
MAD_THRESHOLDS = {
    1: [(0.006, "Close conformity"),
        (0.012, "Acceptable conformity"),
        (0.015, "Marginally acceptable"),
        (np.inf, "Nonconformity")],
    2: [(0.0012, "Close conformity"),
        (0.0018, "Acceptable conformity"),
        (0.0022, "Marginally acceptable"),
        (np.inf, "Nonconformity")],
}


def mad_conformity(mad: float, n_digits: int = 1) -> str:
    """MAD 값을 Nigrini 등급 문자열로 바꾼다."""
    for upper, label in MAD_THRESHOLDS[n_digits]:
        if mad <= upper:
            return label
    return "Nonconformity"


# ---------------------------------------------------------------------------
# 2. 첫 자릿수 추출
# ---------------------------------------------------------------------------
def first_digits(amounts, n_digits: int = 1, min_value: float = 10) -> np.ndarray:
    """
    금액 배열에서 첫 n 자릿수를 정수로 뽑는다.

    amounts   : 금액 (음수는 절댓값으로 바꾼다. 부호는 첫 자릿수와 무관)
    n_digits  : 1 → 첫 자릿수(1~9), 2 → 첫 두 자릿수(10~99)
    min_value : 이 값보다 작은 금액은 버린다. 한 자리 수(1~9)는 첫 두 자릿수가
                없고, 아주 작은 값은 벤포드 가정에 잘 안 맞아서 Nigrini는 10 이상을 권장.

    예) 3,812,000 → 첫 자릿수 3, 첫 두 자릿수 38
    """
    x = pd.to_numeric(pd.Series(amounts), errors="coerce").abs().dropna()
    x = x[x >= min_value]
    if x.empty:
        return np.array([], dtype=int)
    # log10을 이용하면 문자열 변환 없이 빠르게 계산된다.
    #   3,812,000 → log10 = 6.58 → floor = 6 → 3,812,000 / 10**(6-n+1)
    exp = np.floor(np.log10(x.to_numpy())) - (n_digits - 1)
    lead = np.floor(x.to_numpy() / 10.0 ** exp).astype(int)
    # 부동소수점 오차로 10(또는 100)이 나오는 경우 보정
    upper = 10 ** n_digits - 1
    lead = np.clip(lead, 10 ** (n_digits - 1), upper)
    return lead


# ---------------------------------------------------------------------------
# 3. 검정
# ---------------------------------------------------------------------------
def benford_test(amounts, n_digits: int = 1, min_value: float = 10) -> dict:
    """
    벤포드 적합도 검정.

    반환값(dict)
      n            : 검정에 쓰인 금액 개수
      digits       : 자릿수 배열 (1~9 또는 10~99)
      observed     : 자릿수별 관측 개수
      obs_prop     : 자릿수별 관측 비율
      exp_prop     : 벤포드 기대 비율
      chi2, p      : 카이제곱 통계량과 p-value
      mad          : Mean Absolute Deviation = mean(|관측비율 - 기대비율|)
      conformity   : MAD의 Nigrini 등급
      z            : 자릿수별 Z 통계량 (어느 숫자가 튀는지 확인용)
    """
    digits = DIGITS_1 if n_digits == 1 else DIGITS_2
    exp_prop = BENFORD_1 if n_digits == 1 else BENFORD_2

    lead = first_digits(amounts, n_digits, min_value)
    if len(lead) == 0:
        return {"n": 0}
    # 자릿수별 개수: bincount는 0부터 세므로 필요한 구간만 잘라 쓴다.
    observed = np.bincount(lead, minlength=digits[-1] + 1)[digits[0]:]
    return benford_from_counts(observed, n_digits)


def benford_from_counts(observed, n_digits: int = 1) -> dict:
    """자릿수별 개수(1~9 또는 10~99 순서)만 있을 때 같은 검정을 한다. 요약 파일용."""
    digits = DIGITS_1 if n_digits == 1 else DIGITS_2
    exp_prop = BENFORD_1 if n_digits == 1 else BENFORD_2
    observed = np.asarray(observed, dtype=float)
    n = int(observed.sum())
    if n == 0:
        return {"n": 0}
    obs_prop = observed / n
    expected = exp_prop * n

    # --- 카이제곱 적합도 검정 ---
    # H0: 관측된 첫 자릿수 분포 = 벤포드 분포
    # H1: 다르다
    # f_obs = 실제로 센 개수, f_exp = 벤포드라면 기대되는 개수 (합계가 같아야 함)
    chi2, p = stats.chisquare(f_obs=observed, f_exp=expected)

    # --- MAD ---
    # 카이제곱은 n이 커지면 아주 작은 차이도 유의하게 나온다(과민).
    # MAD는 n에 거의 영향을 받지 않아 '얼마나 벗어났나'를 크기로 보여준다.
    mad = np.mean(np.abs(obs_prop - exp_prop))

    # --- 자릿수별 Z 통계량 (Nigrini) ---
    #   z = (|p_obs - p_exp| - 1/(2n)) / sqrt(p_exp(1-p_exp)/n)
    #   1/(2n)은 연속성 보정. 차이보다 클 때는 보정하지 않는다.
    diff = np.abs(obs_prop - exp_prop)
    cc = np.where(1 / (2 * n) < diff, 1 / (2 * n), 0)
    z = (diff - cc) / np.sqrt(exp_prop * (1 - exp_prop) / n)

    return {
        "n": n,
        "digits": digits,
        "observed": observed,
        "obs_prop": obs_prop,
        "exp_prop": exp_prop,
        "chi2": float(chi2),
        "p": float(p),
        "mad": float(mad),
        "conformity": mad_conformity(mad, n_digits),
        "z": z,
    }


# ---------------------------------------------------------------------------
# 두 번째 자릿수 (이익 반올림 검정용)
# ---------------------------------------------------------------------------
DIGITS_SECOND = np.arange(0, 10)
# P(두 번째 자릿수 = d) = Σ(첫 자릿수 k=1~9) log10(1 + 1/(10k + d))
#   → 0이 약 12.0%, 9가 약 8.5%. 첫 자릿수보다 훨씬 평평하다.
BENFORD_SECOND = np.array([np.log10(1 + 1 / (10 * np.arange(1, 10) + d)).sum() for d in DIGITS_SECOND])


def second_digits(values, min_value: float = 10) -> np.ndarray:
    """금액 → 두 번째 자릿수(0~9). 1,980,000,000 → 9 / 2,010,000,000 → 0"""
    x = pd.to_numeric(pd.Series(values), errors="coerce").abs().dropna()
    x = x[x >= min_value].to_numpy()
    if len(x) == 0:
        return np.array([], dtype=int)
    first_two = np.floor(x / 10.0 ** (np.floor(np.log10(x)) - 1)).astype(int)
    first_two = np.clip(first_two, 10, 99)
    return first_two % 10


def second_digit_test(values, loss: bool = False) -> dict:
    """
    이익의 두 번째 자릿수 검정 (Carslaw 1988, Thomas 1989).

    아이디어: 사람은 1.98억보다 2.0억을 훨씬 크게 느낀다. 그래서 이익이 '앞자리가 바뀌기 직전'이면
    경영진이 살짝 끌어올려 넘기고 싶어 한다 → 두 번째 자릿수에 0이 많고 9가 적어진다.
    손실은 반대로 줄여 보이고 싶어 한다(-2.01억 → -1.99억) → 9가 많고 0이 적어진다.

    검정
      - 카이제곱: 0~9 전체 분포가 벤포드 두 번째 자릿수 분포와 같은가 (H0: 같다)
      - 이항검정(단측): 이익이면 'H1: 0의 비율 > 기대', 'H1: 9의 비율 < 기대'
                        손실이면 방향을 뒤집는다.
    """
    d = second_digits(values)
    n = len(d)
    if n == 0:
        return {"n": 0}
    observed = np.bincount(d, minlength=10)
    obs_prop = observed / n
    chi2, p = stats.chisquare(f_obs=observed, f_exp=BENFORD_SECOND * n)
    alt0, alt9 = ("less", "greater") if loss else ("greater", "less")
    b0 = stats.binomtest(int(observed[0]), n, BENFORD_SECOND[0], alternative=alt0)
    b9 = stats.binomtest(int(observed[9]), n, BENFORD_SECOND[9], alternative=alt9)
    z = (obs_prop - BENFORD_SECOND) / np.sqrt(BENFORD_SECOND * (1 - BENFORD_SECOND) / n)
    return {"n": n, "digits": DIGITS_SECOND, "observed": observed, "obs_prop": obs_prop,
            "exp_prop": BENFORD_SECOND, "chi2": float(chi2), "p": float(p), "z": z,
            "p_zero": float(b0.pvalue), "p_nine": float(b9.pvalue), "alt_zero": alt0, "alt_nine": alt9}


_MAD_NULL_CACHE: dict = {}


def mad_null(n: int, n_digits: int = 1, reps: int = 4000, seed: int = 0) -> np.ndarray:
    """
    '데이터가 완벽하게 벤포드를 따를 때' n개 표본에서 나오는 MAD의 분포를 시뮬레이션.

    왜 필요한가?
      표본이 작으면 우연한 들쭉날쭉함만으로도 MAD가 커진다.
      재무제표 한 장은 계정이 100~250개뿐이라, 벤포드를 완벽히 따르더라도
      MAD가 0.015를 넘어 Nigrini 기준으로 'Nonconformity'가 나오기 쉽다.
      그래서 회사-연도 단위에서는 MAD 자체보다
        excess MAD = 관측 MAD - (같은 n에서 기대되는 MAD)
      와 시뮬레이션 p-value 로 비교하는 편이 공정하다.
    """
    k = (n, n_digits, reps)
    if k not in _MAD_NULL_CACHE:
        p = BENFORD_1 if n_digits == 1 else BENFORD_2
        rng = np.random.default_rng(seed)
        draws = rng.multinomial(n, p, size=reps) / n      # reps x 자릿수
        _MAD_NULL_CACHE[k] = np.abs(draws - p).mean(axis=1)
    return _MAD_NULL_CACHE[k]


def mad_vs_null(mad: float, n: int, n_digits: int = 1) -> tuple[float, float]:
    """(excess MAD, 시뮬레이션 p-value) 반환. p = 벤포드 하에서 이만큼 이상 벗어날 확률."""
    null = mad_null(n, n_digits)
    return float(mad - null.mean()), float((null >= mad).mean())


def digit_table(result: dict) -> pd.DataFrame:
    """benford_test() 결과를 자릿수별 표로 정리 (Z > 1.96 이면 5% 수준에서 튐)."""
    return pd.DataFrame({
        "digit": result["digits"],
        "observed": result["observed"],
        "obs_prop": result["obs_prop"].round(4),
        "benford_prop": result["exp_prop"].round(4),
        "diff": (result["obs_prop"] - result["exp_prop"]).round(4),
        "z": result["z"].round(2),
        "flag_5pct": result["z"] > 1.96,
    })


if __name__ == "__main__":
    # 간단한 자기 점검: 로그정규 분포(벤포드에 잘 맞음) vs 균등분포(안 맞음)
    rng = np.random.default_rng(0)
    good = rng.lognormal(mean=15, sigma=3, size=5000)
    bad = rng.uniform(10_000, 99_999, size=5000)
    for name, x in [("lognormal", good), ("uniform", bad)]:
        r = benford_test(x)
        print(f"{name:10s} n={r['n']}  chi2={r['chi2']:.1f}  p={r['p']:.3g}  "
              f"MAD={r['mad']:.4f}  {r['conformity']}")
