"""
DART '재무정보 일괄다운로드' 원본 → 벤포드용 요약 파일

사용법
  1) DART에서 받은 zip 파일들을 raw/ 폴더에 넣는다 (압축 풀 필요 없음)
       raw/2025_4Q_BS_....zip, raw/2025_4Q_PL_....zip, raw/2025_4Q_CF_....zip
       raw/2024_4Q_BS_....zip ...
  2) python build_summary.py
  3) data/summary_2025.csv.gz 같은 연도별 파일이 생긴다 → 이 파일만 GitHub에 올린다.

요약 파일 한 줄 = 한 회사의 한 사업연도
  d1~d9   : 첫 자릿수가 1~9인 금액 개수
  dd10~dd99 : 첫 두 자릿수가 10~99인 금액 개수
  op_income, net_income : 영업이익, 당기순이익 (원, 손실은 음수) → 이익 두 번째 자릿수 검정용
그 밖의 금액은 저장하지 않는다. 벤포드 검정에는 자릿수 개수만 있으면 되기 때문.

처리 규칙
  - 상장사(유가증권·코스닥)만
  - 연결재무제표가 있으면 연결, 없으면 별도
  - '당기' 금액만 사용 (전기·전전기는 이전 연도 파일과 겹침)
  - 회사-연도 안에서 같은 금액은 한 번만 셈 (당기순이익이 여러 표에 반복되는 문제)
  - 10원 미만 제외
"""
from __future__ import annotations

import csv
import io
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUT = ROOT / "data"
MARKETS = {"유가증권시장상장법인": "유가증권", "코스닥시장상장법인": "코스닥"}
EARNINGS = {"dart_OperatingIncomeLoss": "op_income", "ifrs-full_ProfitLoss": "net_income"}

csv.field_size_limit(10**7)


def iter_txt(raw_dir: Path):
    """raw 폴더의 zip 안 txt와, 이미 풀어 둔 txt를 모두 돌려준다: (파일이름, 바이트)."""
    for p in sorted(raw_dir.rglob("*")):
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    if info.filename.lower().endswith(".txt"):
                        # zip 안 파일 이름이 CP949로 저장돼 있어 깨질 수 있다 → 연도는 zip 이름에서 찾는다
                        yield p.name, z.read(info)
        elif p.suffix.lower() == ".txt":
            yield p.name, p.read_bytes()


def year_of(name: str) -> int | None:
    m = re.match(r"(\d{4})", name)
    return int(m.group(1)) if m else None


def parse_file(raw: bytes):
    """한 txt 파일 → (종목코드, 회사명, 시장, 업종코드, 업종명, 연결여부, 항목코드, 금액) 행들. 금액은 부호 유지."""
    text = raw.decode("cp949", errors="replace")
    reader = csv.reader(io.StringIO(text), delimiter="\t")
    header = [h.strip() for h in next(reader)]
    # 손익계산서 파일은 헤더 중간에 빈 칸이 끼어 있어 '당기' 위치가 파일마다 다르다 → 헤더에서 찾는다
    col = {h: i for i, h in enumerate(header) if h}
    i_kind, i_code, i_name = col["재무제표종류"], col["종목코드"], col["회사명"]
    i_mkt, i_ind, i_indnm, i_cur = col["시장구분"], col["업종"], col["업종명"], col["당기"]
    i_item = col["항목코드"]
    for row in reader:
        if len(row) <= i_cur:
            continue
        mkt = MARKETS.get(row[i_mkt].strip())
        if mkt is None:
            continue
        amt = row[i_cur].strip().replace(",", "")
        if not amt:
            continue
        try:
            v = float(amt)
        except ValueError:
            continue
        # 표 이름 끝부분: 2022년 이전 "-연결재무제표"/"-별도재무제표", 2023년부터 " - 연결"/" - 별도"
        consolidated = "연결" in row[i_kind].rsplit("-", 1)[-1]
        yield (row[i_code].strip().strip("[]"), row[i_name].strip(), mkt,
               row[i_ind].strip(), row[i_indnm].strip(), consolidated, row[i_item].strip(), v)


def lead_digits(values: np.ndarray):
    exp = np.floor(np.log10(values))
    d1 = np.clip(np.floor(values / 10.0 ** exp).astype(int), 1, 9)
    d2 = np.clip(np.floor(values / 10.0 ** (exp - 1)).astype(int), 10, 99)
    return d1, d2


def main():
    if not RAW.exists():
        sys.exit(f"{RAW} 폴더를 만들고 DART에서 받은 zip 파일을 넣어 주세요.")

    # (연도, 종목코드) → 회사 정보, 연결/별도별 금액 집합
    info = {}
    amounts = defaultdict(lambda: {True: set(), False: set()})
    earnings = defaultdict(lambda: {True: {}, False: {}})   # 처음 나온 값을 쓴다
    n_files = 0
    for fname, raw in iter_txt(RAW):
        year = year_of(fname)
        if year is None:
            print(f"  연도를 알 수 없어 건너뜀: {fname}")
            continue
        n_files += 1
        for code, name, mkt, ind, indnm, cons, item, v in parse_file(raw):
            key = (year, code)
            if item in EARNINGS:
                earnings[key][cons].setdefault(EARNINGS[item], v)
            v = abs(v)
            if v < 10:
                continue
            info[key] = (name, mkt, ind, indnm)
            amounts[key][cons].add(v)   # set → 같은 금액은 자동으로 한 번만
    print(f"txt {n_files}개 읽음, 회사-연도 {len(info):,}개")

    rows = []
    for key, by_fs in amounts.items():
        cons = bool(by_fs[True])
        vals = np.fromiter(by_fs[cons], dtype=float)
        if len(vals) == 0:
            continue
        d1, d2 = lead_digits(vals)
        c1 = np.bincount(d1, minlength=10)[1:10]
        c2 = np.bincount(d2, minlength=100)[10:100]
        name, mkt, ind, indnm = info[key]
        row = {"year": key[0], "stock_code": key[1], "corp_name": name, "market": mkt,
               "industry_code": ind, "industry_name": indnm,
               "fs": "연결" if cons else "별도", "n": len(vals)}
        e = earnings[key]
        for field in EARNINGS.values():   # 고른 재무제표(연결/별도)의 값, 없으면 다른 쪽
            row[field] = e[cons].get(field, e[not cons].get(field))
        row.update({f"d{d}": int(c) for d, c in zip(range(1, 10), c1)})
        row.update({f"dd{d}": int(c) for d, c in zip(range(10, 100), c2)})
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["year", "stock_code"])
    OUT.mkdir(exist_ok=True)
    for year, g in df.groupby("year"):
        path = OUT / f"summary_{year}.csv.gz"
        g.to_csv(path, index=False, encoding="utf-8")
        print(f"  {path.name}: {len(g):,}개 회사, {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
