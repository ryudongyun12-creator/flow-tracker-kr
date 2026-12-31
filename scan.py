# -*- coding: utf-8 -*-
"""
국장 수급 트래커: 매일 스캔 (GitHub Actions가 국장 마감 뒤 실행)

외국인·기관·개인의 일별 순매수(네이버 금융)로 종목의 상승을 투자자별로 나눕니다.

상승 나누기(순기여)
  오른 날의 상승분은 그날 순매수한 투자자끼리 순매수 금액 비율로 나눠 갖고,
  내린 날의 하락분은 그날 순매도한 투자자끼리 순매도 금액 비율로 나눠 갖습니다.
  기간 전체를 더하면 외국인 + 기관 + 개인 + 기타법인 = 그 기간 주가 등락률이 됩니다.

    python scan.py state      # state/flow.json 저장, state/raw.json.gz에 일별 순매수 보관
"""

import csv
import datetime as dt
import gzip
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

LIST = "https://m.stock.naver.com/api/stocks"
STOCK = "https://m.stock.naver.com/api/stock"
PRICE = "https://api.finance.naver.com/siseJson.naver"
LINK = "https://ryudongyun12-creator.github.io/inters-link/data"   # 미국 종목과 국내 종목의 연계, 미국 일봉
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
SEOUL = ZoneInfo("Asia/Seoul")
WORKERS = 8
KEEP = 250               # 보관하는 거래일 수 (최근 1년)
PAGE = 60                # 네이버가 한 번에 주는 최대 일수
MIN_VALUE = 1e9          # 20일 평균 거래대금 10억 원 미만은 뺌
MAX_MOVE = 0.31          # 가격제한폭을 넘는 등락(상장 첫날, 정리매매)은 계산에서 뺌
WINDOWS = [("d1", 1), ("d5", 5), ("d20", 20), ("d60", 60), ("ytd", None), ("y1", 240)]
US_UP = 1.0              # 미장 신호: 연계된 미국 종목 평균이 이 이상(%) 오르고
F_BUY = 0.05             # 다음 국장에서 외국인 순매수가 그 종목 거래대금의 이 비율 이상
LINK_LEVEL = 2           # 연계지도의 사업 연관 단계(3 같은 사업, 2 연관 사업) 하한
SIGNAL_DAYS = 20         # 신호가 몇 번 나왔는지 세는 거래일 수
RS_SELL = 60             # RS가 이 아래로 내려가면 매도 신호
SELL_DAYS = 5            # 매도 신호를 화면에 남겨 두는 거래일 수
MIN_OK = 0.95
AFTER_MARKET_END = dt.time(20, 0)
_local = threading.local()


def log(m):
    print(m, flush=True)


def get(url, **params):
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers.update(HEADERS)
    for attempt in range(4):
        try:
            r = _local.s.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 * 2 ** attempt)


def pages(url):
    """목록을 끝까지 받음. 받는 사이 순서가 바뀌면 빠지는 종목이 생기므로 전체 개수가 찰 때까지 다시 훑음."""
    found = {}
    for _ in range(5):
        page, total = 1, 0
        while True:
            js = get(url, page=page, pageSize=100).json()
            found.update((x["itemCode"], x) for x in js["stocks"])
            total = js.get("totalCount", 0)
            if page * 100 >= total or not js["stocks"]:
                break
            page += 1
        if len(found) >= total:
            break
    return list(found.values())


def universe():
    """코스피·코스닥 보통주 {코드: (이름, 시장, 시가총액)}. ETF·ETN, 우선주, 스팩은 뺌."""
    out = {}
    for market, name in (("KOSPI", "코스피"), ("KOSDAQ", "코스닥")):
        rows = [x for x in pages(f"{LIST}/marketValue/{market}")
                if x["stockEndType"] == "stock" and x["itemCode"].endswith("0") and "스팩" not in x["stockName"]]
        if len(rows) < 500:
            raise RuntimeError(f"{name} 종목 목록이 {len(rows)}개뿐입니다")
        out.update((x["itemCode"], (x["stockName"], name, float(x["marketValue"].replace(",", "")) * 1e8)) for x in rows)
    return out


def industries():
    out = {}
    try:
        for g in get(f"{LIST}/industry", page=1, pageSize=100).json()["groups"]:
            out.update({x["itemCode"]: g["name"] for x in pages(f"{LIST}/industry/{g['no']}")})
    except Exception as e:
        log(f"  업종 일부 실패({type(e).__name__})")
    return out


def closes(code, end):
    """분할을 보정한 일별 종가와 거래량."""
    start = end - dt.timedelta(days=420)
    text = get(PRICE, symbol=code, requestType=1, timeframe="day",
               startTime=start.strftime("%Y%m%d"), endTime=end.strftime("%Y%m%d")).text
    rows = re.findall(r'\["(\d{8})",\s*[\d.]+,\s*[\d.]+,\s*[\d.]+,\s*([\d.]+),\s*([\d.]+)', text)
    return {d: (float(c), float(v)) for d, c, v in rows if float(c) > 0}


def num(s):
    s = str(s).replace(",", "").replace("+", "")
    return 0.0 if s in ("-", "", "None") else float(s)


def flow_page(code, before=None):
    """[날짜, 외국인, 기관, 개인 순매수(주), 종가, 거래량, 외국인 보유율] 최신순. before보다 앞선 날만."""
    js = get(f"{STOCK}/{code}/trend", pageSize=PAGE, **({"bizdate": before} if before else {})).json()
    rows = [[x["bizdate"], num(x["foreignerPureBuyQuant"]), num(x["organPureBuyQuant"]), num(x["individualPureBuyQuant"]),
             num(x["closePrice"]), num(x["accumulatedTradingVolume"]), num(str(x["foreignerHoldRatio"]).rstrip("%"))] for x in js]
    return [r for r in rows if not before or r[0] < before]


def flows(code, saved, floor, day):
    """저장해 둔 기록에 최근 것을 더함. 빈 구간이 있으면 floor 날짜까지 거슬러 받음."""
    have = {r[0]: r for r in saved}
    before = None
    while True:
        rows = flow_page(code, before)
        joined = any(r[0] in have for r in rows)
        have.update((r[0], r) for r in rows if r[0] <= day)
        if not rows or rows[-1][0] <= floor or len(rows) < PAGE // 2:
            break
        # 저장분과 이어졌고 저장분이 충분히 길면 끝
        if joined and min(have) <= floor:
            break
        before = rows[-1][0] if not joined else min(have)
    return [have[d] for d in sorted(have)][-(KEEP + 10):]


def split_moves(lr, nets):
    """하루 로그등락을 투자자별로 나눔. nets는 (날, 투자자) 순매수 금액."""
    side = np.where(lr[:, None] > 0, nets, -nets).clip(min=0)
    total = side.sum(axis=1)
    part = np.divide(side, total[:, None], out=np.zeros_like(side), where=total[:, None] > 0)
    part[total <= 0, -1] = 1            # 나눌 상대가 없는 날은 기타로
    return part * lr[:, None]


def frame(rows, px):
    """종목 하나의 일별 표. 열: 등락(로그), 외국인·기관·개인·기타 순매수 금액, 거래대금, 보정 종가."""
    a = [r for r in rows if r[0] in px]
    if len(a) < 6:
        return None
    raw = np.array([r[1:6] for r in a], dtype=float)
    c = np.array([px[r[0]][0] for r in a])
    ret = np.append(0, c[1:] / c[:-1] - 1)
    ret[np.abs(ret) > MAX_MOVE] = 0
    f, i, p = (raw[:, k] * raw[:, 3] for k in range(3))
    return {"d": [r[0] for r in a], "lr": np.log1p(ret), "nets": np.column_stack([f, i, p, -(f + i + p)]),
            "val": raw[:, 3] * raw[:, 4], "c": c, "hold": a[-1][6]}


def window(t, parts, k):
    lr = t["lr"][-k:].sum()
    total = np.expm1(lr)
    scale = total / lr if abs(lr) > 1e-9 else 1.0     # 로그등락 합을 실제 등락률(%)에 맞춤
    n = t["nets"][-k:].sum(axis=0) / 1e8
    return ([round(total * 100, 1)] + [round(float(v), 1) for v in parts[-k:].sum(axis=0) * scale * 100]
            + [round(float(v), 1) for v in n[:3]] + [round(float(t["val"][-k:].sum() / 1e8), 1)])


def streak(v):
    """오늘까지 순매수가 이어진 거래일 수. 0 이하인 날에서 끊긴다."""
    stop = np.flatnonzero(v <= 0)
    return int(len(v) - 1 - stop[-1]) if len(stop) else len(v)


def detail(t, k):
    """펼쳐 보는 차트: 주마다 종가와 누적 순매수(억 원), 최근 10일 표."""
    n = min(k, len(t["d"]))
    d, c, cum = t["d"][-n:], t["c"][-n:], np.cumsum(t["nets"][-n:, :3], axis=0) / 1e8
    week = [dt.datetime.strptime(x, "%Y%m%d").isocalendar()[:2] for x in d]
    at = [i for i in range(n) if i == n - 1 or week[i] != week[i + 1]]
    day = [[d[i], int(c[i]), round(float(np.expm1(t["lr"][-n:][i]) * 100), 2)] + [round(float(v), 1) for v in t["nets"][-n:][i, :3] / 1e8] + [round(float(t["val"][-n:][i] / 1e8), 1)]
           for i in range(n - 1, max(-1, n - 11), -1)]
    return [[d[i] for i in at], [int(c[i]) for i in at]] + [[round(float(cum[i, j])) for i in at] for j in range(3)] + [day]


def strength(px, codes, cal):
    """RS(0~100)와 트렌드 템플릿. {코드: [RS, 3개월 등락률, 상장 1년 미만, 템플릿, RS가 RS_SELL 아래로 내려간 날 또는 None, 그 전날 RS]}

    RS는 3개월 수익률의 두 배에 6, 9, 12개월 수익률을 더해 오늘 대상 종목끼리 줄 세운 값.
    상장 1년 미만은 모자라는 기간을 상장 뒤 첫 종가부터의 수익률로 채운다.
    """
    C = pd.DataFrame({c: {d: v[0] for d, v in px[c].items()} for c in codes}).reindex(cal).ffill()
    first = C.bfill().iloc[0]
    gain = lambda n: (C / C.shift(n)).fillna(C / first)
    raw = 2 * gain(63) + gain(126) + gain(189) + gain(252)
    raw = raw.iloc[-(SELL_DAYS + 1):]
    rs = (raw.rank(axis=1) - 1).div(raw.notna().sum(axis=1) - 1, axis=0) * 100
    now, last, m3 = rs.iloc[-1], C.iloc[-1], (gain(63).iloc[-1] - 1) * 100
    ma = {n: C.rolling(n).mean() for n in (50, 150, 200)}
    year = C.tail(252)
    tt = ((last > ma[50].iloc[-1]) & (ma[50].iloc[-1] > ma[150].iloc[-1]) & (ma[150].iloc[-1] > ma[200].iloc[-1])
          & (ma[200].iloc[-1] > ma[200].iloc[-21]) & (last >= 1.25 * year.min()) & (last >= 0.75 * year.max()) & (now >= 70))
    young = C.shift(252).iloc[-1].isna()
    out = {}
    for c in codes:
        v, fell = rs[c].to_numpy(), None
        if v[-1] < RS_SELL:             # 지금 기준 아래이면 가장 최근에 내려온 날을 찾음
            fell = next((i for i in range(len(v) - 1, 0, -1) if v[i] < RS_SELL <= v[i - 1]), None)
        out[c] = [round(float(now[c]), 1), round(float(m3[c]), 1), int(young[c]), int(tt[c]),
                  rs.index[fell] if fell else None, round(float(v[fell - 1]), 1) if fell else None]
    return out


def us_signal(tables, day):
    """국장 하루마다 바로 앞 미장에서 연계 미국 종목이 평균 몇 % 올랐는지 붙이고, 외국인 순매수와 함께 봄."""
    js = get(f"{LINK}/link.json").json()
    col = {c: i for i, c in enumerate(js["links"]["cols"])}
    name = {r[0]: r[1] for r in js["us"]["rows"]}
    theme = {r[0]: r[js["us"]["cols"].index("theme")] for r in js["us"]["rows"]}
    by = {}
    for r in js["links"]["rows"]:
        if r[col["level"]] >= LINK_LEVEL and r[col["kr_code"]] in tables:
            by.setdefault(r[col["kr_code"]], []).append(r[col["ticker"]])
    us = sorted({t for v in by.values() for t in v})

    def one(t):
        try:
            x = get(f"{LINK}/px/us/{t}.json").json()
            return t, dict(zip((d.replace("-", "") for d in x["d"]), x["c"]))
        except Exception:
            return t, None
    with ThreadPoolExecutor(12) as ex:
        px = {t: x for t, x in ex.map(one, us) if x}
    U = pd.DataFrame(px).sort_index()
    if len(px) < len(us) * MIN_OK:
        raise RuntimeError(f"미국 시세가 {len(px)}/{len(us)}개뿐입니다")
    R = U.pct_change(fill_method=None) * 100
    kr = tables["005930"]["d"][-(SIGNAL_DAYS + 1):]
    pair, last = {}, None
    for k in kr:
        u = [x for x in R.index if x < k]
        if u and u[-1] != last:         # 미국이 쉬어 새 미장이 없던 날은 신호를 만들지 않음
            pair[k] = last = u[-1]
    pair.pop(kr[0], None)
    # 미장 자료가 국장 하루 전까지 와 있지 않으면(연계지도 갱신이 늦음) 그 하루는 비워 둠
    gap = (dt.datetime.strptime(day, "%Y%m%d") - dt.datetime.strptime(U.index[-1], "%Y%m%d")).days
    if gap > 1 and dt.datetime.strptime(day, "%Y%m%d").weekday() > 0:
        log(f"  미장 자료가 {U.index[-1]}까지라 {day}의 신호를 만들지 않습니다")
        pair.pop(day, None)
    out, hits = {}, {}
    for code, ts in by.items():
        t = tables[code]
        ts = [x for x in dict.fromkeys(ts) if x in R]
        pos = {d: i for i, d in enumerate(t["d"])}
        for k, u in pair.items():
            i, r = pos.get(k), R.loc[u, ts].dropna()
            if i is None or not len(r) or t["val"][i] <= 0:
                continue
            on = r.mean() >= US_UP and t["nets"][i, 0] >= F_BUY * t["val"][i]
            hits[code] = hits.get(code, 0) + int(on)
            if k == day:
                top = r.sort_values(ascending=False)[:3]
                out[code] = [round(float(r.mean()), 2), len(r), int(on), [[x, name.get(x, x), round(float(v), 2)] for x, v in top.items()], theme.get(top.index[0], "")]
    return {c: v + [hits.get(c, 0)] for c, v in out.items()}, pair.get(day)


def sectors(codes):
    """data/sectors.csv: 한 종목이 여러 섹터에 들어간다. [섹터, [품목], [코드]] 목록과 섹터가 없는 종목 수"""
    out = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sectors.csv"), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["코드"] in codes:
                out.setdefault(r["섹터"], [r["섹터"], r["품목"].split("/"), []])[2].append(r["코드"])
    return list(out.values()), len(codes - {c for s in out.values() for c in s[2]})


def main():
    began = time.time()
    state = sys.argv[1] if len(sys.argv) > 1 else "state"
    os.makedirs(state, exist_ok=True)
    now = dt.datetime.now(SEOUL)
    raw_path = os.path.join(state, "raw.json.gz")
    saved = {}
    if os.path.exists(raw_path):
        with gzip.open(raw_path, "rt", encoding="utf-8") as f:
            saved = json.load(f)
    # 기준일: 투자자별 순매수가 이미 나온 가장 최근 거래일
    lead = next(r for r in flow_page("005930") if r[1] or r[2])
    day = lead[0]
    end = dt.datetime.strptime(day, "%Y%m%d").date()
    uni = universe()
    log(f"종목 {len(uni):,}개, 기준일 {day}")

    def price(code):
        try:
            return code, closes(code, end)
        except requests.RequestException:
            return code, None
    with ThreadPoolExecutor(WORKERS) as ex:
        px = dict(ex.map(price, uni))
    bad = sum(v is None for v in px.values())
    if bad > len(uni) * (1 - MIN_OK):
        raise RuntimeError(f"시세 실패 {bad}개")
    liquid = [c for c, v in px.items() if v and day in v and v[day][1] > 0
              and np.mean([a * b for a, b in list(v.values())[-20:]]) >= MIN_VALUE]
    log(f"거래대금 10억 원 이상 {len(liquid):,}개 ({(time.time() - began) / 60:.1f}분)")

    cal = sorted(px["005930"])
    floor = cal[-KEEP] if len(cal) >= KEEP else cal[0]

    def flow(code):
        try:
            return code, flows(code, saved.get(code, []), floor, day)
        except (requests.RequestException, ValueError, KeyError) as e:
            log(f"  {code} 수급 실패({type(e).__name__})")
            return code, None
    with ThreadPoolExecutor(WORKERS) as ex:
        got = dict(ex.map(flow, liquid))
    bad = sum(v is None for v in got.values())
    if bad > len(liquid) * (1 - MIN_OK):
        raise RuntimeError(f"수급 실패 {bad}개")
    log(f"수급 {len(got) - bad:,}개 ({(time.time() - began) / 60:.1f}분)")

    tables = {}
    for c, rows in got.items():
        t = frame(rows, px[c]) if rows else None
        if t and t["d"][-1] == day:
            tables[c] = t
    try:
        sig, us_day = us_signal(tables, day)
    except Exception as e:
        log(f"  미장 신호 실패({type(e).__name__}: {e})")
        sig, us_day = {}, None

    power = strength(px, list(tables), [d for d in cal if d <= day])
    ind = industries()
    rows, year = [], day[:4]
    for c, t in tables.items():
        parts = split_moves(t["lr"], t["nets"])
        wins = []
        for _, k in WINDOWS:
            k = k or sum(d[:4] == year for d in t["d"])
            wins.append(window(t, parts, min(k, len(t["d"]))))
        name, market, cap = uni[c]
        rows.append([c, name, market, ind.get(c, "미분류"), round(cap / 1e8), int(t["c"][-1]), round(float(np.expm1(t["lr"][-1]) * 100), 2),
                     round(float(t["val"][-20:].mean() / 1e8), 1), t["hold"], len(t["d"]), wins, sig.get(c), detail(t, 240), *power[c],
                     [streak(t["nets"][:, 0] + t["nets"][:, 1]), streak(t["nets"][:, 0]), streak(t["nets"][:, 1])]])
    rows.sort(key=lambda r: -(r[10][4][1] + r[10][4][2]))
    ytd_days = sum(d[:4] == year for d in tables["005930"]["d"])
    meta = {"day": day, "us_day": us_day, "time_kst": now.strftime("%Y-%m-%d %H:%M"), "timestamp": now.timestamp(),
            "final": not (end == now.date() and now.time() < AFTER_MARKET_END), "year": year, "ytd_days": ytd_days,
            "count": len(rows), "rs_sell": RS_SELL, "sell_days": SELL_DAYS, "us_up": US_UP, "f_buy": F_BUY * 100, "windows": [w for w, _ in WINDOWS]}
    meta["sectors"], meta["no_sector"] = sectors({r[0] for r in rows})
    if meta["no_sector"]:
        log(f"  섹터가 없는 종목 {meta['no_sector']}개 (data/sectors.csv에 추가 필요)")
    cols = ["code", "name", "market", "sector", "cap", "price", "chg", "val20", "hold", "days", "win", "us", "detail", "rs", "m3", "young", "tt", "fell", "rs_before", "run"]
    if len(rows) < 500:
        raise RuntimeError(f"결과가 {len(rows)}개뿐입니다")
    with open(os.path.join(state, "flow.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "cols": cols, "rows": rows}, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with gzip.open(raw_path, "wt", encoding="utf-8") as f:
        json.dump({c: v for c, v in got.items() if v}, f, separators=(",", ":"))
    log(f"  트렌드 템플릿 {sum(v[3] for v in power.values())}개, RS {RS_SELL} 이탈 {sum(bool(v[4]) for v in power.values())}개")
    log(f"완료: {len(rows):,}개, 미장 신호 {sum(bool(r[11] and r[11][2]) for r in rows)}개, {(time.time() - began) / 60:.1f}분")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"수급 스캔 실패: {type(e).__name__}: {e}")
        sys.exit(1)
