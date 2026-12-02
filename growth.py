"""
每周成长股精选：全市场财报数据初筛「成长性好 + 估值不贵」的公司。

流程：
  1. 东方财富业绩报表（akshare stock_yjbb_em）取最近 5 个报告期的全市场财报
  2. 算 TTM（滚动四个季度）营收、归母净利润及同比，PE(TTM) = 总市值 / TTM 归母净利润，PEG = PE / 净利增速
  3. 硬过滤：盈利、增长、ROE、现金流、估值
  4. 打分：成长 40% + 质量 25% + 估值 35%（行业内 PE 相对高低也计入）
  5. 前 60 名逐只查扣非净利润（新浪财务摘要），剔除利润主要靠一次性收益的公司
  6. 输出 data/growth/candidates/latest.json（及按日期存档），供 Claude 挑选 10 只并写推荐理由

模式（环境变量 MODE）：
  prepare  只生成候选（Claude 每周定时任务触发）
  auto     兜底：本周还没推送过，就按分数直接选 10 只、用规则写理由并推送
"""
import datetime as dt
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

import data

OUT = data.DATA_DIR / "growth"
CAND_DIR = OUT / "candidates"
PICK_DIR = OUT / "picks"
HISTORY = OUT / "history.csv"
SENT = OUT / "last_sent.txt"

# ================= 参数 =================
MIN_CAP = 50e8          # 总市值下限
MAX_PE = 50             # PE(TTM) 上限
MAX_PEG = 1.5           # 候选 PEG 上限（PEG≤1 视为便宜）
MIN_REV_G = 0.10        # TTM 营收同比下限
MIN_NP_G = 0.15         # TTM 归母净利同比下限
MIN_NP_G_YTD = 0.10     # 今年累计归母净利同比下限（防止增长在今年已经失速）
MIN_ROE = 0.08          # 年化 ROE 下限
G_CAP = 0.60            # 计算 PEG 和打分时增速封顶，避免低基数暴增把 PEG 压得过低
DEEP_N = 60             # 逐只核查扣非的数量
OUT_N = 30              # 输出给 Claude 的候选数
PICK_N = 10
MAX_PER_IND = 2


def latest_period(today: dt.date) -> tuple[int, int]:
    """已基本披露完毕的最近报告期 (年, 季度)"""
    y, m = today.year, today.month
    if m >= 11:
        return y, 3
    if m >= 9:
        return y, 2
    if m >= 5:
        return y, 1
    return y - 1, 3


def pdate(y: int, q: int) -> str:
    return f"{y}{['0331', '0630', '0930', '1231'][q - 1]}"


def prev_q(y: int, q: int) -> tuple[int, int]:
    return (y, q - 1) if q > 1 else (y - 1, 4)


def col(df: pd.DataFrame, *keys: str) -> str:
    for c in df.columns:
        if all(k in str(c) for k in keys):
            return c
    raise KeyError(f"找不到包含 {keys} 的列，现有列：{list(df.columns)}")


def yjbb(date: str) -> pd.DataFrame:
    import akshare as ak
    last = None
    for i in range(3):
        try:
            df = ak.stock_yjbb_em(date=date)
            break
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"业绩报表 {date} 第 {i + 1} 次失败：{str(e)[:120]}")
            time.sleep(5)
    else:
        raise last
    out = pd.DataFrame({
        "code": df[col(df, "代码")].astype(str).str.zfill(6),
        "name": df[col(df, "简称")].astype(str),
        "rev": data.num(df[col(df, "营业总收入", "营业总收入")] if "营业总收入-营业总收入" in df.columns else df[col(df, "营业总收入")]),
        "rev_g": data.num(df[col(df, "营业总收入", "同比")]) / 100,
        "np": data.num(df[col(df, "净利润-净利润")] if "净利润-净利润" in df.columns else df[col(df, "净利润")]),
        "np_g": data.num(df[col(df, "净利润", "同比")]) / 100,
        "roe": data.num(df[col(df, "净资产收益率")]) / 100,
        "ocf_ps": data.num(df[col(df, "经营现金流")]),
        "eps": data.num(df[col(df, "每股收益")]),
        "gm": data.num(df[col(df, "毛利率")]) / 100,
        "industry": df[col(df, "行业")].astype(str),
    })
    out = out.drop_duplicates("code").set_index("code")
    print(f"业绩报表 {date}：{len(out)} 家")
    return out


def load_fin(today: dt.date) -> tuple[dict, tuple[int, int]]:
    y, q = latest_period(today)
    cur = yjbb(pdate(y, q))
    if len(cur) < 3000:  # 披露还不全，退一个季度
        print(f"{pdate(y, q)} 只有 {len(cur)} 家，退回上一报告期")
        y, q = prev_q(y, q)
        cur = yjbb(pdate(y, q))
    F = {"cur": cur, "same1": yjbb(pdate(y - 1, q))}
    if q != 4:
        F["ann1"] = yjbb(pdate(y - 1, 4))
        F["ann2"] = yjbb(pdate(y - 2, 4))
        F["same2"] = yjbb(pdate(y - 2, q))
    return F, (y, q)


def ttm(F: dict, field: str, lag: int) -> pd.Series:
    """lag=0 当前 TTM；lag=1 一年前的 TTM"""
    if "ann1" not in F:  # 最新就是年报
        return F["cur" if lag == 0 else "same1"][field]
    if lag == 0:
        return F["cur"][field] + F["ann1"][field].reindex(F["cur"].index) - F["same1"][field].reindex(F["cur"].index)
    idx = F["cur"].index
    return F["same1"][field].reindex(idx) + F["ann2"][field].reindex(idx) - F["same2"][field].reindex(idx)


def kf_check(code: str, y: int, q: int) -> dict:
    """新浪财务摘要：扣非净利润（今年累计同比、TTM、占归母比例）"""
    import akshare as ak
    df = ak.stock_financial_abstract(symbol=code)
    ind = df[col(df, "指标")].astype(str)

    def row(key):
        r = df[ind.str.contains(key)]
        return r.iloc[0] if len(r) else None

    kf, gm = row("扣非净利润"), row("归母净利润")
    if kf is None:
        return {}

    def v(r, p):
        try:
            x = float(r[p])
            return x if math.isfinite(x) else None
        except Exception:  # noqa: BLE001
            return None

    cur, same = pdate(y, q), pdate(y - 1, q)
    out = {}
    a, b = v(kf, cur), v(kf, same)
    if a is not None and b:
        out["kf_g_ytd"] = a / abs(b) - 1 if b > 0 else None
    if q != 4:
        a1, s1 = v(kf, pdate(y - 1, 4)), v(kf, same)
        a2, s2 = v(kf, pdate(y - 2, 4)), v(kf, pdate(y - 2, q))
        if None not in (a, a1, s1, a2, s2):
            t0, t1 = a + a1 - s1, s1 + a2 - s2
            out["kf_ttm"] = t0
            out["kf_g_ttm"] = t0 / t1 - 1 if t1 > 0 else None
    if gm is not None:
        g = v(gm, cur)
        if g and a is not None and g > 0:
            out["kf_ratio"] = a / g
    return out


def price_moves(code: str) -> dict:
    try:
        h = data.get_hist(code, 400)
        c = h["close"].to_numpy(float)
        out = {}
        for n in (20, 60, 120):
            if len(c) > n:
                out[f"chg{n}"] = c[-1] / c[-1 - n] - 1
        if len(c) >= 200:
            out["from_high250"] = c[-1] / c[-250:].max() - 1
        return out
    except Exception as e:  # noqa: BLE001
        print(f"{code} 历史行情失败：{str(e)[:80]}")
        return {}


def rank(s: pd.Series, asc: bool = True) -> pd.Series:
    return s.rank(pct=True, ascending=asc).fillna(0.5)


def screen(today: dt.date) -> dict:
    F, (y, q) = load_fin(today)
    cur = F["cur"]
    # 用财报代码表喂给腾讯行情源（东方财富行情接口在海外常被限流）
    data.DATA_DIR.mkdir(exist_ok=True)
    pd.DataFrame({"code": cur.index}).to_csv(data.DATA_DIR / "codes.csv", index=False)
    os.environ.setdefault("SPOT_SOURCE", "tencent")
    spot = data.get_spot().set_index("代码")

    df = cur.copy()
    df["price"] = spot["最新价"].reindex(df.index)
    df["cap"] = spot["总市值"].reindex(df.index)
    df["spot_name"] = spot["名称"].reindex(df.index)
    df["np_ttm"] = ttm(F, "np", 0)
    df["np_ttm1"] = ttm(F, "np", 1)
    df["rev_ttm"] = ttm(F, "rev", 0)
    df["rev_ttm1"] = ttm(F, "rev", 1)
    df["np_g_ttm"] = np.where(df["np_ttm1"] > 0, df["np_ttm"] / df["np_ttm1"] - 1, np.nan)
    df["rev_g_ttm"] = np.where(df["rev_ttm1"] > 0, df["rev_ttm"] / df["rev_ttm1"] - 1, np.nan)
    df["pe"] = df["cap"] / df["np_ttm"]
    df["roe_ann"] = df["roe"] * 4 / q
    df["peg"] = df["pe"] / (df["np_g_ttm"].clip(upper=G_CAP) * 100)
    ann_g = F["ann1"]["np_g"].reindex(df.index) if "ann1" in F else df["np_g"]
    df["np_g_last_year"] = ann_g
    df["ps"] = df["cap"] / df["rev_ttm"]

    nm = df["spot_name"].fillna(df["name"]).astype(str)
    base = (~df.index.str.startswith(("8", "4", "92"))) & ~nm.str.contains("ST|退") & df["price"].notna()
    conds = {
        "市值≥50亿": df["cap"] >= MIN_CAP,
        "TTM盈利": df["np_ttm"] > 0,
        f"PE(TTM)≤{MAX_PE}": df["pe"].between(0, MAX_PE),
        "TTM营收增速≥10%": df["rev_g_ttm"] >= MIN_REV_G,
        "TTM净利增速≥15%": df["np_g_ttm"] >= MIN_NP_G,
        "今年累计净利增速≥10%": df["np_g"] >= MIN_NP_G_YTD,
        "年化ROE≥8%": df["roe_ann"] >= MIN_ROE,
        "经营现金流为正": df["ocf_ps"] > 0,
        f"PEG≤{MAX_PEG}": df["peg"] <= MAX_PEG,
    }
    mask = base.copy()
    funnel = [f"基础池（剔除ST/北交所/停牌）{int(base.sum())}"]
    for k, c in conds.items():
        mask &= c.fillna(False)
        funnel.append(f"{k} → {int(mask.sum())}")
    print("\n".join(funnel))
    pool = df[mask].copy()
    if pool.empty:
        raise RuntimeError("过滤后没有股票，请检查数据")

    ind_pe = df[base & (df["np_ttm"] > 0) & df["pe"].between(0, 200)].groupby("industry")["pe"].median()
    pool["ind_pe"] = pool["industry"].map(ind_pe)
    pool["pe_vs_ind"] = pool["pe"] / pool["ind_pe"]
    ocf_q = (pool["ocf_ps"] / pool["eps"].where(pool["eps"] > 0)).clip(-1, 3)
    growth = (0.4 * rank(pool["np_g_ttm"].clip(upper=G_CAP)) + 0.3 * rank(pool["rev_g_ttm"].clip(upper=G_CAP))
              + 0.3 * rank(pool["np_g"].clip(upper=G_CAP)))
    quality = 0.5 * rank(pool["roe_ann"]) + 0.2 * rank(pool["gm"]) + 0.3 * rank(ocf_q)
    value = 0.6 * rank(pool["peg"], asc=False) + 0.4 * rank(pool["pe_vs_ind"], asc=False)
    pool["score"] = 100 * (0.40 * growth + 0.25 * quality + 0.35 * value)
    pool = pool.sort_values("score", ascending=False)

    deep = pool.head(DEEP_N).copy()
    for code in deep.index:
        try:
            for k, v in kf_check(code, y, q).items():
                deep.loc[code, k] = v
        except Exception as e:  # noqa: BLE001
            print(f"{code} 扣非数据失败：{str(e)[:80]}")
        time.sleep(0.3)
    for k in ("kf_g_ytd", "kf_g_ttm", "kf_ratio"):
        if k not in deep.columns:
            deep[k] = np.nan
    # 扣非核查：利润主要靠一次性收益、或扣非在下滑的剔除；查不到的保留但标注
    bad = (deep["kf_ratio"] < 0.6) | (deep["kf_g_ttm"] < 0.05) | (deep["kf_g_ytd"] < 0)
    dropped = deep[bad.fillna(False)]
    print("扣非核查剔除：", "、".join(f"{r['name']}" for _, r in dropped.iterrows()) or "无")
    deep = deep[~bad.fillna(False)].head(OUT_N)

    rows = []
    for code, r in deep.iterrows():
        mv = price_moves(code)
        rows.append({
            "code": code, "name": str(r["spot_name"] if isinstance(r["spot_name"], str) else r["name"]).replace(" ", ""),
            "industry": r["industry"], "price": r2(r["price"]), "cap_yi": r2(r["cap"] / 1e8),
            "pe_ttm": r2(r["pe"]), "peg": r2(r["peg"]), "ind_pe": r2(r["ind_pe"]), "ps": r2(r["ps"]),
            "rev_ttm_yi": r2(r["rev_ttm"] / 1e8), "np_ttm_yi": r2(r["np_ttm"] / 1e8),
            "rev_g_ttm": r3(r["rev_g_ttm"]), "np_g_ttm": r3(r["np_g_ttm"]),
            "rev_g_ytd": r3(r["rev_g"]), "np_g_ytd": r3(r["np_g"]), "np_g_last_year": r3(r["np_g_last_year"]),
            "kf_g_ytd": r3(r.get("kf_g_ytd")), "kf_g_ttm": r3(r.get("kf_g_ttm")), "kf_ratio": r3(r.get("kf_ratio")),
            "roe_ann": r3(r["roe_ann"]), "gross_margin": r3(r["gm"]), "ocf_ps": r2(r["ocf_ps"]), "eps_ytd": r2(r["eps"]),
            "score": r2(r["score"]), **{k: r3(v) for k, v in mv.items()},
        })
        time.sleep(0.2)
    return {"date": today.isoformat(), "period": pdate(y, q), "funnel": funnel, "pool_size": int(len(pool)),
            "candidates": rows, "tracking": tracking(spot)}


def r2(x):
    try:
        x = float(x)
        return round(x, 2) if math.isfinite(x) else None
    except Exception:  # noqa: BLE001
        return None


def r3(x):
    try:
        x = float(x)
        return round(x, 4) if math.isfinite(x) else None
    except Exception:  # noqa: BLE001
        return None


def tracking(spot: pd.DataFrame) -> list[dict]:
    """往期推荐至今的表现（最近 6 期），对比沪深300"""
    if not HISTORY.exists():
        return []
    h = pd.read_csv(HISTORY, dtype={"code": str})
    if h.empty:
        return []
    try:
        idx = data.get_index("sh000300").set_index("date")["close"]
    except Exception as e:  # noqa: BLE001
        print("沪深300 获取失败：", e); idx = None
    out = []
    for d, g in sorted(h.groupby("date"), reverse=True)[:6]:
        now = spot["最新价"].reindex(g["code"]).to_numpy(float)
        ret = now / g["price"].to_numpy(float) - 1
        bench = None
        if idx is not None:
            dd = pd.to_datetime(d).date()
            base = idx[idx.index <= dd]
            if len(base):
                bench = float(idx.iloc[-1] / base.iloc[-1] - 1)
        items = [{"code": c, "name": n, "ret": r3(x)} for c, n, x in zip(g["code"], g["name"], ret)]
        valid = [x for x in ret if math.isfinite(x)]
        out.append({"date": d, "avg": r3(np.mean(valid)) if valid else None,
                    "win": r3(np.mean([x > 0 for x in valid])) if valid else None,
                    "hs300": r3(bench), "items": items})
    return out


def auto_pick(c: dict) -> dict:
    """兜底：按分数选，每行业最多 2 只，规则生成理由"""
    picks, per = [], {}
    for x in c["candidates"]:
        if per.get(x["industry"], 0) >= MAX_PER_IND:
            continue
        per[x["industry"]] = per.get(x["industry"], 0) + 1
        reasons = [f"近四季度营收增长 {x['rev_g_ttm']:.0%}、净利润增长 {x['np_g_ttm']:.0%}"]
        if x.get("kf_g_ttm") is not None:
            reasons.append(f"扣非净利润增长 {x['kf_g_ttm']:.0%}，利润主要来自主业")
        reasons.append(f"PE {x['pe_ttm']:.0f} 倍、PEG {x['peg']:.2f}，行业 PE 中位数 {x['ind_pe']:.0f} 倍")
        risks = []
        if (x.get("chg60") or 0) > 0.4:
            risks.append(f"近 60 日已涨 {x['chg60']:.0%}，注意追高")
        picks.append({"code": x["code"], "name": x["name"], "one_liner": f"{x['industry']}，成长与估值匹配度高",
                      "reasons": reasons, "risks": risks})
        if len(picks) >= PICK_N:
            break
    return {"date": c["date"], "source": "auto", "summary": "本周由规则自动选出（Claude 未按时完成挑选）。", "picks": picks}


def main():
    mode = os.getenv("MODE", "prepare")
    today = data.today_cn()
    OUT.mkdir(parents=True, exist_ok=True)
    CAND_DIR.mkdir(exist_ok=True)
    if mode == "auto" and os.getenv("FORCE_RUN") != "1" and SENT.exists():
        last = dt.date.fromisoformat(SENT.read_text().strip())
        if (today - last).days < 6:
            print(f"本周已推送（{last}），兜底跳过"); return
    c = screen(today)
    txt = json.dumps(c, ensure_ascii=False, indent=1)
    (CAND_DIR / f"{today.isoformat()}.json").write_text(txt)
    (CAND_DIR / "latest.json").write_text(txt)
    print(f"候选 {len(c['candidates'])} 只（过滤后池子 {c['pool_size']} 只），报告期 {c['period']}")
    for x in c["candidates"]:
        print(f"{x['code']} {x['name']} {x['industry']} PE{x['pe_ttm']} PEG{x['peg']} 营收{x['rev_g_ttm']} 净利{x['np_g_ttm']} "
              f"扣非{x.get('kf_g_ttm')} ROE{x['roe_ann']} 60日{x.get('chg60')} 分{x['score']}")
    if mode == "auto":
        PICK_DIR.mkdir(exist_ok=True)
        p = auto_pick(c)
        (PICK_DIR / f"{today.isoformat()}.json").write_text(json.dumps(p, ensure_ascii=False, indent=1))
        import growth_send
        growth_send.send(PICK_DIR / f"{today.isoformat()}.json")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        if os.getenv("FEISHU_WEBHOOK") and os.getenv("MODE") == "auto" and os.getenv("DRY_RUN") != "1":
            from main import send_feishu
            send_feishu({"msg_type": "text", "content": {"text": "每周成长股精选运行失败，请查看 GitHub Actions 日志。"}})
        sys.exit(1)
