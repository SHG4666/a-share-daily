"""
把每周成长股精选推送到飞书。

用法：python growth_send.py data/growth/picks/2026-12-06.json
picks 文件由 Claude（或 growth.py 兜底）写入，只含挑选结果和理由；
具体财务数字统一从同一天的 candidates 文件读取，避免手写出错。
"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

import card
from growth import CAND_DIR, HISTORY, SENT


def pct(x, nd=0):
    return "-" if x is None else f"{x * 100:.{nd}f}%"


def build(p: dict, c: dict) -> dict:
    day = dt.date.fromisoformat(p["date"])
    by = {x["code"]: x for x in c["candidates"]}
    els = [card.md(
        f"**筛选口径**　报告期 {c['period'][:4]}年{['一季报', '半年报', '三季报', '年报'][int(c['period'][4:6]) // 3 - 1]}｜"
        f"近四季度营收增长≥10%、净利润增长≥15%、年化ROE≥8%、经营现金流为正、PE≤50、PEG≤1.5，"
        f"并核查扣非净利润。全市场符合条件 **{c['pool_size']}** 只，从中精选 {len(p['picks'])} 只。")]
    if p.get("summary"):
        els.append(card.md(f"**本周看法**\n{p['summary']}"))
    els.append(card.HR)
    lines = []
    for i, s in enumerate(p["picks"], 1):
        x = by.get(s["code"], {})
        head = f"**{i}. {card.link(s.get('name') or x.get('name', s['code']), s['code'])}** {s['code']}"
        if x:
            head += f"｜{x['industry']}　{x['price']:.2f} 元　市值 {x['cap_yi']:.0f} 亿"
            kf = f"　扣非 {pct(x['kf_g_ttm'])}" if x.get("kf_g_ttm") is not None else ""
            body = (f"📊 PE {x['pe_ttm']:.1f}（行业中位 {x['ind_pe']:.0f}）　PEG **{x['peg']:.2f}**\n"
                    f"📈 近四季度 营收 {pct(x['rev_g_ttm'])}　净利 {pct(x['np_g_ttm'])}{kf}　ROE {pct(x['roe_ann'])}　毛利率 {pct(x['gross_margin'])}")
            if x.get("chg60") is not None:
                body += f"\n📉 近60日 {card.pct_s(x['chg60'], 0)}" + (
                    f"　距一年高点 {card.pct_s(x['from_high250'], 0)}" if x.get("from_high250") is not None else "")
        else:
            body = ""
        t = head + "\n" + (f"{s['one_liner']}\n" if s.get("one_liner") else "") + body
        if s.get("reasons"):
            t += "\n💡 " + "；".join(s["reasons"])
        if s.get("risks"):
            t += "\n⚠️ " + "；".join(s["risks"])
        lines.append(t)
    els.append(card.md("**🎯 本周精选**\n\n" + "\n\n".join(lines)))

    tr = c.get("tracking") or []
    if tr:
        rows = []
        for t in tr:
            best = sorted([i for i in t["items"] if i["ret"] is not None], key=lambda i: -i["ret"])[:3]
            rows.append(f"**{t['date']}** 推荐 {len(t['items'])} 只　平均 {card.pct_s(t['avg'])}"
                        + (f"　沪深300 {card.pct_s(t['hs300'])}" if t.get("hs300") is not None else "")
                        + f"　上涨占比 {pct(t['win'])}\n领涨：" + "、".join(f"{i['name']} {card.pct_s(i['ret'], 0)}" for i in best))
        els += [card.HR, card.md("**📌 往期推荐至今表现**（按推荐当时收盘价计算）\n" + "\n".join(rows))]

    src = "Claude 挑选并撰写理由" if p.get("source") != "auto" else "规则自动挑选"
    els.append({"tag": "note", "elements": [{"tag": "plain_text", "content":
               f"{src}；数据来自东方财富业绩报表、新浪财务摘要、腾讯行情。成长股适合中长期跟踪，"
               "注意分批买入、控制仓位。仅供研究参考，不构成投资建议。"}]})
    return {"msg_type": "interactive", "card": {
        "config": {"wide_screen_mode": True},
        "header": {"template": "blue", "title": {"tag": "plain_text", "content": f"📈 每周成长股精选 · {day:%m月%d日}"}},
        "elements": els}}


def send(path: Path):
    p = json.loads(path.read_text(encoding="utf-8"))
    cf = CAND_DIR / f"{p['date']}.json"
    c = json.loads((cf if cf.exists() else CAND_DIR / "latest.json").read_text(encoding="utf-8"))
    payload = build(p, c)
    if os.getenv("DRY_RUN") == "1" or not os.getenv("FEISHU_WEBHOOK"):
        print(json.dumps(payload, ensure_ascii=False, indent=1)); return
    from main import send_feishu
    send_feishu(payload)
    by = {x["code"]: x for x in c["candidates"]}
    rows = pd.DataFrame([{"date": p["date"], "code": s["code"], "name": s.get("name") or by.get(s["code"], {}).get("name"),
                          "price": by.get(s["code"], {}).get("price")} for s in p["picks"]])
    rows = rows[rows["price"].notna()]
    old = pd.read_csv(HISTORY, dtype={"code": str}) if HISTORY.exists() else pd.DataFrame()
    pd.concat([old[old["date"] != p["date"]] if len(old) else old, rows]).to_csv(HISTORY, index=False)
    SENT.write_text(p["date"])
    print(f"已推送 {path}，{len(p['picks'])} 只")


if __name__ == "__main__":
    files = [Path(a) for a in sys.argv[1:] if a.endswith(".json") and Path(a).exists()]
    if not files:
        print("没有要发送的文件"); sys.exit(0)
    for f in files:
        send(f)
