"""Generate human-readable quantitative appendix without recomputing inference."""
import json
from pathlib import Path
D=Path("phase5/results")
S=json.loads((D/"summary.json").read_text())
out=["# 正式留出集结果表",""]
def table(head,rows):
    out.extend(["| "+" | ".join(head)+" |","|"+"---|"*len(head)])
    out.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    out.append("")
pct=lambda x:f"{100*x:.1f}"
for label,arms in [("全部",S["main"]),*[(h+" 跳",v) for h,v in S["by_hop"].items()]]:
    out.extend(["## "+label,""])
    table(["方法","题数","EM 命中","EM %","答案 F1 %","支持 F1 %","召回 %","暴露 %","全文 %","拒答","执行失败"],[
        [a,r["n"],int(r["totals"]["em"]),*[pct(r["mean"][k]) for k in ["em","f1","support","recall","exposure","full"]],
         r["totals"]["unknown"],r["totals"]["failed"]] for a,r in arms.items()])
    table(["方法","模型/题","关键词/语义/全文 总次数","输入/输出/总 Token","命中/未命中输入",
           "秒/题 均值/中位/P90","费用/高峰标准价 ¥","重复搜索/无新段搜索"],[
        [a,f"{r['mean']['calls']:.2f}"," / ".join(str(r["totals"][k]) for k in ("keyword_search","semantic_search","read_chunk")),
         " / ".join(str(r["totals"][k]) for k in ("input","output","tokens")),
         " / ".join(str(r["totals"][k]) for k in ("hit","miss")),
         " / ".join(f"{v:.2f}" for v in [r["mean"]["seconds"],r["median_seconds"],r["p90_seconds"]]),
         " / ".join(f"{r['totals'][k]:.5f}" for k in ["cost","peak"]),
         f"{r['totals']['duplicates']} / {r['totals']['no_new']}"] for a,r in arms.items()])
out.extend(["## 配对分析","","差值与区间单位为百分点。胜、平、负按每题指标严格大于、等于和小于对照计数。",""])
for p,v in S["paired"].items():
    out.extend(["### "+p,""])
    table(["指标","差值","相对变化 %","分层配对 95% 区间","胜/平/负"],[
        [k,pct(m["delta"]),pct(m["relative"]) if m["relative"] is not None else "—",
         " 至 ".join(pct(x) for x in m["ci95"]),f"{m['higher']} / {m['equal']} / {m['lower']}"]
        for k,m in v["metrics"].items() if k in ["em","f1","support","recall","exposure","full"]])
out.extend(["## 复跑","","同一批 12 题，各跳 4 题。",""])
table(["方法","首次/复跑 EM 命中","首次/复跑 F1 %","短答变化","EM 增/减","首次/复跑 ¥","首次/复跑秒每题"],
      [[a,f"{v['main']['totals']['em']:.0f} / {v['rerun']['totals']['em']:.0f}",
        " / ".join(pct(v[k]["mean"]["f1"]) for k in ("main","rerun")),v["paired"]["answer_changes"],
        " / ".join(str(v["paired"]["metrics"]["em"][k]) for k in ("higher","lower")),
        " / ".join(f"{v[k]['totals']['cost']:.5f}" for k in ("main","rerun")),
        " / ".join(f"{v[k]['mean']['seconds']:.2f}" for k in ("main","rerun"))] for a,v in S["repeat"].items()])
(D.parent/"TABLES.md").write_text("\n".join(out)+"\n")
