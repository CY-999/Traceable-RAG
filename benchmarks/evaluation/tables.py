"""Generate human-readable quantitative appendix without recomputing inference."""
from .common import PUBLISHED, ROOT, load

S = load(PUBLISHED / "summary.json")
names = {"iterative": "Iterative RAG", "original": "Original A-RAG",
         "compact": "Compact", "plan": "Compact + Plan"}
out = ["# Held-Out Benchmark Statistics", "",
       "每个问题在四种方法下共享同一候选段落池。答案与支持段落指标取题级均值。召回、暴露与全文读取列分别给出各状态覆盖的金标支持段落比例，再按题取均值。资源表中的费用以人民币计，标准价列按同一高峰费率折算。", ""]
def table(head,rows):
    out.extend(["| "+" | ".join(head)+" |","|"+"---|"*len(head)])
    out.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    out.append("")
pct=lambda x:f"{100*x:.1f}"
for label,arms in [("Overall Results",S["main"]),*[(h+"-Hop Questions",v) for h,v in S["by_hop"].items()]]:
    out.extend(["## "+label,""])
    table(["方法","题数","EM 命中","EM %","答案 F1 %","支持 F1 %","召回 %","暴露 %","全文 %","UNKNOWN","执行失败"],[
        [names[a],r["n"],int(r["totals"]["em"]),*[pct(r["mean"][k]) for k in ["em","f1","support","recall","exposure","full"]],
         r["totals"]["unknown"],r["totals"]["failed"]] for a,r in arms.items()])
    table(["方法","模型请求数/题","关键词/语义/全文 总次数","输入/输出/总 Token","命中/未命中输入",
           "秒/题 均值/中位/P90","费用/高峰标准价 ¥","重复搜索/无新段搜索"],[
        [names[a],f"{r['mean']['calls']:.2f}"," / ".join(str(r["totals"][k]) for k in ("keyword_search","semantic_search","read_chunk")),
         " / ".join(str(r["totals"][k]) for k in ("input","output","tokens")),
         " / ".join(str(r["totals"][k]) for k in ("hit","miss")),
         " / ".join(f"{v:.2f}" for v in [r["mean"]["seconds"],r["median_seconds"],r["p90_seconds"]]),
         " / ".join(f"{r['totals'][k]:.5f}" for k in ["cost","peak"]),
         f"{r['totals']['duplicates']} / {r['totals']['no_new']}"] for a,r in arms.items()])
out.extend(["## Paired Comparisons","","差值与区间单位为百分点。胜、平、负按每题指标严格大于、等于和小于对照计数。",""])
for p,v in S["paired"].items():
    method, baseline = p.split("-")
    out.extend([f"### {names[method]} vs. {names[baseline]}", ""])
    table(["指标","差值","相对变化 %","分层配对 95% 区间","胜/平/负"],[
        [k,pct(m["delta"]),pct(m["relative"]) if m["relative"] is not None else "—",
         " 至 ".join(pct(x) for x in m["ci95"]),f"{m['higher']} / {m['equal']} / {m['lower']}"]
        for k,m in v["metrics"].items() if k in ["em","f1","support","recall","exposure","full"]])
out.extend(["## Repeat Runs","","同一批 12 题，各跳 4 题。",""])
table(["方法","首次/重复运行 EM 命中","首次/重复运行 F1 %","短答变化","EM 增/减","首次/重复运行 ¥","首次/重复运行秒每题"],
      [[names[a],f"{v['main']['totals']['em']:.0f} / {v['rerun']['totals']['em']:.0f}",
        " / ".join(pct(v[k]["mean"]["f1"]) for k in ("main","rerun")),v["paired"]["answer_changes"],
        " / ".join(str(v["paired"]["metrics"]["em"][k]) for k in ("higher","lower")),
        " / ".join(f"{v[k]['totals']['cost']:.5f}" for k in ("main","rerun")),
        " / ".join(f"{v[k]['mean']['seconds']:.2f}" for k in ("main","rerun"))] for a,v in S["repeat"].items()])
(ROOT / "docs/statistical-tables.md").write_text("\n".join(out).rstrip()+"\n", encoding="utf-8", newline="\n")
