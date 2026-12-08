"""Server-rendered operations dashboard: no build step, no JavaScript framework."""
from __future__ import annotations

import html
import sqlite3
import time

CSS = """body{font:15px/1.5 Inter,system-ui,sans-serif;margin:0;color:#141b29;background:#fff}
header{background:#1f3864;color:#fff;padding:18px 28px;border-bottom:4px solid #c9a227}
header h1{margin:0;font-size:22px}header p{margin:2px 0 0;color:#cfdbec;font-size:13px}
main{padding:22px 28px;max-width:1200px}.kpis{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px}
.k{border:1px solid #d6dee8;border-top:4px solid #1f3864;border-radius:10px;padding:12px 14px}.k b{display:block;font-size:24px}
.k span{color:#566479;font-size:12px;text-transform:uppercase;letter-spacing:.04em}h2{font-size:17px;margin:26px 0 8px;color:#1f3864}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #e5eaf1}
th{color:#566479;font-weight:600}.bar{height:10px;background:#c9a227;border-radius:5px}.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.s-completed{color:#2f5e3a;font-weight:600}.s-failed,.s-rejected{color:#9b2c2c;font-weight:600}.s-denied,.s-cancelled{color:#8c6d12;font-weight:600}"""


def render(m: dict, con: sqlite3.Connection) -> str:
    e = html.escape
    k = [("Runs", m["runs"]), ("Completion rate", f"{(m['completion_rate'] or 0) * 100:.1f}%"), ("p50 run time", f"{m['p50_s']}s"),
         ("p95 run time", f"{m['p95_s']}s"), ("Cost / completed run", f"${m['cost_per_completed_usd'] or 0:.3f}"),
         ("Duplicate CRM deliveries", m["duplicate_crm_deliveries"]), ("Dead letters", m["dead_letters"])]
    mx = max(m["failure_causes"].values(), default=1)
    causes = "".join(f"<tr><td class=mono>{e(c)}</td><td>{n}</td><td style='width:50%'><div class=bar style='width:{100 * n / mx:.0f}%'></div></td></tr>" for c, n in m["failure_causes"].items()) or "<tr><td colspan=3>No failures</td></tr>"
    tools = "".join(f"<tr><td class=mono>{e(t['tool_name'])}</td><td>{t['calls']}</td><td>{t['errors']}</td><td>{(t['avg_ms'] or 0):.1f} ms</td></tr>" for t in m["tools"])
    recent = con.execute("SELECT run_id, workflow_id, state, cost_usd, failure_cause, created_at FROM workflow_runs ORDER BY created_at DESC LIMIT 25").fetchall()
    rows = "".join(f"<tr><td class=mono>{e(r['run_id'])}</td><td>{e(r['workflow_id'])}</td><td class=s-{e(r['state'])}>{e(r['state'])}</td><td>${r['cost_usd']:.3f}</td><td class=mono>{e(r['failure_cause'] or '')}</td><td>{time.strftime('%Y-%m-%d %H:%M', time.localtime(r['created_at']))}</td></tr>" for r in recent)
    audit = con.execute("SELECT run_id, actor, action, detail FROM audit_log WHERE action LIKE 'approval:%' OR action='export_committed' OR action LIKE 'compensated' ORDER BY seq DESC LIMIT 15").fetchall()
    arows = "".join(f"<tr><td class=mono>{e(a['run_id'] or '')}</td><td>{e(a['actor'])}</td><td>{e(a['action'])}</td><td class=mono>{e((a['detail'] or '')[:110])}</td></tr>" for a in audit)
    return f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>ATLAS operations</title><style>{CSS}</style></head>
<body><header><h1>ATLAS operations</h1><p>Durable, approval-gated workflow runs. Every number below is read from the run tables.</p></header><main>
<div class=kpis>{''.join(f'<div class=k><span>{a}</span><b>{b}</b></div>' for a, b in k)}</div>
<h2>Failure causes</h2><table><tr><th>cause</th><th>runs</th><th></th></tr>{causes}</table>
<h2>Tools</h2><table><tr><th>tool</th><th>calls</th><th>errors</th><th>avg latency</th></tr>{tools}</table>
<h2>Recent runs</h2><table><tr><th>run</th><th>workflow</th><th>state</th><th>cost</th><th>cause</th><th>created</th></tr>{rows}</table>
<h2>Approvals and side effects</h2><table><tr><th>run</th><th>actor</th><th>action</th><th>detail</th></tr>{arows}</table>
</main></body></html>"""
