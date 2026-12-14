"""XSS-hardened hotlinked HTML dashboard and CSV/JSON evidence bundle exporter."""

from __future__ import annotations

import csv
from pathlib import Path
import json
import secrets
from typing import Any

from gore_demo.config import safe_export_path, validate_run_id


def _safe_json_for_script(payload: Any) -> str:
    """Serialize JSON safely for embedding inside a <script type='application/json'> tag."""
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_dashboard_html(
    summary: dict[str, Any],
    evidence_rows: list[dict[str, Any]],
) -> tuple[str, str]:
    """Render a self-contained HTML dashboard with nonce CSP and zero innerHTML usage."""
    nonce = secrets.token_urlsafe(16)
    payload_json = _safe_json_for_script({
        "summary": summary,
        "evidence": evidence_rows,
    })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; img-src 'none'; connect-src 'none'; base-uri 'none'; form-action 'none';" />
  <title>W. L. Gore Patent Funnel Evidence Dashboard</title>
  <style nonce="{nonce}">
    :root {{
      --bg: #f8f9fa; --card: #ffffff; --text: #202124; --muted: #5f6368;
      --border: #dadce0; --accent: #174ea6; --ok: #137333; --warn: #b06000; --err: #c5221f;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
    h1, h2, h3 {{ margin: 0 0 12px 0; }}
    .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 20px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
    .kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: var(--accent); }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center; }}
    input, select {{ padding: 7px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 13px; background: #fff; }}
    table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); font-size: 13px; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
    th {{ background: #eef3fd; color: #174ea6; position: sticky; top: 0; }}
    .badge {{ display: inline-block; padding: 2px 7px; border-radius: 12px; font-size: 11px; font-weight: 600; }}
    .b-ok {{ background: #e6f4ea; color: var(--ok); }}
    .b-warn {{ background: #fef7e0; color: var(--warn); }}
    .b-err {{ background: #fce8e6; color: var(--err); }}
    .b-info {{ background: #e8f0fe; color: var(--accent); }}
    .section {{ margin-top: 24px; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; }}
    .snippet {{ font-size: 12px; color: #3c4043; margin-top: 4px; }}
    a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
    a:hover {{ text-decoration: underline; }}
    ul {{ margin: 6px 0 0 18px; padding: 0; }}
    li {{ margin-bottom: 4px; }}
  </style>
</head>
<body>
  <h1 id="page-title">W. L. Gore Patent Prior-Art Funnel</h1>
  <div id="page-sub" class="sub"></div>
  <div id="kpi-grid" class="grid"></div>

  <div class="section card">
    <h2>Stage 5 Executive Synthesis (Gemini 4 Carbon)</h2>
    <div id="synth-body"></div>
  </div>

  <div class="section">
    <h2>Filterable Evidence Table</h2>
    <div class="controls">
      <input id="f-search" type="text" placeholder="Filter patent #, title, assignee, snippet..." />
      <select id="f-stage">
        <option value="ALL">All Stages</option>
        <option value="6">Verified (Stage 4-6)</option>
        <option value="3">Stage 3 Only</option>
      </select>
      <select id="f-verdict">
        <option value="ALL">All Verdicts</option>
        <option value="relevant">Relevant</option>
        <option value="background">Background</option>
        <option value="off_topic">Off-Topic</option>
      </select>
      <select id="f-verify">
        <option value="ALL">All Verification</option>
        <option value="VERIFIED">VERIFIED</option>
        <option value="QUOTE_MISMATCH">QUOTE_MISMATCH</option>
        <option value="METADATA_MISMATCH">METADATA_MISMATCH</option>
      </select>
      <label><input id="f-seeds" type="checkbox" /> Seeds Only</label>
      <label><input id="f-audit" type="checkbox" /> Reject Audit Only</label>
      <span id="row-count" class="sub"></span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Patent</th>
          <th>Title &amp; Assignees</th>
          <th>Year / Stage</th>
          <th>Scores (Lex / Sem / RRF)</th>
          <th>Verdicts &amp; Verification</th>
          <th>Pinpoints &amp; Snippets</th>
        </tr>
      </thead>
      <tbody id="evidence-tbody"></tbody>
    </table>
  </div>

  <div class="section">
    <h2>Turn-by-Turn Execution Audit Log</h2>
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Stage / Step</th>
          <th>Engine &amp; Model</th>
          <th>Docs In &rarr; Out</th>
          <th>BQ Bytes / Tokens</th>
          <th>Cost (USD) / Time</th>
        </tr>
      </thead>
      <tbody id="audit-tbody"></tbody>
    </table>
  </div>

  <script id="dashboard-data" type="application/json">{payload_json}</script>
  <script nonce="{nonce}">
    (function () {{
      "use strict";
      const data = JSON.parse(document.getElementById("dashboard-data").textContent);
      const summary = data.summary || {{}};
      const rows = data.evidence || [];

      function el(tag, className, text) {{
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
      }}

      function safePatentUrl(url, pub) {{
        const fallback = "https://patents.google.com/patent/" + String(pub || "").replace(/-/g, "") + "/en";
        if (typeof url === "string" && url.startsWith("https://patents.google.com/")) {{
          return url;
        }}
        return fallback;
      }}

      function badgeClass(val) {{
        const v = String(val || "").toUpperCase();
        if (v === "VERIFIED" || v === "RELEVANT") return "badge b-ok";
        if (v === "QUOTE_MISMATCH" || v === "METADATA_MISMATCH" || v === "NOT_FOUND") return "badge b-err";
        if (v === "BACKGROUND") return "badge b-warn";
        return "badge b-info";
      }}

      document.getElementById("page-sub").textContent =
        "Run " + (summary.run_id || "") + " | Brief: " + (summary.brief_name || "") +
        " | Status: " + (summary.status || "") + " | Repeatability SHA: " +
        String((summary.recall_summary && summary.recall_summary.repeatability && summary.recall_summary.repeatability.stage2_sha256) || "").slice(0, 12);

      const sc = summary.stage_counts || {{}};
      const mr = summary.miss_rate_summary || {{}};
      const hasS25 = sc.stage2_5_ai_rank !== undefined && sc.stage2_5_ai_rank !== null;
      const funnelLabel = hasS25 ? "Stage 1 -> 2 -> 2.5 -> 3 -> 4" : "Stage 1 -> 2 -> 3 -> 4";
      const funnelVal = hasS25
        ? (sc.stage1_retrieve || 0) + " -> " + (sc.stage2_rank_filter || 0) + " -> " + sc.stage2_5_ai_rank + " -> " + (sc.stage3_screen || 0) + " -> " + (sc.stage4_extract || 0)
        : (sc.stage1_retrieve || 0) + " -> " + (sc.stage2_rank_filter || 0) + " -> " + (sc.stage3_screen || 0) + " -> " + (sc.stage4_extract || 0);
      const kpis = [
        [funnelLabel, funnelVal],
        ["Verified Citations", String(sc.stage6_verified || 0)],
        ["Actual Cost (USD)", "$" + Number(summary.actual_cost_usd || 0).toFixed(2)],
        ["Elapsed Time", (Number(summary.total_elapsed_ms || 0) / 1000).toFixed(1) + "s"],
        ["Stage 4 Precision", ((Number(mr.stage4_precision_on_concept || 0)) * 100).toFixed(1) + "%"],
        ["Stage 3 Miss Rate", ((Number(mr.miss_rate || 0)) * 100).toFixed(1) + "% (" + (mr.reclassified_relevant || 0) + "/" + (mr.rejects_audited || 0) + ")"]
      ];
      const grid = document.getElementById("kpi-grid");
      kpis.forEach(function (pair) {{
        const c = el("div", "card");
        c.appendChild(el("div", "kpi-label", pair[0]));
        c.appendChild(el("div", "kpi-val", pair[1]));
        grid.appendChild(c);
      }});

      const synth = summary.synthesis || {{}};
      const sb = document.getElementById("synth-body");
      sb.appendChild(el("p", "", synth.executive_summary || "No synthesis available."));
      [["Themes", synth.themes], ["Uncovered Elements / Whitespace", synth.uncovered_elements], ["Suggested Query Variants", synth.query_variants]].forEach(function (sec) {{
        if (Array.isArray(sec[1]) && sec[1].length) {{
          sb.appendChild(el("h3", "", sec[0]));
          const ul = el("ul");
          sec[1].forEach(function (item) {{ ul.appendChild(el("li", "", item)); }});
          sb.appendChild(ul);
        }}
      }});

      const audTbody = document.getElementById("audit-tbody");
      (summary.audit_steps || []).forEach(function (step) {{
        const tr = el("tr");
        tr.appendChild(el("td", "mono", step.seq_num));
        tr.appendChild(el("td", "", step.stage + " / " + step.step_name));
        tr.appendChild(el("td", "", step.engine + (step.model_name ? " (" + step.model_name + ")" : "")));
        tr.appendChild(el("td", "mono", (step.docs_in || 0) + " -> " + (step.docs_out || 0)));
        tr.appendChild(el("td", "mono", ((step.bq_bytes_billed || 0) / (1024 * 1024)).toFixed(1) + " MiB / " + (step.prompt_tokens || 0) + " in, " + (step.output_tokens || 0) + " out"));
        tr.appendChild(el("td", "mono", "$" + ((step.bq_cost_usd || 0) + (step.llm_cost_usd || 0)).toFixed(4) + " / " + ((step.elapsed_ms || 0) / 1000).toFixed(1) + "s"));
        audTbody.appendChild(tr);
      }});

      function renderTable() {{
        const q = document.getElementById("f-search").value.trim().toLowerCase();
        const st = document.getElementById("f-stage").value;
        const vd = document.getElementById("f-verdict").value;
        const vr = document.getElementById("f-verify").value;
        const seedsOnly = document.getElementById("f-seeds").checked;
        const auditOnly = document.getElementById("f-audit").checked;

        const filtered = rows.filter(function (r) {{
          if (seedsOnly && !r.is_seed) return false;
          if (auditOnly && !r.is_miss_rate_audit) return false;
          if (st !== "ALL" && String(r.stage_reached) !== st) return false;
          const activeVerdict = r.stage4_verdict || r.stage3_verdict || "";
          if (vd !== "ALL" && activeVerdict !== vd) return false;
          if (vr !== "ALL" && r.verification_status !== vr) return false;
          if (q) {{
            const hay = [r.publication_number, r.title, (r.assignees || []).join(" "), (r.supporting_snippets || []).join(" "), r.stage3_quote || ""].join(" ").toLowerCase();
            if (!hay.includes(q)) return false;
          }}
          return true;
        }});
        if (auditOnly) {{
          filtered.sort(function (a, b) {{
            const rank = function (v) {{ return v === "relevant" ? 2 : (v === "background" ? 1 : 0); }};
            return rank(b.stage4_verdict) - rank(a.stage4_verdict);
          }});
        }}

        document.getElementById("row-count").textContent = "Showing " + Math.min(filtered.length, 300) + " of " + filtered.length + " matching patents";
        const tbody = document.getElementById("evidence-tbody");
        tbody.replaceChildren();

        filtered.slice(0, 300).forEach(function (r) {{
          const tr = el("tr");

          const tdPub = el("td", "mono");
          const link = el("a", "", r.publication_number);
          link.setAttribute("href", safePatentUrl(r.google_patents_url, r.publication_number));
          link.setAttribute("target", "_blank");
          link.setAttribute("rel", "noopener noreferrer");
          tdPub.appendChild(link);
          if (r.is_seed) {{ tdPub.appendChild(el("div", "badge b-info", "SEED")); }}
          if (r.is_miss_rate_audit) {{ tdPub.appendChild(el("div", "badge b-warn", "REJECT AUDIT")); }}
          tr.appendChild(tdPub);

          const tdTitle = el("td");
          tdTitle.appendChild(el("div", "", r.title || "(untitled)"));
          tdTitle.appendChild(el("div", "snippet", (r.assignees || []).slice(0, 3).join("; ") + " | Fam: " + (r.family_size || 1)));
          tr.appendChild(tdTitle);

          tr.appendChild(el("td", "mono", "Prio " + (r.priority_year || "-") + " / S" + (r.stage_reached || 0)));
          tr.appendChild(el("td", "mono", Number(r.lexical_score || 0).toFixed(1) + " / " + Number(r.semantic_score || 0).toFixed(3) + " / " + Number(r.rrf_score || 0).toFixed(4)));

          const tdVer = el("td");
          if (r.stage4_verdict && r.stage3_verdict) {{
            tdVer.appendChild(el("span", badgeClass(r.stage3_verdict), "S3: " + r.stage3_verdict));
            tdVer.appendChild(el("span", "", " -> "));
            tdVer.appendChild(el("span", badgeClass(r.stage4_verdict), "S4: " + r.stage4_verdict));
          }} else {{
            tdVer.appendChild(el("span", badgeClass(r.stage4_verdict || r.stage3_verdict), "V: " + (r.stage4_verdict || r.stage3_verdict || "-")));
          }}
          tdVer.appendChild(document.createElement("br"));
          tdVer.appendChild(el("span", badgeClass(r.verification_status), r.verification_status || "UNCHECKED"));
          tr.appendChild(tdVer);

          const tdSnip = el("td");
          if (Array.isArray(r.pinpoint_locations) && r.pinpoint_locations.length) {{
            tdSnip.appendChild(el("div", "mono", r.pinpoint_locations.slice(0, 4).join(", ")));
          }}
          const snips = (r.supporting_snippets && r.supporting_snippets.length) ? r.supporting_snippets : (r.stage3_quote ? [r.stage3_quote] : (r.stage2_snippets || []));
          snips.slice(0, 2).forEach(function (s) {{
            tdSnip.appendChild(el("div", "snippet", String(s).slice(0, 220)));
          }});
          tr.appendChild(tdSnip);

          tbody.appendChild(tr);
        }});
      }}

      ["f-search", "f-stage", "f-verdict", "f-verify", "f-seeds", "f-audit"].forEach(function (id) {{
        document.getElementById(id).addEventListener("input", renderTable);
        document.getElementById(id).addEventListener("change", renderTable);
      }});
      renderTable();
    }})();
  </script>
</body>
</html>
"""
    return html, nonce


def export_evidence_bundle(
    export_dir: Path,
    run_id: str,
    summary: dict[str, Any],
    evidence_rows: list[dict[str, Any]],
) -> dict[str, str]:
    """Export HTML dashboard, CSV evidence table, and JSON audit bundle safely."""
    rid = validate_run_id(run_id)
    html_text, _ = render_dashboard_html(summary, evidence_rows)
    html_path = safe_export_path(export_dir, f"run_{rid}_dashboard.html")
    csv_path = safe_export_path(export_dir, f"run_{rid}_evidence.csv")
    json_path = safe_export_path(export_dir, f"run_{rid}_bundle.json")

    html_path.write_text(html_text, encoding="utf-8")
    json_path.write_text(
        json.dumps({"summary": summary, "evidence": evidence_rows}, indent=2),
        encoding="utf-8",
    )

    fieldnames = [
        "publication_number", "title", "assignees", "priority_year", "stage_reached",
        "is_seed", "lexical_score", "semantic_score", "rrf_score", "stage3_verdict",
        "stage4_verdict", "verification_status", "pinpoint_locations", "google_patents_url",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in evidence_rows:
            writer.writerow({
                "publication_number": r.get("publication_number", ""),
                "title": r.get("title", ""),
                "assignees": "; ".join(r.get("assignees") or []),
                "priority_year": r.get("priority_year", 0),
                "stage_reached": r.get("stage_reached", 0),
                "is_seed": r.get("is_seed", False),
                "lexical_score": r.get("lexical_score", 0.0),
                "semantic_score": r.get("semantic_score", 0.0),
                "rrf_score": r.get("rrf_score", 0.0),
                "stage3_verdict": r.get("stage3_verdict", ""),
                "stage4_verdict": r.get("stage4_verdict", ""),
                "verification_status": r.get("verification_status", ""),
                "pinpoint_locations": "; ".join(r.get("pinpoint_locations") or []),
                "google_patents_url": r.get("google_patents_url", ""),
            })

    return {
        "dashboard_html": str(html_path),
        "evidence_csv": str(csv_path),
        "bundle_json": str(json_path),
    }
