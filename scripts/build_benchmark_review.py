#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("benchmarks/results/latest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/review.html"),
    )
    parser.add_argument(
        "--correction-report",
        action="append",
        type=Path,
        default=[],
        help="Merge corrected transcript suggestions from one or more reports.",
    )
    parser.add_argument(
        "--translation-report",
        action="append",
        type=Path,
        default=[],
        help="Merge translation outputs from one or more reports by benchmark item ID.",
    )
    args = parser.parse_args()

    report_path = args.report if args.report.is_absolute() else ROOT / args.report
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report_rows = {row["id"]: row for row in report.get("items", [])}
    for translation_path in args.translation_report:
        resolved = translation_path if translation_path.is_absolute() else ROOT / translation_path
        translation_report = json.loads(resolved.read_text(encoding="utf-8"))
        report["generated_at"] = max(
            report.get("generated_at", ""),
            translation_report.get("generated_at", ""),
        )
        for provider in translation_report.get("providers", []):
            if provider not in report["providers"]:
                report["providers"].append(provider)
        for layer in ("translation_gold", "translation_end_to_end", "translation_corrected"):
            report["summary"].setdefault(layer, {}).update(
                translation_report.get("summary", {}).get(layer, {})
            )
        for translated_row in translation_report.get("items", []):
            row = report_rows.get(translated_row["id"])
            if not row:
                continue
            for layer in ("translation_gold", "translation_end_to_end", "translation_corrected"):
                existing = {
                    item.get("provider_requested"): item
                    for item in row.get(layer, [])
                }
                existing.update({
                    item.get("provider_requested"): item
                    for item in translated_row.get(layer, [])
                })
                row[layer] = list(existing.values())
    corrections = {}
    for correction_path in args.correction_report:
        resolved = correction_path if correction_path.is_absolute() else ROOT / correction_path
        correction_report = json.loads(resolved.read_text(encoding="utf-8"))
        corrections.update({row["id"]: row for row in correction_report.get("items", [])})
    for row in report.get("items", []):
        correction = corrections.get(row["id"])
        if correction:
            for key in (
                "transcript_corrected",
                "corrected_asr_metrics",
                "correction_error",
                "correction_latency_seconds",
            ):
                row[key] = correction.get(key)
    corrected_metrics = [
        row["corrected_asr_metrics"]
        for row in report.get("items", [])
        if row.get("corrected_asr_metrics")
    ]
    if corrected_metrics:
        report["correction"] = "gemma_suggestions_merged"
        report["summary"]["asr_corrected"] = {
            key: mean(item[key] for item in corrected_metrics)
            for key in corrected_metrics[0]
        }
    for row in report.get("items", []):
        for key in ("references_gold", "references_asr", "references_corrected"):
            row[key] = [
                {
                    field: reference.get(field)
                    for field in ("kind", "reference", "confidence", "status", "source_name")
                }
                for reference in row.get(key, [])
            ]
    payload = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(HTML.replace("__REPORT_JSON__", payload), encoding="utf-8")
    print(f"Review page: {output_path}")


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ILTP Benchmark Review</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #17211b;
      --muted: #617067;
      --line: #ccd5cf;
      --paper: #f7f8f5;
      --white: #ffffff;
      --green: #17684a;
      --red: #a73b35;
      --gold: #a66d18;
      --blue: #315e89;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--paper);
      color: var(--ink);
      font: 15px/1.55 Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 2;
      background: rgba(247, 248, 245, .97);
      border-bottom: 1px solid var(--line);
      backdrop-filter: blur(10px);
    }
    .header-inner, main {
      width: min(1500px, calc(100% - 32px));
      margin: 0 auto;
    }
    .header-inner { padding: 18px 0 14px; }
    h1 { margin: 0 0 4px; font-size: 22px; letter-spacing: 0; }
    .subtle { color: var(--muted); }
    .toolbar {
      display: grid;
      grid-template-columns: minmax(220px, 1fr) repeat(3, minmax(150px, auto));
      gap: 8px;
      margin-top: 14px;
    }
    input, select {
      min-height: 38px;
      border: 1px solid #aebbb3;
      border-radius: 5px;
      background: var(--white);
      color: var(--ink);
      padding: 7px 10px;
      font: inherit;
    }
    main { padding: 22px 0 56px; }
    .summary {
      display: grid;
      grid-template-columns: repeat(6, minmax(110px, 1fr));
      border: 1px solid var(--line);
      background: var(--white);
      margin-bottom: 20px;
    }
    .stat { padding: 13px 15px; border-right: 1px solid var(--line); }
    .stat:last-child { border-right: 0; }
    .stat strong { display: block; font-size: 19px; }
    article {
      background: var(--white);
      border: 1px solid var(--line);
      border-radius: 6px;
      margin: 0 0 14px;
      overflow: hidden;
    }
    article.problem { border-left: 4px solid var(--red); }
    .item-head {
      display: grid;
      grid-template-columns: minmax(240px, 1fr) minmax(300px, 520px);
      align-items: center;
      gap: 18px;
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      background: #fbfcfa;
    }
    h2 { margin: 0 0 5px; font-size: 16px; letter-spacing: 0; }
    audio { width: 100%; height: 36px; }
    .badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .badge {
      display: inline-flex;
      align-items: center;
      min-height: 23px;
      padding: 2px 7px;
      border: 1px solid var(--line);
      border-radius: 4px;
      color: var(--muted);
      background: var(--white);
      font-size: 12px;
    }
    .badge.good { color: var(--green); border-color: #8fc2ac; }
    .badge.bad { color: var(--red); border-color: #dca8a4; }
    .badge.silver { color: var(--gold); border-color: #d4b783; }
    .badge.blue { color: var(--blue); border-color: #9cb6cd; }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    section { padding: 15px 16px 17px; min-width: 0; border-bottom: 1px solid var(--line); }
    section:nth-child(odd) { border-right: 1px solid var(--line); }
    .section-title {
      margin: 0 0 8px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
    }
    .arabic {
      direction: rtl;
      text-align: right;
      font-family: "Noto Naskh Arabic", "Geeza Pro", serif;
      font-size: 20px;
      line-height: 1.85;
    }
    p { margin: 0; }
    .output {
      padding: 9px 0;
      border-bottom: 1px solid #e7ebe8;
    }
    .output:last-child { border-bottom: 0; padding-bottom: 0; }
    .output strong { font-size: 12px; color: var(--blue); }
    .reference-list { margin: 8px 0 0; padding-left: 20px; }
    .reference-list li { margin: 3px 0; }
    a { color: #1d5c84; }
    .empty { padding: 40px; text-align: center; color: var(--muted); }
    @media (max-width: 850px) {
      .toolbar, .item-head, .grid, .summary { grid-template-columns: 1fr; }
      .stat, section:nth-child(odd) { border-right: 0; }
      .stat { border-bottom: 1px solid var(--line); }
      .item-head { gap: 10px; }
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <h1>Islamic Lecture Pipeline Benchmark</h1>
      <div class="subtle" id="meta"></div>
      <div class="toolbar">
        <input id="search" type="search" placeholder="Search speaker, source, transcript, or ID">
        <select id="category"><option value="">All categories</option></select>
        <select id="quality">
          <option value="">All outcomes</option>
          <option value="problem">Errors to review</option>
          <option value="pass">Passing items</option>
        </select>
        <select id="provider"><option value="">All translation providers</option></select>
      </div>
    </div>
  </header>
  <main>
    <div class="summary" id="summary"></div>
    <div id="items"></div>
  </main>
  <script>
    const report = __REPORT_JSON__;
    const rows = report.items || [];
    const fmt = (value, digits = 1) => value == null ? "n/a" : Number(value).toFixed(digits);
    const pct = value => value == null ? "n/a" : `${fmt(value * 100)}%`;
    const esc = value => String(value ?? "").replace(/[&<>"']/g, ch => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    })[ch]);
    const providers = [...new Set(rows.flatMap(row =>
      [...(row.translation_gold || []), ...(row.translation_end_to_end || [])]
        .map(item => item.provider_requested)
    ))].sort();
    const categories = [...new Set(rows.map(row => row.category))].sort();
    const expectedPass = row =>
      (row.asr_metrics?.wer ?? 1) <= .20 &&
      (row.references_asr_metrics?.kind_hit ?? 0) === 1;

    document.getElementById("meta").textContent =
      `${rows.length} clips · Whisper ${report.model} · generated ${new Date(report.generated_at).toLocaleString()}`;
    document.getElementById("category").innerHTML += categories
      .map(value => `<option value="${esc(value)}">${esc(value)}</option>`).join("");
    document.getElementById("provider").innerHTML += providers
      .map(value => `<option value="${esc(value)}">${esc(value)}</option>`).join("");

    function metric(name, value) {
      return `<div class="stat"><span class="subtle">${esc(name)}</span><strong>${esc(value)}</strong></div>`;
    }
    const negativeRows = rows.filter(row => row.reference_kind === "none");
    const negativeFp = negativeRows.length
      ? negativeRows.reduce((sum, row) => sum + (row.references_asr_metrics?.false_positive || 0), 0) / negativeRows.length
      : null;
    document.getElementById("summary").innerHTML = [
      metric("Clips", rows.length),
      metric("ASR WER", pct(report.summary?.asr?.wer)),
      metric("Gemma WER", pct(report.summary?.asr_corrected?.wer)),
      metric("ASR CER", pct(report.summary?.asr?.cer)),
      metric("Reference recall", pct(report.summary?.references_asr?.reference_recall)),
      metric("Negative false positives", pct(negativeFp)),
    ].join("");

    function referenceMarkup(row) {
      const expected = row.reference_annotations || [];
      const detected = row.references_asr || [];
      const expectedHtml = expected.length
        ? `<ul class="reference-list">${expected.map(item =>
            `<li><strong>${esc(item.reference)}</strong> · ${esc(item.coverage)}<br>
             <span lang="ar" dir="rtl">${esc(item.quoted_arabic)}</span></li>`
          ).join("")}</ul>`
        : row.reference_kind === "none"
          ? `<p class="subtle">Negative control: no Qur'an or hadith quotation is expected.</p>`
          : `<p>${esc((row.accepted_references || []).join(" · "))}</p>`;
      const detectedHtml = detected.length
        ? `<ul class="reference-list">${detected.map(item =>
            `<li><strong>${esc(item.reference)}</strong> · ${esc(item.kind)} · ${pct(item.confidence)}
             <span class="badge ${item.status === "verified" ? "good" : "silver"}">${esc(item.status)}</span></li>`
          ).join("")}</ul>`
        : `<p class="subtle">No reference detected.</p>`;
      return `${expectedHtml}<div class="section-title" style="margin-top:14px">Detected from ASR</div>${detectedHtml}`;
    }

    function translationsMarkup(row, provider) {
      const outputs = (row.translation_end_to_end || [])
        .filter(item => !provider || item.provider_requested === provider);
      return outputs.length
        ? outputs.map(item => item.error
          ? `<div class="output"><strong>${esc(item.provider_requested)}</strong><p class="subtle">${esc(item.error)}</p></div>`
          : `<div class="output">
               <strong>${esc(item.provider_requested)} → ${esc(item.provider_actual)}</strong>
               <span class="badge blue">chrF ${fmt(item.metrics?.chrf)}</span>
               <p>${esc(item.hypothesis)}</p>
             </div>`
        ).join("")
        : `<p class="subtle">No output for this provider.</p>`;
    }

    function render() {
      const query = document.getElementById("search").value.toLowerCase().trim();
      const category = document.getElementById("category").value;
      const quality = document.getElementById("quality").value;
      const provider = document.getElementById("provider").value;
      const filtered = rows.filter(row => {
        const haystack = JSON.stringify({
          id: row.id,
          source: row.source,
          transcript_reference: row.transcript_reference,
          transcript_hypothesis: row.transcript_hypothesis,
        }).toLowerCase();
        const pass = expectedPass(row);
        return (!query || haystack.includes(query)) &&
          (!category || row.category === category) &&
          (!quality || (quality === "pass" ? pass : !pass));
      });
      document.getElementById("items").innerHTML = filtered.length
        ? filtered.map(row => {
            const pass = expectedPass(row);
            const source = row.source || {};
            const silver = row.translation_reference?.quality === "silver";
            return `<article class="${pass ? "" : "problem"}">
              <div class="item-head">
                <div>
                  <h2>${esc(source.title || row.id)}</h2>
                  <div class="badges">
                    <span class="badge">${esc(row.id)}</span>
                    <span class="badge">${esc(source.speaker || source.publisher || "Unknown speaker")}</span>
                    <span class="badge ${pass ? "good" : "bad"}">WER ${pct(row.asr_metrics?.wer)}</span>
                    <span class="badge ${row.references_asr_metrics?.kind_hit ? "good" : "bad"}">
                      reference ${row.references_asr_metrics?.kind_hit ? "pass" : "miss"}
                    </span>
                    ${silver ? '<span class="badge silver">silver English · review needed</span>' : ""}
                    ${source.url ? `<a href="${esc(source.url)}" target="_blank" rel="noreferrer">Publisher source</a>` : ""}
                  </div>
                </div>
                <audio controls preload="metadata" src="${esc(row.audio_path)}"></audio>
              </div>
              <div class="grid">
                <section>
                  <div class="section-title">Publisher Arabic transcript</div>
                  <p class="arabic" lang="ar">${esc(row.transcript_reference)}</p>
                </section>
                <section>
                  <div class="section-title">Whisper transcription</div>
                  <p class="arabic" lang="ar">${esc(row.transcript_hypothesis)}</p>
                </section>
                ${row.transcript_corrected ? `<section style="grid-column: 1 / -1; border-right:0">
                  <div class="section-title">Gemma correction suggestion · untrusted</div>
                  <p class="arabic" lang="ar">${esc(row.transcript_corrected)}</p>
                  <p class="subtle" style="margin-top:8px">Suggestion WER ${pct(row.corrected_asr_metrics?.wer)}</p>
                </section>` : ""}
                <section>
                  <div class="section-title">English benchmark reference</div>
                  <p>${esc(row.translation_reference_text || "")}</p>
                  <p class="subtle" style="margin-top:8px">${esc(row.translation_reference?.origin || "")}</p>
                </section>
                <section>
                  <div class="section-title">Translation from Whisper output</div>
                  ${translationsMarkup(row, provider)}
                </section>
                <section style="grid-column: 1 / -1; border-right:0">
                  <div class="section-title">Reference annotations</div>
                  ${referenceMarkup(row)}
                </section>
              </div>
            </article>`;
          }).join("")
        : '<div class="empty">No clips match these filters.</div>';
    }
    ["search", "category", "quality", "provider"].forEach(id =>
      document.getElementById(id).addEventListener("input", render)
    );
    render();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
