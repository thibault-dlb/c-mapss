// Live dashboard: reads data.json (built by scripts/dashboard.py) every 3 seconds and redraws. It computes nothing itself.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const f1 = (x) => x.toFixed(1);
  const signed = (x) => (x > 0.005 ? "+" : x < -0.005 ? "−" : "±") + Math.abs(x).toFixed(2);
  const MIN = -2.5, MAX = 4, SHOWN = 16;                 // range of the change bars, rows shown before "show all"
  let showAll = false, data = null;

  const tile = (k, r, cls, sub) => `<div class="card tile ${cls}"><div class="k">${k}</div>` +
    `<div class="v">${r ? f1(r.error) : "–"}<small>cycles error</small></div><div class="s" title="${esc(sub)}">${esc(sub)}</div></div>`;

  function tiles(d) {
    const t = d.tiles || {};
    const gain = t.best && t.baseline ? Math.round(100 * (1 - t.best.error / t.baseline.error)) : null;
    return tile("Best model so far", t.best, "best", t.best ? `${t.best.label}${gain === null ? "" : ` · ${gain}% better than baseline`}` : "waiting") +
      tile("Reference network", t.ref, "", "starting point") + tile("Original baseline", t.baseline, "", "what we must beat") +
      `<div class="card tile"><div class="k">Training runs</div><div class="v">${d.runs}</div><div class="s">${d.experiments || 0} experiments</div></div>`;
  }

  function line(r, bestId) {
    const pos = (v) => 100 * (Math.min(MAX, Math.max(MIN, v)) - MIN) / (MAX - MIN);
    const a = pos(Math.min(0, r.change)), b = pos(Math.max(0, r.change));
    const color = r.kind === "baseline" ? "base" : r.change < 0 ? "good" : "bad";
    const folds = [0, 1, 2, 3, 4].map((k) => `<i class="${r.folds.includes(k) ? "on" : ""}"></i>`).join("");
    return `<div class="row ${r.id === bestId ? "isbest" : ""} ${r.id === "ref" ? "isref" : ""}" title="${esc(r.label)} — error ${f1(r.error)}, change ${signed(r.change)}, ${r.folds.length}/5 folds">` +
      `<div class="name">${r.id === bestId ? "★ " : ""}${esc(r.label)}</div>` +
      `<div class="track"><span class="zero" style="left:${pos(0)}%"></span><span class="bar ${color}" style="left:${a}%;width:${Math.max(0.6, b - a)}%"></span></div>` +
      `<div class="num">${signed(r.change)}</div><div class="num">${f1(r.error)}</div><div class="folds">${folds}</div></div>`;
  }

  function rows(d) {
    const all = d.rows || [];
    const bestId = d.tiles && d.tiles.best ? d.tiles.best.id : null;
    const shown = showAll ? all : all.filter((r, i) => i < SHOWN || r.id === "ref" || r.id === "baseline" || r.id === bestId);
    const head = `<div class="row head"><div>Experiment</div><div></div><div class="num">change</div><div class="num">error</div><div class="num">folds</div></div>`;
    return { html: head + shown.map((r) => line(r, bestId)).join(""), hidden: all.length - shown.length, total: all.length };
  }

  function spark(values) {
    if (!values || values.length < 2) return `<div class="muted">waiting for the first passes…</div>`;
    const W = 320, H = 90, lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
    const x = (i) => 8 + (W - 60) * i / Math.max(1, values.length - 1), y = (v) => 12 + (H - 24) * (hi - v) / span;
    const path = values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    const n = values.length - 1;
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="error after each pass"><path d="${path}" fill="none" stroke="var(--best)" stroke-width="2" stroke-linejoin="round"/>` +
      `<circle cx="${x(n)}" cy="${y(values[n])}" r="4" fill="var(--best)"/><text class="val" x="${x(n) + 9}" y="${y(values[n]) + 4}">${f1(values[n])}</text></svg>`;
  }

  function now(d) {
    const s = d.now;
    if (!s) return `<div class="muted">No live run right now.</div>`;
    const eta = s.eta_s ? ` · about ${Math.max(1, Math.round(s.eta_s / 60))} min left` : "";
    return `<div class="name" title="${esc(s.label)}"><b>${esc(s.label)}</b></div><div class="muted">fold ${s.fold + 1} of 5 · error after each pass</div>` +
      spark(s.epochs) + `<div class="progress"><b style="width:${100 * (s.i - 1) / s.total}%"></b></div><div class="muted">run ${s.i} of ${s.total} in this batch${eta}</div>`;
  }

  function life(d) {
    const l = d.life;
    if (!l) return `<div class="muted">waiting for complete results</div>`;
    const W = 440, H = 220, L = 30, R = 14, T = 14, B = 34, n = l.bins.length;
    const top = Math.ceil(Math.max(...l.series.flatMap((s) => s.values)) / 10) * 10;
    const x = (i) => L + (W - L - R) * (n - 1 - i) / (n - 1), y = (v) => T + (H - T - B) * (1 - v / top);   // cycles left decreasing
    const color = (k) => (k === "best" ? "var(--best)" : "var(--base)");
    let g = "";
    for (let v = 0; v <= top; v += 10) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
    l.bins.forEach((b, i) => { if (i % 2 === 0 || i === n - 1) g += `<text x="${x(i)}" y="${H - B + 16}" text-anchor="middle">${b}</text>`; });
    g += `<text x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">cycles left before failure →</text>`;
    for (const s of l.series) {
      g += `<path d="${s.values.map((v, i) => `${i ? "L" : "M"}${x(i)},${y(v)}`).join("")}" fill="none" stroke="${color(s.kind)}" stroke-width="2" stroke-linejoin="round"/>`;
      g += s.values.map((v, i) => `<circle cx="${x(i)}" cy="${y(v)}" r="4" fill="${color(s.kind)}" stroke="var(--card)" stroke-width="2"><title>${esc(s.label)}, ${l.bins[i]} cycles left: ${f1(v)}</title></circle>`).join("");
    }
    const best = l.series[l.series.length - 1].values;
    [0, n - 1].forEach((i) => { g += `<text class="val" x="${x(i)}" y="${y(best[i]) + (i === 0 ? 17 : -9)}" text-anchor="middle">${f1(best[i])}</text>`; });
    return `<div class="legend">${l.series.map((s) => `<span><i style="background:${color(s.kind)}"></i>${esc(s.label)}</span>`).join("")}</div>` +
      `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="mean error by cycles left">${g}</svg>`;
  }

  function latest(d) {
    return (d.latest || []).map((r) => `<div class="last"><div class="name" title="${esc(r.label)}">${esc(r.label)}</div>` +
      `<div class="muted">fold ${r.fold + 1}</div><div class="num">${f1(r.error)}</div></div>`).join("");
  }

  function draw() {
    const d = data;
    $("tiles").innerHTML = tiles(d);
    const r = rows(d);
    $("rows").innerHTML = r.html;
    $("more").hidden = !showAll && r.hidden === 0;
    $("more").textContent = showAll ? "Show top experiments" : `Show all ${r.total}`;
    $("now").innerHTML = now(d);
    $("life").innerHTML = life(d);
    $("latest").innerHTML = latest(d);
    const fresh = d.now || (d.latest && d.latest[0] && Date.now() / 1000 - d.latest[0].when < 90);
    $("state").className = "pill" + (fresh ? " live" : "");
    $("state").lastElementChild.textContent = (fresh ? "Running" : "Idle") + " · " + new Date().toLocaleTimeString("en-GB");
  }

  async function poll() {
    try {
      const res = await fetch("data.json", { cache: "no-store" });
      const d = await res.json();
      if (res.ok) { data = d; draw(); }
    } catch (err) {
      $("state").className = "pill";
      $("state").lastElementChild.textContent = "Server unreachable";
      console.error(err);
    }
    setTimeout(poll, 3000);
  }

  $("more").addEventListener("click", () => { showAll = !showAll; draw(); });
  poll();
})();
