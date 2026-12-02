// Live dashboard: reads data.json (built by scripts/dashboard.py) every 3 seconds and draws it. Charts first, few words.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const f1 = (x) => x.toFixed(1);
  const COLOR = { best: "var(--best)", baseline: "var(--base)", other: "var(--other)" };
  const clock = (t) => new Date(t * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  let data = null;

  // Each chart is drawn at the pixel size of its box, so text never stretches.
  function plot(id, head, draw, legend = "") {
    const card = $(id);
    card.innerHTML = `<h2>${head}</h2>${legend}<div class="plot"></div>`;
    const box = card.querySelector(".plot");
    const W = Math.max(280, box.clientWidth || 600), H = Math.max(150, box.clientHeight || 260);
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img">${draw(W, H)}</svg>`;
  }
  const empty = (id, head) => { $(id).innerHTML = `<h2>${head}</h2><div class="empty">waiting…</div>`; };

  function bar(d) {
    const steps = (d.plan.steps || []).map((s) => {
      const p = s.state === "done" ? 100 : s.state === "active" ? Math.round(100 * (s.progress === undefined ? 0.5 : s.progress)) : 0;
      return `<div class="step ${s.state}"><i><b style="width:${p}%"></b></i><span>${s.state === "done" ? "✓ " : ""}${esc(s.name)}</span></div>`;
    }).join("");
    let right = "";
    if (d.plan.deadline) {
      const left = Math.max(0, d.plan.deadline - Date.now() / 1000), h = Math.floor(left / 3600), m = Math.floor((left % 3600) / 60);
      right = `<div class="clock"><div class="big">${h}h ${String(m).padStart(2, "0")}</div><div class="small">left · ends ${clock(d.plan.deadline)}</div></div>`;
    }
    $("bar").innerHTML = `<div class="steps">${steps}</div>${right}`;
  }

  function life(d) {
    const l = d.life, head = `Mean error by remaining life<span>cycles · ${l ? esc(l.source) : ""}</span>`;
    if (!l) return empty("life", head);
    const legend = `<div class="legend">${l.series.map((s) => `<span><i style="background:${COLOR[s.kind]}"></i>${esc(s.label)}</span>`).join("")}</div>`;
    plot("life", head, (W, H) => {
      const L = 38, R = 30, T = 22, B = 44, n = l.bins.length;
      const top = Math.ceil(Math.max(...l.series.flatMap((s) => s.values)) * 1.08 / 5) * 5;
      const x = (i) => L + 18 + (W - L - R - 36) * (n - 1 - i) / (n - 1);          // remaining life DECREASING to the right
      const y = (v) => T + (H - T - B) * (1 - v / top);
      let g = "";
      for (let v = 0; v <= top; v += top > 25 ? 10 : 5) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
      l.bins.forEach((b, i) => { g += `<text x="${x(i)}" y="${H - B + 18}" text-anchor="middle">${b}</text>`; });
      g += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">cycles left before failure  (healthy → failure)</text>`;
      const best = l.series[l.series.length - 1].values, base = l.series[0].values;
      const area = best.map((v, i) => `${i ? "L" : "M"}${x(i)},${y(v)}`).join("") + `L${x(n - 1)},${y(0)}L${x(0)},${y(0)}Z`;
      g += `<path d="${area}" fill="var(--best)" opacity="0.09"/>`;
      for (const s of l.series) {
        g += `<path d="${s.values.map((v, i) => `${i ? "L" : "M"}${x(i)},${y(v)}`).join("")}" fill="none" stroke="${COLOR[s.kind]}" stroke-width="${s.kind === "best" ? 3 : 2}" stroke-linejoin="round" stroke-linecap="round"/>`;
        g += s.values.map((v, i) => `<circle cx="${x(i)}" cy="${y(v)}" r="5" fill="${COLOR[s.kind]}" stroke="var(--card)" stroke-width="2"><title>${esc(s.label)} · ${l.bins[i]} cycles left · error ${f1(v)}</title></circle>`).join("");
      }
      best.forEach((v, i) => {
        const below = v <= base[i];
        g += `<text class="val" x="${x(i)}" y="${y(v) + (below ? 20 : -11)}" text-anchor="middle">${f1(v)}</text>`;
        g += `<text x="${x(i)}" y="${y(base[i]) + (below ? -11 : 20)}" text-anchor="middle">${f1(base[i])}</text>`;
      });
      return g;
    }, legend);
  }

  function kpi(d) {
    const t = d.tiles || {};
    if (!t.best || !t.baseline) return empty("kpi", "Best model");
    const gain = 1 - t.best.error / t.baseline.error, R = 52, C = 2 * Math.PI * R;
    $("kpi").innerHTML = `<div><div class="hero" title="${esc(t.best.label)}">${f1(t.best.error)}</div><div class="unit">best error · cycles</div></div>` +
      `<svg class="ring" viewBox="0 0 130 130" role="img" aria-label="improvement over baseline"><circle cx="65" cy="65" r="${R}" fill="none" stroke="var(--line)" stroke-width="13"/>` +
      `<circle cx="65" cy="65" r="${R}" fill="none" stroke="var(--best)" stroke-width="13" stroke-linecap="round" stroke-dasharray="${C * gain} ${C}" transform="rotate(-90 65 65)"/>` +
      `<text class="val" x="65" y="67" text-anchor="middle" style="font-size:24px">−${Math.round(100 * gain)}%</text><text x="65" y="84" text-anchor="middle" style="font-size:10px">vs baseline</text></svg>` +
      `<div class="pair"><div><b>${t.ref ? f1(t.ref.error) : "–"}</b><span class="unit">yesterday</span></div><div><b>${f1(t.baseline.error)}</b><span class="unit">baseline</span></div></div>`;
  }

  function timeline(d) {
    const h = d.history || [], head = `Best error over time<span>${d.runs} training runs</span>`;
    if (h.length < 2) return empty("time", head);
    plot("time", head, (W, H) => {
      const L = 32, R = 38, T = 12, B = 22, t0 = h[0].t, t1 = Math.max(h[h.length - 1].t, Date.now() / 1000);
      const lo = Math.floor(Math.min(...h.map((p) => p.error)) - 0.5), hi = Math.ceil(Math.max(...h.map((p) => p.error), d.tiles.baseline.error) + 0.3);
      const x = (t) => L + (W - L - R) * (t - t0) / Math.max(1, t1 - t0), y = (v) => T + (H - T - B) * (hi - v) / (hi - lo);
      let g = "";
      for (let v = lo; v <= hi; v += hi - lo > 5 ? 2 : 1) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
      g += `<line x1="${L}" x2="${W - R}" y1="${y(d.tiles.baseline.error)}" y2="${y(d.tiles.baseline.error)}" stroke="var(--base)" stroke-width="2"/><text x="${W - R}" y="${y(d.tiles.baseline.error) + 15}" text-anchor="end">baseline</text>`;
      let path = `M${x(h[0].t)},${y(h[0].error)}`;
      h.slice(1).forEach((p) => { path += `H${x(p.t)}V${y(p.error)}`; });
      path += `H${x(t1)}`;
      g += `<path d="${path}" fill="none" stroke="var(--best)" stroke-width="2.5" stroke-linejoin="round"/>`;
      g += h.map((p) => `<circle cx="${x(p.t)}" cy="${y(p.error)}" r="4" fill="var(--best)" stroke="var(--card)" stroke-width="2"><title>${clock(p.t)} · ${f1(p.error)} · ${esc(p.label)}</title></circle>`).join("");
      const last = h[h.length - 1];
      g += `<text class="val" x="${W - R + 5}" y="${y(last.error) + 4}">${f1(last.error)}</text>`;
      g += `<text x="${L}" y="${H - 4}">${clock(t0)}</text><text x="${W - R}" y="${H - 4}" text-anchor="end">${clock(t1)}</text>`;
      return g;
    });
  }

  function top(d) {
    const list = d.top || [], head = `Top models<span>error · cycles</span>`;
    if (!list.length) return empty("top", head);
    plot("top", head, (W, H) => {
      const L = Math.min(190, W * 0.5), R = 38, n = list.length, row = H / n, max = Math.max(...list.map((r) => r.error));
      return list.map((r, i) => {
        const w = (W - L - R) * r.error / max, yy = i * row + row * 0.18, hh = Math.min(18, row * 0.64);
        const color = r.id === "baseline" ? COLOR.baseline : r.id === "ref" ? COLOR.other : COLOR.best;
        return `<g><title>${esc(r.long)} · ${r.error.toFixed(2)}</title><text x="${L - 8}" y="${yy + hh / 2 + 4}" text-anchor="end" ${i === 0 ? 'class="val"' : ""}>${esc(r.label)}</text>` +
          `<path d="M${L},${yy}h${w - 4}a4,4 0 0 1 4,4v${hh - 8}a4,4 0 0 1 -4,4h${-(w - 4)}z" fill="${color}"/>` +
          `<text class="val" x="${L + w + 6}" y="${yy + hh / 2 + 4}">${f1(r.error)}</text></g>`;
      }).join("");
    });
  }

  function now(d) {
    const s = d.now;
    if (!s) return empty("now", "Now running<span>idle</span>");
    const done = (s.i - 1) / s.total, eta = s.eta_s ? `~${Math.max(1, Math.round(s.eta_s / 60))} min left` : "";
    const top5 = [0, 1, 2, 3, 4].map((k) => `<i class="${k <= s.fold ? "on" : ""}"></i>`).join("");
    $("now").innerHTML = `<h2>Now running<span>${esc(s.short)}</span></h2><div class="folds" title="fold ${s.fold + 1} of 5">${top5}</div>` +
      `<div class="plot"></div><div class="batch"><b style="width:${100 * done}%"></b></div><div class="meta"><span>run ${s.i} / ${s.total}</span><span>${eta}</span></div>`;
    const box = $("now").querySelector(".plot");
    if (!s.epochs || s.epochs.length < 2) { box.innerHTML = `<svg viewBox="0 0 300 100"><text x="150" y="55" text-anchor="middle">starting…</text></svg>`; return; }
    const W = Math.max(260, box.clientWidth || 360), H = Math.max(80, box.clientHeight || 120), L = 30, R = 38, v = s.epochs;
    const lo = Math.floor(Math.min(...v)), hi = Math.ceil(Math.max(...v)), x = (i) => L + (W - L - R) * i / 19, y = (e) => 8 + (H - 26) * (hi - e) / Math.max(1, hi - lo);
    let g = `<line x1="${L}" x2="${W - R}" y1="${y(lo)}" y2="${y(lo)}" stroke="var(--line)"/><line x1="${L}" x2="${W - R}" y1="${y(hi)}" y2="${y(hi)}" stroke="var(--line)"/>` +
      `<text x="${L - 6}" y="${y(lo) + 4}" text-anchor="end">${lo}</text><text x="${L - 6}" y="${y(hi) + 4}" text-anchor="end">${hi}</text><text x="${(W + L - R) / 2}" y="${H - 2}" text-anchor="middle">error after each pass</text>`;
    g += `<path d="${v.map((e, i) => `${i ? "L" : "M"}${x(i)},${y(e)}`).join("")}" fill="none" stroke="var(--best)" stroke-width="2.5" stroke-linejoin="round"/>`;
    const n = v.length - 1, m = v.indexOf(Math.min(...v));
    if (m !== n) g += `<circle cx="${x(m)}" cy="${y(v[m])}" r="5" fill="var(--card)" stroke="var(--best)" stroke-width="2.5"/><text class="val" x="${x(m)}" y="${y(v[m]) - 10}" text-anchor="middle">best ${f1(v[m])}</text>`;
    g += `<circle cx="${x(n)}" cy="${y(v[n])}" r="5" fill="var(--best)" stroke="var(--card)" stroke-width="2"/><text class="val" x="${x(n) + 9}" y="${y(v[n]) + 4}">${f1(v[n])}</text>`;
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${g}</svg>`;
  }

  function draw() {
    if (!data) return;
    bar(data); life(data); kpi(data); timeline(data); top(data); now(data);
  }

  async function poll() {
    try {
      const res = await fetch("data.json", { cache: "no-store" });
      const d = await res.json();
      if (res.ok) {
        if (data && d.ui !== data.ui) return location.reload();
        data = d; draw();
      }
    } catch (err) {
      $("bar").innerHTML = `<div class="empty">Server unreachable</div>`;
      console.error(err);
    }
    setTimeout(poll, 3000);
  }

  if (typeof window !== "undefined" && window.addEventListener) window.addEventListener("resize", draw);
  poll();
})();
