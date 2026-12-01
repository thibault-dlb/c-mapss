// Vidéo simple « ce qui évolue pendant l'entraînement » (4 scènes, une phrase par scène). Rejoue le journal réel de l'essai
// (copie de viz/entrainement/journal.jsonl, pli 0, graine 0) : forme du réseau (fixe), les 32 filtres de la
// convolution 1 tels qu'ils étaient après chaque passage, les prédictions réelles sur un moteur de validation, les erreurs réelles.
// La page ne calcule rien : elle affiche les valeurs du journal, l'échelle de couleurs et le rythme sont les seuls choix d'affichage.
// Entre deux états réels, un fondu enchaîné (aucune valeur intermédiaire n'est inventée).
VizCore.start({
  journal: "journal.jsonl",
  hint: "Copier viz/entrainement/journal.jsonl (écrit par scripts/train.py --smoke ou --cv --journal) dans viz/evolution/",
  noteFinale: "Illustration fidèle des vrais calculs du programme (essai réel, pli 0).",
  scenes(ctx) {
    const { d3, W, COLORS, FG, MUTED, GRID, AMBER, clamp01, seg, num, by, one, rotLabel, baseline } = ctx;
    const meta = one("meta"), probe = one("probe");
    const layers = by("layers"), epochs = by("epoch"), preds = by("prediction");
    const BLUE = COLORS[0], PINK = COLORS[1], GREEN = COLORS[3], ORANGE = COLORS[5];
    const M = meta.model;
    const hasVal = epochs[0].val_mse !== undefined;
    // La légende de la dernière scène suit ce que le journal montre vraiment.
    const valMse = epochs.filter((e) => e.val_mse !== undefined).map((e) => e.val_mse);
    const valRises = valMse.length > 2 && valMse[valMse.length - 1] > Math.min(...valMse) * 1.05;

    // Avancement dans une suite d'états réels : état courant k, et fondu 0..1 depuis l'état précédent.
    function stateAt(p, n) {            // p : 0..1 sur toute la suite
      const x = clamp01(p) * (n - 1);
      let k = Math.floor(x + 1e-9);
      if (k >= n - 1) return { k: n - 1, fade: 1 };
      return { k, fade: clamp01((x - k) / 0.35) };
    }

    // ---------------------------------------------------------------- scène 1 : ce qui ne change pas
    function sceneFixed(g) {
      const boxes = [
        { id: "input", x: 90, y: 400, w: 300, h: 190, t: "Les mesures", s: `${M.window} cycles`, b: `${M.n_features} mesures par cycle` },
        { id: "conv1", x: 470, y: 400, w: 300, h: 190, t: "Repérer", s: "des motifs courts", b: `${M.channels[0]} filtres de ${M.kernel} cycles` },
        { id: "conv2", x: 850, y: 400, w: 300, h: 190, t: "Combiner", s: "les motifs", b: `${M.channels[1]} filtres de ${M.kernel} cycles` },
        { id: "gru", x: 1230, y: 400, w: 300, h: 190, t: "Se souvenir", s: "de l'évolution", b: `${M.hidden} unités` },
        { id: "head_rul", x: 1590, y: 270, w: 310, h: 190, t: "Durée restante", s: "avant la panne", b: "1 sortie" },
        { id: "head_regime", x: 1590, y: 530, w: 310, h: 190, t: "Régime de panne", s: "probable", b: "1 sortie" },
      ];
      const links = [[0, 1], [1, 2], [2, 3], [3, 4], [3, 5]];
      const ln = g.selectAll("line.l").data(links).join("line").attr("stroke", MUTED).attr("stroke-width", 5)
        .attr("x1", (d) => boxes[d[0]].x + boxes[d[0]].w).attr("y1", (d) => boxes[d[0]].y + boxes[d[0]].h / 2)
        .attr("x2", (d) => boxes[d[1]].x).attr("y2", (d) => boxes[d[1]].y + boxes[d[1]].h / 2);
      const bx = g.selectAll("g.b").data(boxes).join("g");
      bx.append("rect").attr("x", (b) => b.x).attr("y", (b) => b.y).attr("width", (b) => b.w).attr("height", (b) => b.h).attr("rx", 16)
        .attr("fill", "#1a222c").attr("stroke", (b, i) => (i < 4 ? BLUE : GREEN)).attr("stroke-width", 6);
      bx.append("text").attr("x", (b) => b.x + b.w / 2).attr("y", (b) => b.y + 72).attr("text-anchor", "middle").attr("fill", FG)
        .attr("font-size", (b) => (b.w > 300 ? 36 : 40)).attr("font-weight", 700).text((b) => b.t);
      bx.append("text").attr("x", (b) => b.x + b.w / 2).attr("y", (b) => b.y + 118).attr("text-anchor", "middle").attr("fill", MUTED)
        .attr("font-size", 30).text((b) => b.s);
      bx.append("text").attr("x", (b) => b.x + b.w / 2).attr("y", (b) => b.y + b.h - 22).attr("text-anchor", "middle").attr("fill", FG)
        .attr("font-size", 26).text((b) => b.b);
      const tags = g.selectAll("text.fix").data(boxes).join("text").attr("class", "fix")
        .attr("x", (b) => b.x + b.w / 2).attr("y", (b) => b.y - 18).attr("text-anchor", "middle")
        .attr("fill", AMBER).attr("font-size", 30).attr("font-weight", 700).text("fixé au départ");
      return {
        dur: 11, refs: [meta],
        title: "Ce qui ne change pas", subtitle: "",
        captions: [[0.6, 10.2, "La forme du réseau est choisie avant de commencer et ne change pas."]],
        update(u) {
          bx.attr("opacity", (b, i) => seg(u, 0.5 + i * 0.6, 1.2 + i * 0.6));
          ln.attr("opacity", (d) => seg(u, 0.9 + d[1] * 0.6, 1.5 + d[1] * 0.6));
          tags.attr("opacity", (b, i) => seg(u, 4.2 + i * 0.15, 4.9 + i * 0.15));
        },
      };
    }

    // ---------------------------------------------------------------- scène 2 : ce qui change, les filtres
    function sceneFilters(g) {
      const NF = layers[0].kernels.length, NR = layers[0].kernels[0].length, NC = layers[0].kernels[0][0].length;
      const COLS = 8, CW = 22, CH = 8, GX = 50, GY = 26, X0 = 80, Y0 = 185;
      const TW = NC * CW, TH = NR * CH;
      // Échelle de couleurs choisie une fois pour toutes les passages (valeurs affichées = celles du journal)
      const VM = 0.2;
      const color = d3.scaleLinear().domain([-VM, 0, VM]).range([BLUE, "#1a222c", ORANGE]).clamp(true);
      const cells = [];
      for (let f = 0; f < NF; f++) for (let r = 0; r < NR; r++) for (let c = 0; c < NC; c++) cells.push({ f, r, c });
      const px = (d) => X0 + (d.f % COLS) * (TW + GX) + d.c * CW;
      const py = (d) => Y0 + Math.floor(d.f / COLS) * (TH + GY) + d.r * CH;

      for (let f = 0; f < NF; f++) {
        g.append("rect").attr("x", X0 + (f % COLS) * (TW + GX) - 3).attr("y", Y0 + Math.floor(f / COLS) * (TH + GY) - 3)
          .attr("width", TW + 6).attr("height", TH + 6).attr("fill", "none").attr("stroke", GRID).attr("stroke-width", 2);
      }
      const layer = (cls) => g.append("g").attr("class", cls).selectAll("rect").data(cells).join("rect")
        .attr("x", px).attr("y", py).attr("width", CW).attr("height", CH).attr("shape-rendering", "crispEdges");
      const prevR = layer("prev"), curR = layer("cur");
      let shownPrev = -1, shownCur = -1;
      const paint = (sel, k) => sel.attr("fill", (d) => color(layers[k].kernels[d.f][d.r][d.c]));

      // Panneau de droite
      const PX = 1390;
      const counter = g.append("text").attr("x", PX).attr("y", 270).attr("fill", FG).attr("font-size", 56).attr("font-weight", 700);
      const counterSub = g.append("text").attr("x", PX).attr("y", 322).attr("fill", MUTED).attr("font-size", 32);
      const expl = ["Un filtre est une petite grille :", `${NC} cycles de large,`, "une ligne par mesure."];
      expl.forEach((t, i) => g.append("text").attr("x", PX).attr("y", 450 + i * 44).attr("fill", FG).attr("font-size", 32).text(t));
      g.append("text").attr("x", PX).attr("y", 640).attr("fill", MUTED).attr("font-size", 30).text("Couleur = valeur du réglage");
      const defs = g.append("defs");
      const grad = defs.append("linearGradient").attr("id", "evo-grad");
      [[0, BLUE], [0.5, "#1a222c"], [1, ORANGE]].forEach(([o, c]) => grad.append("stop").attr("offset", o).attr("stop-color", c));
      g.append("rect").attr("x", PX).attr("y", 662).attr("width", 380).attr("height", 30).attr("rx", 6).attr("fill", "url(#evo-grad)").attr("stroke", GRID).attr("stroke-width", 2);
      g.append("text").attr("x", PX).attr("y", 730).attr("fill", BLUE).attr("font-size", 28).text("négatif");
      g.append("text").attr("x", PX + 380).attr("y", 730).attr("text-anchor", "end").attr("fill", ORANGE).attr("font-size", 28).text("positif");

      const n = layers.length;
      return {
        dur: 18, refs: [...layers],
        title: "Ce qui change : les filtres", subtitle: "",
        captions: [[0.6, 17.2, "Les valeurs de chaque filtre sont ajustées à chaque passage sur les données."]],
        update(u) {
          const { k, fade } = stateAt(seg(u, 3.0, 15.0, d3.easeLinear), n);
          const kPrev = Math.max(0, k - 1);
          if (kPrev !== shownPrev) { paint(prevR, kPrev); shownPrev = kPrev; }
          if (k !== shownCur) { paint(curR, k); shownCur = k; }
          curR.attr("opacity", k === 0 ? 1 : fade);                    // fondu enchaîné entre deux états réels
          const shown = k > 0 && fade < 0.5 ? k - 1 : k;
          const ep = layers[shown].epoch;
          counter.text(ep === 0 ? "Au départ" : `Après ${ep} passage${ep > 1 ? "s" : ""}`);
          counterSub.text(ep === 0 ? "valeurs tirées au hasard" : "sur toutes les données");
        },
      };
    }

    // ---------------------------------------------------------------- scène 3 : ce qui change, les prédictions
    function scenePred(g) {
      const P = { x0: 300, x1: 1620, y0: 260, y1: 790 };
      const cyc = probe.end_cycle;
      const sx = d3.scaleLinear().domain(d3.extent(cyc)).range([P.x0 + 10, P.x1 - 10]);
      const sy = d3.scaleLinear().domain([0, d3.max([...probe.true, ...preds.flatMap((p) => p.pred)]) * 1.05]).range([P.y1, P.y0]);
      baseline(g, P.x0, P.x1, P.y1 + 16);
      g.append("text").attr("x", (P.x0 + P.x1) / 2).attr("y", P.y1 + 76).attr("text-anchor", "middle").attr("fill", MUTED).attr("font-size", 32).text("vie du moteur  →");
      rotLabel(g, P.x0 - 50, (P.y0 + P.y1) / 2, "durée restante (cycles)").attr("font-size", 32);
      const line = (arr) => d3.line().x((d, i) => sx(cyc[i])).y((d) => sy(d))(arr);
      g.append("path").attr("d", line(probe.true)).attr("fill", "none").attr("stroke", "#c8d0da").attr("stroke-width", 6).attr("stroke-dasharray", "4 12").attr("stroke-linecap", "round");
      const prev = g.append("path").attr("fill", "none").attr("stroke", GREEN).attr("stroke-width", 6).attr("stroke-linejoin", "round");
      const cur = g.append("path").attr("fill", "none").attr("stroke", GREEN).attr("stroke-width", 8).attr("stroke-linejoin", "round");
      const lab = g.append("text").attr("x", P.x1).attr("y", P.y0 - 6).attr("text-anchor", "end").attr("fill", FG).attr("font-size", 40).attr("font-weight", 700);
      const lg = g.append("g").attr("transform", `translate(${P.x0},${P.y0 - 30})`);
      lg.append("line").attr("x2", 56).attr("stroke", "#c8d0da").attr("stroke-width", 6).attr("stroke-dasharray", "4 12");
      lg.append("text").attr("x", 72).attr("y", 10).attr("fill", FG).attr("font-size", 30).text("la vraie durée restante");
      lg.append("line").attr("x1", 440).attr("x2", 496).attr("stroke", GREEN).attr("stroke-width", 8);
      lg.append("text").attr("x", 512).attr("y", 10).attr("fill", FG).attr("font-size", 30).text("ce que prédit le réseau");
      const n = preds.length;
      return {
        dur: 13, refs: [probe, ...preds],
        title: "Ce qui change : ses prédictions", subtitle: "",
        captions: [[0.6, 12.2, "Avec des filtres qui changent, ses prédictions changent aussi."]],
        update(u) {
          const { k, fade } = stateAt(seg(u, 0.8, 11.0, d3.easeLinear), n);
          cur.attr("d", line(preds[k].pred)).attr("opacity", k === 0 ? 1 : fade);
          prev.attr("d", k > 0 ? line(preds[k - 1].pred) : null).attr("opacity", k > 0 ? 1 - fade : 0);
          lab.text(preds[k].epoch === 0 ? "avant d'apprendre" : `après ${preds[k].epoch} passage${preds[k].epoch > 1 ? "s" : ""}`);
        },
      };
    }

    // ---------------------------------------------------------------- scène 4 : ce qui change, l'erreur
    function sceneLoss(g) {
      const P = { x0: 300, x1: 1620, y0: 260, y1: 790 };
      const nE = epochs.length;
      const sx = d3.scaleLinear().domain([0, nE]).range([P.x0, P.x1]);
      const ymax = d3.max(epochs, (e) => Math.max(e.train_mse, hasVal ? e.val_mse : 0));
      const sy = d3.scaleLinear().domain([0, ymax * 1.08]).range([P.y1, P.y0]);
      baseline(g, P.x0, P.x1, P.y1);
      g.append("line").attr("x1", P.x0).attr("x2", P.x0).attr("y1", P.y0).attr("y2", P.y1).attr("stroke", MUTED).attr("stroke-width", 3);
      g.append("text").attr("x", (P.x0 + P.x1) / 2).attr("y", P.y1 + 66).attr("text-anchor", "middle").attr("fill", MUTED).attr("font-size", 32).text("passages sur toutes les données  →");
      rotLabel(g, P.x0 - 50, (P.y0 + P.y1) / 2, "erreur (plus bas = mieux)").attr("font-size", 32);
      const tr = g.append("path").attr("fill", "none").attr("stroke", BLUE).attr("stroke-width", 8).attr("stroke-linecap", "round");
      const va = g.append("path").attr("fill", "none").attr("stroke", PINK).attr("stroke-width", 8).attr("stroke-linecap", "round");
      const dtr = g.selectAll("circle.t").data(epochs).join("circle").attr("class", "t").attr("r", 9).attr("fill", BLUE).attr("cx", (e) => sx(e.epoch)).attr("cy", (e) => sy(e.train_mse));
      const dva = g.selectAll("circle.v").data(hasVal ? epochs : []).join("circle").attr("class", "v").attr("r", 9).attr("fill", PINK).attr("cx", (e) => sx(e.epoch)).attr("cy", (e) => sy(e.val_mse));
      const lg = g.append("g").attr("transform", `translate(${P.x1 - 560},${P.y0 + 10})`);
      lg.append("circle").attr("r", 10).attr("fill", BLUE); lg.append("text").attr("x", 24).attr("y", 11).attr("fill", FG).attr("font-size", 32).text("sur les données d'entraînement");
      lg.append("circle").attr("cy", 52).attr("r", 10).attr("fill", PINK); lg.append("text").attr("x", 24).attr("y", 63).attr("fill", FG).attr("font-size", 32).text("sur des données jamais vues");
      const lab = g.append("text").attr("x", P.x0 + 30).attr("y", P.y0 + 30).attr("fill", FG).attr("font-size", 40).attr("font-weight", 700);
      return {
        dur: 12, refs: [...epochs],
        title: "Ce qui change : son erreur", subtitle: "",
        captions: [[0.6, 11.2, valRises
          ? "À l'entraînement l'erreur baisse ; sur des données jamais vues, elle remonte."
          : "À chaque passage sur les données, son erreur baisse."]],
        update(u) {
          const k = seg(u, 0.8, 9.0, d3.easeLinear) * nE;
          const shown = epochs.filter((e) => e.epoch <= Math.floor(k + 1e-9));
          const lineOf = (key) => d3.line().x((e) => sx(e.epoch)).y((e) => sy(e[key]))(shown);
          tr.attr("d", shown.length ? lineOf("train_mse") : null);
          va.attr("d", hasVal && shown.length ? lineOf("val_mse") : null);
          dtr.attr("opacity", (e) => (e.epoch <= Math.floor(k + 1e-9) ? 1 : 0));
          dva.attr("opacity", (e) => (e.epoch <= Math.floor(k + 1e-9) ? 1 : 0));
          lab.text(shown.length ? `passage n°${shown.length}` : "");
        },
      };
    }

    const all = [sceneFixed, sceneFilters, scenePred, sceneLoss];
    return { simple: all, tech: all };
  },
});
