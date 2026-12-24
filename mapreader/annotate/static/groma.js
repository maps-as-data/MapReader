// Groma: map-first annotator view (anywidget front end).
// Python holds all state; this view draws it and sends user actions back
// as {kind: ...} messages.

const KEYS_HELP = [
  ["drag", "pan"],
  ["wheel", "zoom"],
  ["click", "focus patch"],
  ["shift-drag", "paint selection"],
  ["alt-drag", "box selection"],
  ["1-9", "label selection"],
  ["a", "accept suggestions in selection"],
  ["A", "accept all in view \u2265 threshold"],
  ["n", "next uncertain patch"],
  ["arrows", "move focus"],
  ["0 / \u232b", "clear label"],
  ["u", "mark unsure / not unsure"],
  ["c", "write a note"],
  ["e", "pin as codebook example"],
  ["z", "undo"],
  ["f", "fit sheet"],
  ["h", "hide/show overlay"],
  ["r", "review sheet / map"],
  ["[ ]", "previous / next page (review)"],
  ["enter", "show on map (review)"],
  ["esc", "clear selection"],
  ["?", "welcome / help"],
];

function rgba(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}

function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const child of children) {
    node.append(child instanceof Node ? child : document.createTextNode(child));
  }
  return node;
}

function render({ model, el }) {
  // ---- layout ---------------------------------------------------------
  const root = h("div", { class: "groma", tabindex: "0", "data-lm-suppress-shortcuts": "true" });
  const parentSelect = h("select", { class: "groma-parent", title: "Parent image" });
  const chips = h("div", { class: "groma-chips" });
  const modeSuggest = h("button", { class: "groma-seg", "data-mode": "suggest" }, "Suggest");
  const modeBlind = h("button", { class: "groma-seg", "data-mode": "blind" }, "Blind");
  const threshold = h("input", { type: "range", min: "0.5", max: "1", step: "0.01" });
  const thresholdValue = h("span", { class: "groma-threshold-value" });
  const acceptView = h("button", { class: "groma-btn groma-primary", title: "Accept every suggestion in view at or above the threshold (A)" });
  const nextButton = h("button", { class: "groma-btn", title: "Jump to the patch augur is least sure about (n)" }, "Next \u2192");
  const undoButton = h("button", { class: "groma-btn", title: "Undo (z)" }, "Undo");
  const gear = h("button", { class: "groma-btn groma-gear", title: "Settings" }, "\u2699");
  const helpButton = h("button", { class: "groma-btn", title: "Welcome and help (?)" }, "?");
  const viewMap = h("button", { class: "groma-seg on" }, "Map");
  const viewReview = h("button", { class: "groma-seg", title: "Check and correct labels in a grid (r)" }, "Review");

  const bar = h(
    "div",
    { class: "groma-bar" },
    h("div", { class: "groma-segs" }, viewMap, viewReview),
    parentSelect,
    chips,
    h("div", { class: "groma-spacer" }),
    h("div", { class: "groma-segs", title: "Blind mode hides suggestions, for evaluation data" }, modeSuggest, modeBlind),
    h("label", { class: "groma-threshold", title: "Confidence needed to accept a suggestion" }, "augur \u2265 ", threshold, thresholdValue),
    acceptView,
    nextButton,
    undoButton,
    helpButton,
    gear,
  );

  const canvas = h("canvas", { class: "groma-canvas" });
  const intro = h(
    "div",
    { class: "groma-intro" },
    h(
      "div",
      { class: "groma-intro-card" },
      h("h3", {}, "Welcome to Groma"),
      h(
        "ol",
        {},
        h("li", {}, "Click the map first, so the keys go to Groma. Drag to move, scroll to zoom."),
        h("li", {}, "Click a square, or hold shift and drag across several, then press a number key (1 is the first label) or click a label above."),
        h("li", {}, "Press n for the next square worth labelling, and z to undo."),
        h("li", {}, "Not sure? Press u to mark it unsure. Press c to write a note on why."),
        h("li", {}, "Once Groma has learned from your labels, faint colours are its suggestions. Check them in Review before trusting them, and use Blind mode for evaluation data."),
      ),
      h("button", { class: "groma-btn groma-primary", onclick: () => closeIntro() }, "Got it"),
    ),
  );
  const stage = h("div", { class: "groma-stage" }, canvas, intro);
  const reviewLabel = h("select", { title: "Label" });
  const reviewShow = h(
    "select",
    { title: "Which patches" },
    ...[
      ["all", "All labelled"],
      ["human", "Labelled by hand"],
      ["accepted", "Accepted suggestions (least sure first)"],
      ["unsure", "Marked unsure"],
      ["notes", "With notes"],
      ["disagree", "Disagreements with other annotators"],
    ].map(([v, t]) => h("option", { value: v }, t)),
  );
  const reviewPrev = h("button", { class: "groma-btn", title: "Previous page ([)" }, "\u2039");
  const reviewNext = h("button", { class: "groma-btn", title: "Next page (])" }, "\u203a");
  const reviewPage = h("span", { class: "groma-muted" });
  const reviewGrid = h("div", { class: "groma-grid" });
  const review = h(
    "div",
    { class: "groma-review" },
    h(
      "div",
      { class: "groma-review-head" },
      reviewLabel,
      reviewShow,
      h("div", { class: "groma-spacer" }),
      h("span", { class: "groma-muted" }, "click to select \u00b7 1\u20139 relabel \u00b7 double-click to show on map"),
      reviewPrev,
      reviewPage,
      reviewNext,
    ),
    reviewGrid,
  );
  const focusImg = h("img", { class: "groma-focus-img", alt: "" });
  const focusInfo = h("div", { class: "groma-focus-info" });
  const unsureButton = h("button", { class: "groma-btn groma-unsure", title: "Mark as unsure (u)" }, "? Unsure");
  const noteBox = h("textarea", { class: "groma-note", rows: "2", placeholder: "Note (c), e.g. why this label" });
  const focusTools = h("div", { class: "groma-focus-tools" }, unsureButton, noteBox);
  const codebook = h("details", { class: "groma-codebook", open: "" });
  const toast = h("div", { class: "groma-toast" });
  const settingsPanel = h("div", { class: "groma-settings" });
  const stats = h("div", { class: "groma-stats" });
  const help = h(
    "details",
    { class: "groma-help" },
    h("summary", {}, "Keys"),
    h("dl", {}, ...KEYS_HELP.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
  );
  const sheet = h("div", { class: "groma-sheet" });
  const sideMain = h(
    "div",
    { class: "groma-side-main" },
    sheet,
    h("div", { class: "groma-focus" }, focusImg, focusInfo, focusTools),
    stats,
    codebook,
    help,
  );
  const side = h("aside", { class: "groma-side" }, sideMain, settingsPanel);
  const progress = h("div", { class: "groma-progress" });
  root.append(bar, h("div", { class: "groma-main" }, stage, review, side), progress, toast);
  el.append(root);

  // ---- view state -----------------------------------------------------
  const ctx = canvas.getContext("2d");
  const image = new Image();
  let view = { scale: 1, x: 0, y: 0 };
  let selection = new Set();
  let drag = null;
  let hover = -1;
  let shownParent = null;
  let overlay = true;
  let reviewing = false;
  let reviewSel = new Set();
  let reviewFocus = -1;
  let settingsOpen = false;

  const get = (name) => model.get(name);
  const cells = () => get("_cells");

  function fit() {
    const [w, h_] = get("_parent_size");
    const { width, height } = stage.getBoundingClientRect();
    if (!w || !h_ || !width || !height) return false;
    const scale = Math.min(width / w, height / h_) * 0.98;
    view = { scale, x: (width - w * scale) / 2, y: (height - h_ * scale) / 2 };
    return true;
  }

  function toParent(px, py) {
    return [(px - view.x) / view.scale, (py - view.y) / view.scale];
  }

  function cellAt(px, py) {
    const [x, y] = toParent(px, py);
    const all = cells();
    for (let i = 0; i < all.length; i++) {
      const c = all[i];
      if (x >= c[0] && x < c[2] && y >= c[1] && y < c[3]) return i;
    }
    return -1;
  }

  function cellsInRect(x0, y0, x1, y1) {
    const [ax, ay] = toParent(Math.min(x0, x1), Math.min(y0, y1));
    const [bx, by] = toParent(Math.max(x0, x1), Math.max(y0, y1));
    const out = [];
    cells().forEach((c, i) => {
      if (c[2] > ax && c[0] < bx && c[3] > ay && c[1] < by) out.push(i);
    });
    return out;
  }

  function cellsInView() {
    const { width, height } = stage.getBoundingClientRect();
    return cellsInRect(0, 0, width, height);
  }

  function centreOn(i) {
    const c = cells()[i];
    if (!c) return;
    const { width, height } = stage.getBoundingClientRect();
    const minScale = 48 / Math.max(c[2] - c[0], 1);
    if (view.scale < minScale) view.scale = minScale;
    view.x = width / 2 - ((c[0] + c[2]) / 2) * view.scale;
    view.y = height / 2 - ((c[1] + c[3]) / 2) * view.scale;
  }

  // ---- drawing --------------------------------------------------------
  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const { width, height } = stage.getBoundingClientRect();
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const [pw, ph] = get("_parent_size");
    if (image.complete && image.naturalWidth) {
      ctx.imageSmoothingEnabled = view.scale < 2;
      ctx.drawImage(image, view.x, view.y, pw * view.scale, ph * view.scale);
    }
    drawTiles(width, height, dpr);

    const colours = get("colours");
    const labels = get("_cell_labels");
    const sources = get("_cell_sources");
    const suggestions = get("_cell_suggestions");
    const flags = get("_cell_flags");
    const notes = get("_cell_notes");
    const thr = get("threshold");
    const suggest = get("mode") === "suggest";
    const focus = get("_focus");
    const st = get("settings");
    const labelAlpha = st.label_opacity ?? 0.38;
    const suggestAlpha = st.suggestion_opacity ?? 0.15;

    const all = cells();
    for (let i = 0; overlay && i < all.length; i++) {
      const c = all[i];
      const x = view.x + c[0] * view.scale;
      const y = view.y + c[1] * view.scale;
      const w = (c[2] - c[0]) * view.scale;
      const hh = (c[3] - c[1]) * view.scale;
      if (x + w < 0 || y + hh < 0 || x > width || y > height) continue;

      const label = labels[i];
      const [k, conf] = suggestions[i] || [-1, 0];
      if (label >= 0) {
        const human = sources[i] !== "accepted";
        ctx.fillStyle = rgba(colours[label], human ? labelAlpha : labelAlpha * 0.63);
        ctx.fillRect(x, y, w, hh);
        if (human && w > 14) {
          // a corner tick marks labels made by hand
          ctx.fillStyle = rgba(colours[label], 0.95);
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(x + Math.min(10, w / 3), y);
          ctx.lineTo(x, y + Math.min(10, w / 3));
          ctx.fill();
        }
      } else if (suggest && k >= 0) {
        ctx.fillStyle = rgba(colours[k], 0.2 * suggestAlpha + 0.8 * suggestAlpha * conf);
        ctx.fillRect(x, y, w, hh);
        if (conf >= thr && w > 32) {
          ctx.setLineDash([4, 3]);
          ctx.strokeStyle = rgba(colours[k], 0.9);
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x + 1.5, y + 1.5, w - 3, hh - 3);
          ctx.setLineDash([]);
        }
      }
      if (flags[i]) {
        // "unsure": a question mark badge (a dot when zoomed out)
        const r = Math.max(2.5, Math.min(8, w / 6));
        const cx = x + w - r - 2;
        const cy = y + r + 2;
        ctx.fillStyle = "#111111";
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, 2 * Math.PI);
        ctx.fill();
        if (r >= 6) {
          ctx.fillStyle = "#ffffff";
          ctx.font = `bold ${Math.round(r * 1.5)}px system-ui, sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("?", cx, cy + 0.5);
        }
      }
      if (notes[i] && w > 10) {
        // a note: folded corner at the bottom right
        const f = Math.min(10, w / 4);
        ctx.fillStyle = "rgba(17,17,17,0.75)";
        ctx.beginPath();
        ctx.moveTo(x + w, y + hh - f);
        ctx.lineTo(x + w, y + hh);
        ctx.lineTo(x + w - f, y + hh);
        ctx.fill();
      }
      if (st.grid !== false && w > 24) {
        ctx.strokeStyle = "rgba(40,30,20,0.1)";
        ctx.lineWidth = 1;
        ctx.strokeRect(x, y, w, hh);
      }
    }

    // selection, hover and focus on top
    ctx.lineWidth = 2;
    for (const i of selection) {
      const c = all[i];
      if (!c) continue;
      const x = view.x + c[0] * view.scale;
      const y = view.y + c[1] * view.scale;
      const w = (c[2] - c[0]) * view.scale;
      const hh = (c[3] - c[1]) * view.scale;
      ctx.fillStyle = "rgba(255,255,255,0.28)";
      ctx.fillRect(x, y, w, hh);
      ctx.strokeStyle = "rgba(20,20,30,0.85)";
      ctx.strokeRect(x + 1, y + 1, w - 2, hh - 2);
    }
    const ring = (i, colour, width_) => {
      const c = all[i];
      if (!c) return;
      ctx.strokeStyle = colour;
      ctx.lineWidth = width_;
      ctx.strokeRect(
        view.x + c[0] * view.scale - 1,
        view.y + c[1] * view.scale - 1,
        (c[2] - c[0]) * view.scale + 2,
        (c[3] - c[1]) * view.scale + 2,
      );
    };
    if (hover >= 0 && hover !== focus) ring(hover, "rgba(20,20,30,0.5)", 1.5);
    if (focus >= 0) {
      // black and white double ring: visible on any label colour
      ring(focus, "#ffffff", 5);
      ring(focus, "#111111", 2.5);
    }

    if (drag && drag.kind === "box") {
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "rgba(20,20,30,0.9)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(drag.x0, drag.y0, drag.x - drag.x0, drag.y - drag.y0);
      ctx.setLineDash([]);
    }
  }

  // ---- IIIF tiles -----------------------------------------------------
  // With a IIIF source the overview is only the first layer: tiles at the detail
  // the zoom needs are drawn over it, coarser ones standing in while finer ones load.
  const TILE_CACHE = 160; // decoded tiles kept, about 1 MB each
  const TILE_CONCURRENT = 4; // as IIIFImage in Python: at most 4 requests at a time
  const TILE_INTERVAL = 100; // and at least 0.1 s between the start of two
  const tiles = new Map(); // url -> { img, ok, failed }, least recently used first
  let tileQueue = [];
  let tileInFlight = 0;
  let tileLast = 0;
  let tileTimer = 0;

  function tileUrl(t, x, y, w, h, s) {
    // the same URLs as IIIFImage in Python, so server caches are shared
    let size;
    if (s === 1) size = t.version === 3 ? "max" : "full";
    else if (t.version === 3) size = `${Math.ceil(w / s)},${Math.ceil(h / s)}`;
    else size = `${Math.ceil(w / s)},`;
    return `${t.id}/${x},${y},${w},${h}/${size}/0/default.jpg`;
  }

  function pumpTiles() {
    clearTimeout(tileTimer);
    tileTimer = 0;
    while (tileInFlight < TILE_CONCURRENT && tileQueue.length) {
      const wait = tileLast + TILE_INTERVAL - performance.now();
      if (wait > 0) {
        tileTimer = setTimeout(pumpTiles, wait);
        return;
      }
      const url = tileQueue.shift();
      if (tiles.has(url)) continue;
      const entry = { img: new Image(), ok: false, failed: false };
      tiles.set(url, entry);
      tileInFlight++;
      tileLast = performance.now();
      entry.img.onload = () => { entry.ok = true; tileInFlight--; pumpTiles(); redraw(); };
      entry.img.onerror = () => { entry.failed = true; tileInFlight--; pumpTiles(); };
      entry.img.src = url;
    }
    // forget the least recently used tiles that are done loading
    for (const [url, entry] of tiles) {
      if (tiles.size <= TILE_CACHE) break;
      if (entry.ok || entry.failed) tiles.delete(url);
    }
  }

  function drawTiles(width, height, dpr) {
    const t = get("_tiles");
    if (!t || !t.id) return;
    // full-size pixels per overview pixel, and per screen pixel now
    const overviewFactor = image.naturalWidth ? t.width / image.naturalWidth : Infinity;
    const want = 1 / (view.scale * dpr);
    let target = t.scales[0];
    for (const s of t.scales) if (s <= want) target = s;
    if (target >= overviewFactor) {
      tileQueue = [];
      return;
    }
    // the part of the image in view, in full-size pixels
    const x0 = Math.max(0, -view.x / view.scale);
    const y0 = Math.max(0, -view.y / view.scale);
    const x1 = Math.min(t.width, (width - view.x) / view.scale);
    const y1 = Math.min(t.height, (height - view.y) / view.scale);
    if (x1 <= x0 || y1 <= y0) return;

    const missing = [];
    const levels = t.scales.filter((s) => s >= target && s < overviewFactor).sort((a, b) => b - a);
    for (const s of levels) {
      // coarse to fine, so finer tiles cover coarser ones
      const stepX = t.tile_width * s;
      const stepY = t.tile_height * s;
      ctx.imageSmoothingEnabled = view.scale * s < 2;
      for (let row = Math.floor(y0 / stepY); row * stepY < y1; row++) {
        for (let col = Math.floor(x0 / stepX); col * stepX < x1; col++) {
          const x = col * stepX;
          const y = row * stepY;
          const w = Math.min(stepX, t.width - x);
          const h_ = Math.min(stepY, t.height - y);
          const url = tileUrl(t, x, y, w, h_, s);
          const entry = tiles.get(url);
          if (entry && entry.ok) {
            tiles.delete(url);
            tiles.set(url, entry);
            // whole screen pixels, so neighbouring tiles leave no seams
            const sx = Math.floor(view.x + x * view.scale);
            const sy = Math.floor(view.y + y * view.scale);
            const ex = Math.ceil(view.x + (x + w) * view.scale);
            const ey = Math.ceil(view.y + (y + h_) * view.scale);
            ctx.drawImage(entry.img, sx, sy, ex - sx, ey - sy);
          } else if (s === target && !entry) {
            const dx = x + w / 2 - (x0 + x1) / 2;
            const dy = y + h_ / 2 - (y0 + y1) / 2;
            missing.push([url, dx * dx + dy * dy]);
          }
        }
      }
    }
    // load the middle of the view first; tiles no longer in view are dropped
    tileQueue = missing.sort((a, b) => a[1] - b[1]).map((m) => m[0]);
    pumpTiles();
  }

  let frame = 0;
  function redraw() {
    if (!frame) frame = requestAnimationFrame(() => { frame = 0; draw(); });
  }

  // ---- panels ---------------------------------------------------------
  function renderBar() {
    const ids = get("parent_ids");
    if (parentSelect.options.length !== ids.length) {
      parentSelect.replaceChildren(...ids.map((id) => h("option", { value: id }, id)));
    }
    parentSelect.value = get("parent_id");
    parentSelect.style.display = ids.length > 1 ? "" : "none";

    const st = get("_stats");
    const colours = get("colours");
    chips.replaceChildren(
      ...get("labels").map((label, i) =>
        h(
          "button",
          { class: "groma-chip", title: `Label selection as ${label} (${i + 1})`, onclick: () => sendLabel(i) },
          h("kbd", {}, String(i + 1)),
          h("span", { class: "groma-swatch", style: `background:${colours[i]}` }),
          label,
          h("span", { class: "groma-count" }, String((st.per_label || [])[i] ?? 0)),
        ),
      ),
    );

    const mode = get("mode");
    modeSuggest.classList.toggle("on", mode === "suggest");
    modeBlind.classList.toggle("on", mode === "blind");
    threshold.value = get("threshold");
    thresholdValue.textContent = Number(get("threshold")).toFixed(2);
    const suggest = mode === "suggest";
    threshold.disabled = !suggest;
    acceptView.disabled = !suggest || !st.acceptable;
    acceptView.textContent = `Accept in view`;
    nextButton.textContent = suggest
      ? "Next uncertain \u2192"
      : st.blind_sample ? "Next in blind sample \u2192" : "Next random \u2192";
  }

  function renderSide() {
    const info = get("_focus_info");
    const src = get("_focus_image");
    focusImg.style.visibility = src ? "visible" : "hidden";
    if (src) focusImg.src = src;
    const focus = get("_focus");
    const labels = get("labels");
    const colours = get("colours");
    const lbl = focus >= 0 ? get("_cell_labels")[focus] : -1;
    const rows = [];
    if (info.id) {
      rows.push(h("div", { class: "groma-id", title: info.id }, info.id));
      rows.push(
        h(
          "div",
          {},
          lbl >= 0
            ? h("span", { class: "groma-pill", style: `background:${rgba(colours[lbl], 0.85)}` }, labels[lbl])
            : h("span", { class: "groma-muted" }, "unlabelled"),
          info.source ? h("span", { class: "groma-muted" }, ` \u00b7 ${info.source.replace("_", " ")}`) : "",
        ),
      );
      if (info.suggested !== undefined) {
        rows.push(
          h("div", { class: "groma-augur" }, "augur: ", h("b", {}, info.suggested), ` ${Math.round(info.confidence * 100)}%`),
        );
      }
      if (info.lat !== undefined) {
        const lat = `${Math.abs(info.lat).toFixed(4)}\u00b0 ${info.lat >= 0 ? "N" : "S"}`;
        const lon = `${Math.abs(info.lon).toFixed(4)}\u00b0 ${info.lon >= 0 ? "E" : "W"}`;
        rows.push(
          h(
            "div",
            { class: "groma-place" },
            h("span", { class: "groma-muted" }, `${lat}, ${lon}`),
            ...(info.links || []).flatMap(([name, url]) => [
              h("br"),
              h("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, `${name} \u2197`),
            ]),
          ),
        );
      }
    } else {
      rows.push(h("div", { class: "groma-muted" }, "Click a patch, or press n."));
    }
    focusInfo.replaceChildren(...rows);
    focusTools.style.display = info.id ? "" : "none";
    unsureButton.classList.toggle("on", !!info.unsure);
    if (document.activeElement !== noteBox) noteBox.value = info.note || "";
    renderCodebook(lbl >= 0 ? lbl : info.suggested !== undefined ? labels.indexOf(info.suggested) : -1);

    const st = get("_stats");
    const suggest = get("mode") === "suggest";
    stats.replaceChildren(
      h("div", {}, h("b", {}, `${st.labelled ?? 0}`), ` / ${st.total ?? 0} labelled`),
      h("div", { class: "groma-muted" }, `${st.human ?? 0} by hand \u00b7 ${st.accepted ?? 0} accepted`),
      suggest
        ? h(
            "div",
            { class: "groma-muted" },
            st.model_version
              ? `augur v${st.model_version}: ${st.acceptable} ready \u2265 ${Number(get("threshold")).toFixed(2)}`
              : "augur: needs two labels with two examples each",
          )
        : h("div", { class: "groma-muted" }, "blind mode: suggestions hidden"),
      st.blind_sample
        ? h("div", {}, h("b", {}, "Blind sample: "), `${st.blind_sample[0]} / ${st.blind_sample[1]} done`)
        : "",
    );

    const total = st.total || 1;
    const human = (100 * (st.human || 0)) / total;
    const accepted = (100 * (st.accepted || 0)) / total;
    progress.replaceChildren(
      h("div", { class: "groma-progress-human", style: `width:${human}%` }),
      h("div", { class: "groma-progress-accepted", style: `width:${accepted}%` }),
    );
  }

  function renderSheet() {
    const info = get("_sheet");
    if (!info.id) {
      sheet.replaceChildren();
      return;
    }
    sheet.replaceChildren(
      h("div", { class: "groma-sheet-id", title: info.id }, info.id),
      ...info.fields.map(([k, v]) => h("div", { class: "groma-muted" }, `${k}: ${v}`)),
      info.url ? h("a", { href: info.url, target: "_blank", rel: "noopener noreferrer" }, "Source \u2197") : "",
    );
  }

  function renderCodebook(current) {
    const entries = get("_codebook");
    const labels = get("labels");
    const colours = get("colours");
    const filled = entries.some((e) => e.description || e.examples.length);
    codebook.replaceChildren(
      h("summary", {}, "Codebook"),
      ...(filled
        ? labels.map((label, i) =>
            h(
              "div",
              { class: `groma-entry${i === current ? " on" : ""}` },
              h("div", { class: "groma-entry-head" },
                h("span", { class: "groma-swatch", style: `background:${colours[i]}` }), h("b", {}, label)),
              entries[i].description ? h("div", { class: "groma-entry-text" }, entries[i].description) : "",
              h(
                "div",
                { class: "groma-examples" },
                ...entries[i].examples.map((ex) =>
                  h("img", { src: ex.thumb, title: `${ex.id} (click to show)`, onclick: () => model.send({ kind: "goto", id: ex.id }) }),
                ),
              ),
            ),
          )
        : [h("div", { class: "groma-muted" }, "No definitions yet. Pass codebook= to Groma, or pin examples with e.")]),
    );
  }

  const BACKGROUNDS = { paper: "#e9e3d6", grey: "#8a8a8a", dark: "#161514" };
  const TEXT_SIZES = { small: "12px", medium: "13px", large: "15px" };

  function applySettings() {
    const st = get("settings");
    root.dataset.theme = st.theme || "light";
    root.style.height = `${st.height || 640}px`;
    root.style.fontSize = TEXT_SIZES[st.text_size] || TEXT_SIZES.medium;
    stage.style.background = BACKGROUNDS[st.background] || BACKGROUNDS.paper;
  }

  function changeSetting(key, value) {
    model.set("settings", { ...get("settings"), [key]: value });
    model.save_changes();
  }

  function renderSettings() {
    sideMain.style.display = settingsOpen ? "none" : "";
    settingsPanel.style.display = settingsOpen ? "" : "none";
    gear.classList.toggle("on", settingsOpen);
    if (!settingsOpen) return;
    const st = get("settings");
    const labels = get("labels");
    const colours = get("colours");
    const row = (title, control) => h("label", { class: "groma-setting" }, h("span", {}, title), control);
    const select = (key, options) => {
      const el = h("select", {}, ...options.map(([v, t]) => h("option", { value: v }, t)));
      el.value = st[key];
      el.addEventListener("change", () => changeSetting(key, el.value));
      return el;
    };
    const range = (key, min, max, step) => {
      const el = h("input", { type: "range", min, max, step });
      el.value = st[key];
      el.addEventListener("input", () => changeSetting(key, Number(el.value)));
      return el;
    };
    const grid = h("input", { type: "checkbox" });
    grid.checked = st.grid !== false;
    grid.addEventListener("change", () => changeSetting("grid", grid.checked));
    const height = h("input", { type: "number", min: "360", max: "2000", step: "20" });
    height.value = st.height;
    height.addEventListener("change", () => changeSetting("height", Math.max(360, Number(height.value) || 640)));

    settingsPanel.replaceChildren(
      h("div", { class: "groma-settings-head" }, h("b", {}, "Settings"), h("button", { class: "groma-btn", onclick: () => toggleSettings(false) }, "Done")),
      h("div", { class: "groma-settings-group" }, "Label colours"),
      ...labels.map((label, i) => {
        const el = h("input", { type: "color" });
        el.value = colours[i];
        el.addEventListener("change", () => changeSetting("colours", { ...st.colours, [label]: el.value }));
        return row(label, el);
      }),
      h("div", { class: "groma-settings-group" }, "Map"),
      row("Label opacity", range("label_opacity", "0.1", "0.8", "0.02")),
      row("Suggestion opacity", range("suggestion_opacity", "0.05", "0.5", "0.01")),
      row("Grid lines", grid),
      row("Background", select("background", [["paper", "Paper"], ["grey", "Grey"], ["dark", "Dark"]])),
      h("div", { class: "groma-settings-group" }, "Display"),
      row("Theme", select("theme", [["light", "Light"], ["dark", "Dark"]])),
      row("Text size", select("text_size", [["small", "Small"], ["medium", "Medium"], ["large", "Large"]])),
      row("Height (px)", height),
      h(
        "button",
        {
          class: "groma-btn groma-reset",
          onclick: () => {
            model.set("settings", { ...DEFAULT_SETTINGS, seen_intro: true });
            model.save_changes();
          },
        },
        "Reset to defaults",
      ),
      h("div", { class: "groma-muted groma-settings-note" }, `Saved for you in ${model.get("_settings_path") || "~/.config/mapreader/groma.json"}`),
    );
  }

  const DEFAULT_SETTINGS = {
    colours: {}, label_opacity: 0.38, suggestion_opacity: 0.15, grid: true,
    background: "paper", theme: "light", text_size: "medium", height: 640,
  };

  function closeIntro() {
    intro.style.display = "none";
    if (!get("settings").seen_intro) changeSetting("seen_intro", true);
    root.focus({ preventScroll: true });
  }

  function openIntro() {
    if (reviewing) setReviewing(false);
    intro.style.display = "";
  }

  function toggleSettings(on = !settingsOpen) {
    settingsOpen = on;
    renderSettings();
  }

  let toastTimer = 0;
  function showToast(text) {
    toast.textContent = text;
    toast.classList.add("on");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("on"), 2600);
  }

  // ---- actions --------------------------------------------------------
  function targets() {
    if (reviewing) {
      if (reviewSel.size) return [...reviewSel];
      return reviewFocus >= 0 ? [reviewFocus] : [];
    }
    if (selection.size) return [...selection];
    const focus = get("_focus");
    return focus >= 0 ? [focus] : [];
  }

  // the review sheet addresses patches by row (across sheets), the map by cell
  const addressed = (items) => (reviewing ? { rows: items } : { cells: items });

  function afterAction(sent) {
    if (reviewing) {
      // keep the selection, so a mistake can be fixed with another key
      renderReview();
      return;
    }
    // labelling the patch "next" brought up moves straight on to the next one
    const query = get("_query");
    const flow = query >= 0 && sent.length === 1 && sent[0] === query;
    selection.clear();
    if (flow) model.send({ kind: "next" });
    redraw();
  }

  function sendAction(kind, extra = {}, items = targets()) {
    if (!items.length) return;
    model.send({ kind, ...addressed(items), ...extra });
    afterAction(items);
  }

  const sendLabel = (i) => sendAction("label", { label: i });
  const sendClear = () => sendAction("clear");
  const sendAccept = (items) => sendAction("accept", {}, items);
  const sendFlag = () => sendAction("flag");

  // ---- review sheet -----------------------------------------------------
  function requestReview(page = 0) {
    model.send({ kind: "review", label: Number(reviewLabel.value), show: reviewShow.value, page });
  }

  function setReviewing(on) {
    reviewing = on;
    viewMap.classList.toggle("on", !on);
    viewReview.classList.toggle("on", on);
    stage.style.display = on ? "none" : "";
    review.style.display = on ? "" : "none";
    if (on) {
      reviewSel.clear();
      reviewFocus = -1;
      requestReview(0);
    } else {
      model.send({ kind: "close_review" });
      redraw();
    }
    root.focus({ preventScroll: true });
  }

  function renderReview() {
    const rv = get("_review");
    const labels = get("labels");
    const colours = get("colours");
    if (reviewLabel.options.length !== labels.length + 1) {
      reviewLabel.replaceChildren(
        h("option", { value: "-1" }, "All labels"),
        ...labels.map((l, i) => h("option", { value: String(i) }, l)),
      );
    }
    if (!rv.items) {
      reviewGrid.replaceChildren();
      return;
    }
    reviewLabel.value = String(rv.label);
    reviewShow.value = rv.show;
    reviewPage.textContent = `${rv.total ? rv.page + 1 : 0} / ${rv.total ? rv.pages : 0} \u00b7 ${rv.total} patches`;
    reviewPrev.disabled = rv.page <= 0;
    reviewNext.disabled = rv.page >= rv.pages - 1;
    if (!rv.items.length) {
      reviewGrid.replaceChildren(h("div", { class: "groma-muted groma-empty" }, "Nothing to review here."));
      return;
    }
    reviewGrid.replaceChildren(
      ...rv.items.map((item) => {
        const badges = [];
        if (item.source === "accepted") {
          badges.push(h("span", { class: "groma-badge", title: "accepted suggestion" }, `A ${Math.round((item.confidence || 0) * 100)}%`));
        }
        if (item.unsure) badges.push(h("span", { class: "groma-badge", title: "marked unsure" }, "?"));
        if (item.note) badges.push(h("span", { class: "groma-badge", title: item.note }, "\u270e"));
        const tile = h(
          "div",
          {
            class: `groma-tile${reviewSel.has(item.row) ? " selected" : ""}${reviewFocus === item.row ? " focus" : ""}`,
            title: item.id,
            "data-row": String(item.row),
          },
          h("img", { src: item.thumb, alt: "" }),
          h("div", { class: "groma-badges" }, ...badges),
          h(
            "div",
            { class: "groma-tile-label", style: item.label >= 0 ? `border-color:${colours[item.label]}` : "" },
            item.label >= 0 ? labels[item.label] : "unlabelled",
          ),
          item.others ? h("div", { class: "groma-tile-others", title: item.others }, item.others) : "",
        );
        tile.addEventListener("click", (e) => clickTile(item.row, e));
        tile.addEventListener("dblclick", () => showOnMap(item.id));
        return tile;
      }),
    );
  }

  function reviewRows() {
    return (get("_review").items || []).map((it) => it.row);
  }

  function clickTile(row, e) {
    root.focus({ preventScroll: true });
    if (e.shiftKey && reviewFocus >= 0) {
      const rows = reviewRows();
      const [a, b] = [rows.indexOf(reviewFocus), rows.indexOf(row)].sort((x, y) => x - y);
      rows.slice(a, b + 1).forEach((r) => reviewSel.add(r));
    } else if (reviewSel.has(row)) {
      reviewSel.delete(row);
    } else {
      reviewSel.add(row);
    }
    reviewFocus = row;
    renderReview();
  }

  function moveReviewFocus(step) {
    const rows = reviewRows();
    if (!rows.length) return;
    const i = Math.max(0, rows.indexOf(reviewFocus));
    const tiles = reviewGrid.querySelectorAll(".groma-tile");
    let perRow = 1;
    while (perRow < tiles.length && tiles[perRow].offsetTop === tiles[0].offsetTop) perRow++;
    const delta = { left: -1, right: 1, up: -perRow, down: perRow }[step];
    reviewFocus = rows[Math.min(rows.length - 1, Math.max(0, i + delta))];
    reviewSel.clear();
    renderReview();
    reviewGrid.querySelector(".groma-tile.focus")?.scrollIntoView({ block: "nearest" });
  }

  function showOnMap(id) {
    setReviewing(false);
    model.send({ kind: "goto", id });
  }

  function saveNote() {
    const focus = get("_focus");
    if (focus >= 0 && noteBox.value !== (get("_focus_info").note || "")) {
      model.send({ kind: "note", cell: focus, text: noteBox.value });
    }
  }

  function focusCell(i) {
    if (i < 0) return;
    model.send({ kind: "focus", cell: i });
  }

  function moveFocus(dx, dy) {
    const all = cells();
    const focus = get("_focus");
    if (focus < 0) return;
    const c = all[focus];
    const tx = (c[0] + c[2]) / 2 + dx * (c[2] - c[0]);
    const ty = (c[1] + c[3]) / 2 + dy * (c[3] - c[1]);
    const i = all.findIndex((d) => tx >= d[0] && tx < d[2] && ty >= d[1] && ty < d[3]);
    if (i >= 0) {
      selection.clear();
      focusCell(i);
    }
  }

  // ---- events ---------------------------------------------------------
  function local(e) {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  canvas.addEventListener("pointerdown", (e) => {
    root.focus({ preventScroll: true });
    canvas.setPointerCapture(e.pointerId);
    const [x, y] = local(e);
    if (e.shiftKey) {
      drag = { kind: "paint", x0: x, y0: y, x, y };
      const i = cellAt(x, y);
      if (i >= 0) selection.add(i);
    } else if (e.altKey) {
      drag = { kind: "box", x0: x, y0: y, x, y };
    } else {
      drag = { kind: "pan", x0: x, y0: y, x, y, vx: view.x, vy: view.y, moved: false };
    }
    redraw();
  });

  canvas.addEventListener("pointermove", (e) => {
    const [x, y] = local(e);
    hover = cellAt(x, y);
    if (drag) {
      drag.x = x;
      drag.y = y;
      if (drag.kind === "pan") {
        if (Math.hypot(x - drag.x0, y - drag.y0) > 3) drag.moved = true;
        view.x = drag.vx + (x - drag.x0);
        view.y = drag.vy + (y - drag.y0);
      } else if (drag.kind === "paint" && hover >= 0) {
        selection.add(hover);
      }
    }
    redraw();
  });

  canvas.addEventListener("pointerup", (e) => {
    const [x, y] = local(e);
    if (drag && drag.kind === "pan" && !drag.moved) {
      const i = cellAt(x, y);
      selection.clear();
      focusCell(i);
    } else if (drag && drag.kind === "box") {
      for (const i of cellsInRect(drag.x0, drag.y0, x, y)) selection.add(i);
    }
    drag = null;
    redraw();
  });

  canvas.addEventListener("pointerleave", () => {
    hover = -1;
    redraw();
  });

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const [x, y] = local(e);
      const factor = Math.exp(-e.deltaY * 0.0015);
      const scale = Math.min(Math.max(view.scale * factor, 0.02), 40);
      view.x = x - ((x - view.x) * scale) / view.scale;
      view.y = y - ((y - view.y) * scale) / view.scale;
      view.scale = scale;
      redraw();
    },
    { passive: false },
  );

  root.addEventListener("keydown", (e) => {
    if (e.target === noteBox) {
      // Enter saves the note and returns to the map; shift-Enter adds a line
      if ((e.key === "Enter" && !e.shiftKey) || e.key === "Escape") {
        e.preventDefault();
        saveNote();
        root.focus({ preventScroll: true });
      }
      e.stopPropagation();
      return;
    }
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (e.ctrlKey || e.metaKey) return;
    const labels = get("labels");
    let handled = true;
    if (reviewing) {
      const rv = get("_review");
      if (/^[1-9]$/.test(e.key) && Number(e.key) <= labels.length) sendLabel(Number(e.key) - 1);
      else if (e.key === "0" || e.key === "Backspace" || e.key === "Delete") sendClear();
      else if (e.key === "u") sendFlag();
      else if (e.key === "z") model.send({ kind: "undo" });
      else if (e.key === "r") setReviewing(false);
      else if (e.key === "]" && rv.page < rv.pages - 1) { reviewSel.clear(); requestReview(rv.page + 1); }
      else if (e.key === "[" && rv.page > 0) { reviewSel.clear(); requestReview(rv.page - 1); }
      else if (e.key === "Enter" && reviewFocus >= 0) showOnMap((rv.items.find((it) => it.row === reviewFocus) || {}).id);
      else if (e.key === "Escape") { reviewSel.clear(); renderReview(); }
      else if (e.key === "ArrowLeft") moveReviewFocus("left");
      else if (e.key === "ArrowRight") moveReviewFocus("right");
      else if (e.key === "ArrowUp") moveReviewFocus("up");
      else if (e.key === "ArrowDown") moveReviewFocus("down");
      else handled = false;
    } else if (e.key === "?") {
      if (intro.style.display === "none") openIntro();
      else closeIntro();
    } else if (intro.style.display !== "none" && (e.key === "Escape" || e.key === "Enter")) closeIntro();
    else if (e.key === "r") setReviewing(true);
    else if (/^[1-9]$/.test(e.key) && Number(e.key) <= labels.length) sendLabel(Number(e.key) - 1);
    else if (e.key === "0" || e.key === "Backspace" || e.key === "Delete") sendClear();
    else if (e.key === "a") sendAccept(targets());
    else if (e.key === "A") sendAccept(cellsInView());
    else if (e.key === "n") model.send({ kind: "next" });
    else if (e.key === "u") sendFlag();
    else if (e.key === "c" && get("_focus") >= 0) noteBox.focus();
    else if (e.key === "e" && get("_focus") >= 0) model.send({ kind: "example", cell: get("_focus") });
    else if (e.key === "z") model.send({ kind: "undo" });
    else if (e.key === "f") { fit(); redraw(); }
    else if (e.key === "h") { overlay = !overlay; redraw(); }
    else if (e.key === "Escape") { selection.clear(); redraw(); }
    else if (e.key === "ArrowLeft") moveFocus(-1, 0);
    else if (e.key === "ArrowRight") moveFocus(1, 0);
    else if (e.key === "ArrowUp") moveFocus(0, -1);
    else if (e.key === "ArrowDown") moveFocus(0, 1);
    else handled = false;
    if (handled) {
      // keep Jupyter's own shortcuts (a, z, 1-6...) from firing
      e.preventDefault();
      e.stopPropagation();
    }
  });

  parentSelect.addEventListener("change", () => model.send({ kind: "parent", id: parentSelect.value }));
  viewMap.addEventListener("click", () => reviewing && setReviewing(false));
  viewReview.addEventListener("click", () => !reviewing && setReviewing(true));
  reviewLabel.addEventListener("change", () => { reviewSel.clear(); requestReview(0); });
  reviewShow.addEventListener("change", () => { reviewSel.clear(); requestReview(0); });
  reviewPrev.addEventListener("click", () => { reviewSel.clear(); requestReview(get("_review").page - 1); });
  reviewNext.addEventListener("click", () => { reviewSel.clear(); requestReview(get("_review").page + 1); });
  for (const button of [modeSuggest, modeBlind]) {
    button.addEventListener("click", () => model.send({ kind: "mode", mode: button.dataset.mode }));
  }
  threshold.addEventListener("input", () => {
    model.set("threshold", Number(threshold.value));
    model.save_changes();
    thresholdValue.textContent = Number(threshold.value).toFixed(2);
    redraw();
  });
  acceptView.addEventListener("click", () => sendAccept(cellsInView()));
  nextButton.addEventListener("click", () => model.send({ kind: "next" }));
  undoButton.addEventListener("click", () => model.send({ kind: "undo" }));
  gear.addEventListener("click", () => toggleSettings());
  helpButton.addEventListener("click", openIntro);
  unsureButton.addEventListener("click", () => {
    const focus = get("_focus");
    if (focus >= 0) model.send({ kind: "flag", cells: [focus] });
  });
  noteBox.addEventListener("blur", saveNote);

  // ---- model changes ----------------------------------------------------
  function loadOverview() {
    image.onload = () => {
      if (shownParent !== get("parent_id") && fit()) shownParent = get("parent_id");
      redraw();
    };
    image.src = get("_overview");
  }

  function onCustom(msg) {
    if (msg.kind === "toast") showToast(msg.text);
    if (msg.kind === "reveal" && msg.cells.length) {
      // show patches (e.g. what undo changed): reselect them, pan if off screen
      selection = new Set(msg.cells.length > 1 ? msg.cells : []);
      const visible = new Set(cellsInView());
      if (!msg.cells.some((i) => visible.has(i))) centreOn(msg.cells[0]);
      redraw();
    }
  }

  const handlers = {
    "msg:custom": onCustom,
    "change:_overview": loadOverview,
    "change:_tiles": redraw,
    "change:_cells": () => { selection.clear(); redraw(); },
    "change:_cell_labels": redraw,
    "change:_cell_suggestions": redraw,
    "change:_cell_flags": redraw,
    "change:_cell_notes": redraw,
    "change:_codebook": renderSide,
    "change:_review": renderReview,
    "change:settings": () => { applySettings(); renderSettings(); redraw(); },
    "change:colours": () => { renderBar(); renderSide(); renderSettings(); renderReview(); redraw(); },
    "change:_focus": () => { renderSide(); redraw(); },
    "change:_focus_image": renderSide,
    "change:_focus_info": renderSide,
    "change:_query": () => {
      const q = get("_query");
      if (q >= 0) { centreOn(q); redraw(); }
    },
    "change:_stats": () => { renderBar(); renderSide(); },
    "change:mode": () => { renderBar(); renderSide(); redraw(); },
    "change:threshold": () => { renderBar(); redraw(); },
    "change:parent_id": renderBar,
    "change:_sheet": renderSheet,
    "change:parent_ids": renderBar,
  };
  for (const [event, fn] of Object.entries(handlers)) model.on(event, fn);

  const resize = new ResizeObserver(() => {
    if (shownParent !== get("parent_id") && image.complete && image.naturalWidth && fit()) {
      shownParent = get("parent_id");
    }
    redraw();
  });
  resize.observe(stage);

  review.style.display = "none";
  intro.style.display = get("settings").seen_intro ? "none" : "";
  applySettings();
  renderSettings();
  loadOverview();
  renderBar();
  renderSide();
  renderReview();
  renderSheet();

  return () => {
    resize.disconnect();
    clearTimeout(tileTimer);
    tileQueue = [];
    for (const [event, fn] of Object.entries(handlers)) model.off(event, fn);
  };
}

export default { render };
