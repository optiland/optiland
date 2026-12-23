// scene.js - normalise the Python scene dict into typed arrays.
// Classic script (no modules: file:// pages cannot load ES modules).
(function (GM) {
  "use strict";

  function hash(s) {
    let h = 2166136261;
    for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
    return (h >>> 0);
  }

  /** Parse any CSS colour string to [r,g,b] in 0..1 (cached 1x1 canvas). */
  let ctx = null;
  GM.parseColor = function (css, fallback) {
    try {
      if (!ctx) ctx = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
      ctx.canvas.width = ctx.canvas.height = 1;
      ctx.clearRect(0, 0, 1, 1);
      ctx.fillStyle = "#000";
      ctx.fillStyle = css;
      ctx.fillRect(0, 0, 1, 1);
      const d = ctx.getImageData(0, 0, 1, 1).data;
      return [d[0] / 255, d[1] / 255, d[2] / 255];
    } catch (e) {
      return fallback || [0.5, 0.5, 0.5];
    }
  };

  GM.catalogHue = function (name) { return hash(String(name)) % 360; };

  function axis(a, dflt) {
    a = a || {};
    return {
      label: a.label || dflt.label,
      key: a.key || dflt.key,
      reversed: a.reversed === undefined ? dflt.reversed : !!a.reversed,
      min: typeof a.min === "number" ? a.min : null,
      max: typeof a.max === "number" ? a.max : null,
    };
  }

  /** Normal line accepts [[x0,y0],[x1,y1]], {x0,y0,x1,y1} or [{x,y},...]. */
  function normalLine(nl) {
    if (!nl) return null;
    if (Array.isArray(nl) && nl.length >= 2) {
      const pts = nl.map((p) => Array.isArray(p) ? [p[0], p[1]] : [p.x, p.y]);
      return pts.every((p) => isFinite(p[0]) && isFinite(p[1])) ? pts : null;
    }
    if (typeof nl === "object" && "x0" in nl) return [[nl.x0, nl.y0], [nl.x1, nl.y1]];
    return null;
  }

  GM.normalizeMarkers = function (markers) {
    return (markers || []).filter((m) => isFinite(m.x) && isFinite(m.y)).map((m) => ({
      surface: m.surface, x: +m.x, y: +m.y, kind: m.kind || "glass", focused: !!m.focused,
    }));
  };

  GM.parseScene = function (raw) {
    raw = raw || {};
    const src = (raw.points || []).filter((p) => isFinite(p.x) && isFinite(p.y));
    const n = src.length;
    const s = {
      n, keys: new Array(n), names: new Array(n), catalogs: new Array(n),
      x: new Float32Array(n), y: new Float32Array(n),
      kind: new Array(n), inPalette: new Uint8Array(n), extra: new Array(n),
      axes: { x: axis((raw.axes || {}).x, { label: "Vd", key: "vd", reversed: true }),
              y: axis((raw.axes || {}).y, { label: "nd", key: "nd", reversed: false }) },
      normalLine: normalLine(raw.normal_line),
      markers: GM.normalizeMarkers(raw.markers),
      bounds: null,
    };
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) {
      const p = src[i];
      s.keys[i] = p.key; s.names[i] = p.name; s.catalogs[i] = p.catalog;
      s.x[i] = p.x; s.y[i] = p.y; s.kind[i] = p.kind || "catalog";
      s.inPalette[i] = p.in_palette ? 1 : 0; s.extra[i] = p;
      if (p.x < x0) x0 = p.x; if (p.x > x1) x1 = p.x;
      if (p.y < y0) y0 = p.y; if (p.y > y1) y1 = p.y;
    }
    if (n === 0) { x0 = 0; x1 = 1; y0 = 0; y1 = 1; }
    if (s.axes.x.min !== null) x0 = s.axes.x.min;
    if (s.axes.x.max !== null) x1 = s.axes.x.max;
    if (s.axes.y.min !== null) y0 = s.axes.y.min;
    if (s.axes.y.max !== null) y1 = s.axes.y.max;
    s.bounds = [x0, x1, y0, y1];
    s.indexByKey = new Map();
    for (let i = 0; i < n; i++) s.indexByKey.set(s.keys[i], i);
    return s;
  };
})(window.GM = window.GM || {});
