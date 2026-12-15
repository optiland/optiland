// renderer.js - WebGL point layer + 2D overlay (axes, markers, labels).
(function (GM) {
  "use strict";

  const VERT = `
attribute vec2 a_pos; attribute vec4 a_col; attribute float a_size; attribute float a_shape;
uniform vec2 u_center; uniform vec2 u_half; uniform vec2 u_flip; uniform float u_dpr;
varying vec4 v_col; varying float v_shape;
void main() {
  vec2 c = (a_pos - u_center) / u_half * u_flip;
  gl_Position = vec4(c, 0.0, 1.0);
  gl_PointSize = a_size * u_dpr;
  v_col = a_col; v_shape = a_shape;
}`;
  const FRAG = `
precision mediump float;
uniform vec3 u_ring;
varying vec4 v_col; varying float v_shape;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  if (v_shape > 0.5) {               // user glass: diamond with violet ring
    float d = abs(p.x) + abs(p.y);
    if (d > 1.0) discard;
    float ring = smoothstep(0.62, 0.78, d);
    gl_FragColor = vec4(mix(v_col.rgb, u_ring, ring), v_col.a);
  } else {                           // soft point
    float r = length(p);
    if (r > 1.0) discard;
    float a = smoothstep(1.0, 0.35, r);
    gl_FragColor = vec4(v_col.rgb, v_col.a * a);
  }
}`;

  function shader(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }

  function niceStep(span, target) {
    const raw = span / target, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / mag;
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag;
  }

  class Renderer {
    constructor(glCanvas, overlay, onLost) {
      this.glCanvas = glCanvas; this.overlay = overlay; this.ctx2 = overlay.getContext("2d");
      this.cx = 0; this.cy = 0; this.hw = 1; this.hh = 1;
      this.scene = null; this.markers = []; this.hover = -1; this.highlight = new Set();
      this.theme = { bg: "#14161a", fg: "#e6e8ec", muted: "#8a909c", grid: "#2a2e36",
                     accent: "#4fb3a9", model: "#2fc4b2", user: "#9b7bd9", marker: "#e6e8ec", catalogs: {} };
      this.pulse = null; this.dirty = true; this.w = 1; this.h = 1; this.dpr = 1;
      this.gl = glCanvas.getContext("webgl", { antialias: true, alpha: true, premultipliedAlpha: false });
      glCanvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); this.lost = true; onLost("WebGL context lost"); });
      if (!this.gl) { this.lost = true; onLost("WebGL unavailable"); return; }
      this._initGL();
    }

    _initGL() {
      const gl = this.gl, p = gl.createProgram();
      gl.attachShader(p, shader(gl, gl.VERTEX_SHADER, VERT));
      gl.attachShader(p, shader(gl, gl.FRAGMENT_SHADER, FRAG));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      this.prog = p; gl.useProgram(p);
      this.loc = {};
      for (const a of ["a_pos", "a_col", "a_size", "a_shape"]) this.loc[a] = gl.getAttribLocation(p, a);
      for (const u of ["u_center", "u_half", "u_flip", "u_dpr", "u_ring"]) this.loc[u] = gl.getUniformLocation(p, u);
      this.buf = gl.createBuffer();
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    }

    setTheme(t) {
      const th = this.theme;
      for (const k of Object.keys(th)) if (t && t[k] !== undefined && k !== "catalogs") th[k] = t[k];
      if (t && t.catalogs) th.catalogs = t.catalogs;
      document.documentElement.style.setProperty("--gm-bg", th.bg);
      document.documentElement.style.setProperty("--gm-fg", th.fg);
      document.documentElement.style.setProperty("--gm-muted", th.muted);
      document.documentElement.style.setProperty("--gm-card", t && t.card ? t.card : th.bg);
      document.documentElement.style.setProperty("--gm-accent", th.accent);
      this.rgb = {
        ring: GM.parseColor(th.user), bg: GM.parseColor(th.bg),
      };
      this._rebuild(); this.dirty = true;
    }

    catalogColor(name) {
      const c = this.theme.catalogs && this.theme.catalogs[name];
      if (c) return GM.parseColor(c);
      return GM.parseColor("hsl(" + GM.catalogHue(name) + ",38%,64%)");
    }

    setScene(scene, keepView) {
      this.scene = scene; this.hover = -1;
      this._rebuild();
      if (!keepView) this.fit();
      this.markers = scene.markers; this.dirty = true;
    }

    setMarkers(m) { this.markers = m; this.dirty = true; }
    setHighlight(keys) {
      this.highlight = new Set(keys || []); this._rebuild(); this.dirty = true;
    }

    _rebuild() {
      const s = this.scene; if (!s || !this.gl || this.lost) return;
      const n = s.n, data = new Float32Array(n * 8), hl = this.highlight, anyHl = hl.size > 0;
      const cache = {};
      for (let i = 0; i < n; i++) {
        const cat = s.catalogs[i];
        const rgb = cache[cat] || (cache[cat] = this.catalogColor(cat));
        const pal = s.inPalette[i], isHl = hl.has(s.keys[i]);
        let a = pal ? 0.95 : 0.26, size = pal ? 6 : 4.5;
        if (anyHl) { a = isHl ? 1 : a * 0.45; if (isHl) size = 9; }
        const user = s.kind[i] === "user";
        if (user) { size += 3; a = Math.max(a, 0.55); }
        const o = i * 8;
        data[o] = s.x[i]; data[o + 1] = s.y[i];
        data[o + 2] = rgb[0]; data[o + 3] = rgb[1]; data[o + 4] = rgb[2]; data[o + 5] = a;
        data[o + 6] = size; data[o + 7] = user ? 1 : 0;
      }
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    }

    fit() {
      const b = this.scene ? this.scene.bounds : [0, 1, 0, 1];
      const pad = 0.08;
      this.cx = (b[0] + b[1]) / 2; this.cy = (b[2] + b[3]) / 2;
      this.hw = Math.max((b[1] - b[0]) / 2, 1e-6) * (1 + pad);
      this.hh = Math.max((b[3] - b[2]) / 2, 1e-6) * (1 + pad);
      this.dirty = true;
    }

    get flipX() { return this.scene && this.scene.axes.x.reversed ? -1 : 1; }
    get flipY() { return this.scene && this.scene.axes.y.reversed ? -1 : 1; }

    toScreen(x, y) {
      return [((((x - this.cx) / this.hw) * this.flipX) + 1) / 2 * this.w,
              (1 - (((y - this.cy) / this.hh) * this.flipY)) / 2 * this.h];
    }
    toWorld(px, py) {
      return [this.cx + (px / this.w * 2 - 1) * this.hw * this.flipX,
              this.cy + (1 - py / this.h * 2) * this.hh * this.flipY];
    }
    pan(dx, dy) {
      this.cx -= dx / this.w * 2 * this.hw * this.flipX;
      this.cy += dy / this.h * 2 * this.hh * this.flipY; this.dirty = true;
    }
    zoom(f, px, py) {
      const a = this.toWorld(px, py);
      this.hw /= f; this.hh /= f;
      const b = this.toWorld(px, py);
      this.cx += a[0] - b[0]; this.cy += a[1] - b[1]; this.dirty = true;
    }
    flyTo(x, y) { this.cx = x; this.cy = y; this.dirty = true; }

    resize() {
      const dpr = window.devicePixelRatio || 1, w = this.glCanvas.clientWidth, h = this.glCanvas.clientHeight;
      this.dpr = dpr; this.w = Math.max(w, 1); this.h = Math.max(h, 1);
      for (const c of [this.glCanvas, this.overlay]) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
      this.dirty = true;
    }

    /** Index of nearest visible point within radius px of (px,py), or -1. */
    pick(px, py, radius) {
      const s = this.scene; if (!s) return -1;
      let best = -1, bd = radius * radius;
      for (let i = 0; i < s.n; i++) {
        const p = this.toScreen(s.x[i], s.y[i]);
        const d = (p[0] - px) * (p[0] - px) + (p[1] - py) * (p[1] - py);
        if (d < bd) { bd = d; best = i; }
      }
      return best;
    }

    pickMarker(px, py, radius) {
      let best = -1, bd = radius * radius;
      this.markers.forEach((m, i) => {
        const p = this.toScreen(m.x, m.y);
        const d = (p[0] - px) * (p[0] - px) + (p[1] - py) * (p[1] - py);
        if (d < bd) { bd = d; best = i; }
      });
      return best;
    }

    startPulse() { this.pulse = performance.now(); this.dirty = true; }
    animating() { return this.pulse !== null; }

    draw() {
      if (!this.dirty && this.pulse === null) return;
      this.dirty = false;
      if (this.gl && !this.lost) this._drawGL();
      this._drawOverlay();
    }

    _drawGL() {
      const gl = this.gl, s = this.scene;
      gl.viewport(0, 0, this.glCanvas.width, this.glCanvas.height);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      if (!s || !s.n) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
      const L = this.loc, stride = 32;
      gl.enableVertexAttribArray(L.a_pos); gl.vertexAttribPointer(L.a_pos, 2, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(L.a_col); gl.vertexAttribPointer(L.a_col, 4, gl.FLOAT, false, stride, 8);
      gl.enableVertexAttribArray(L.a_size); gl.vertexAttribPointer(L.a_size, 1, gl.FLOAT, false, stride, 24);
      gl.enableVertexAttribArray(L.a_shape); gl.vertexAttribPointer(L.a_shape, 1, gl.FLOAT, false, stride, 28);
      gl.uniform2f(L.u_center, this.cx, this.cy);
      gl.uniform2f(L.u_half, this.hw, this.hh);
      gl.uniform2f(L.u_flip, this.flipX, this.flipY);
      gl.uniform1f(L.u_dpr, this.dpr);
      const r = (this.rgb || { ring: [0.6, 0.5, 0.85] }).ring;
      gl.uniform3f(L.u_ring, r[0], r[1], r[2]);
      gl.drawArrays(gl.POINTS, 0, s.n);
    }

    _drawOverlay() {
      const c = this.ctx2, th = this.theme, s = this.scene;
      c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      c.clearRect(0, 0, this.w, this.h);
      c.font = "11px 'Segoe UI', system-ui, sans-serif";
      if (s) this._axes(c, th, s);
      if (s && s.normalLine) {
        c.strokeStyle = th.muted; c.setLineDash([5, 4]); c.lineWidth = 1; c.beginPath();
        s.normalLine.forEach((p, i) => { const q = this.toScreen(p[0], p[1]); i ? c.lineTo(q[0], q[1]) : c.moveTo(q[0], q[1]); });
        c.stroke(); c.setLineDash([]);
      }
      if (s && this.hover >= 0 && this.hover < s.n) {
        const q = this.toScreen(s.x[this.hover], s.y[this.hover]);
        c.strokeStyle = th.fg; c.lineWidth = 1.2; c.beginPath(); c.arc(q[0], q[1], 8, 0, 6.2832); c.stroke();
      }
      let pulseT = 0;
      if (this.pulse !== null) {
        pulseT = (performance.now() - this.pulse) / 600;
        if (pulseT >= 1) { this.pulse = null; pulseT = 0; }
      }
      for (const m of this.markers) this._marker(c, th, m, pulseT);
    }

    _marker(c, th, m, pulseT) {
      const q = this.toScreen(m.x, m.y);
      if (q[0] < -20 || q[1] < -20 || q[0] > this.w + 20 || q[1] > this.h + 20) return;
      if (m.kind === "model") {                 // teal crosshair
        c.strokeStyle = th.model; c.lineWidth = 1.5; c.beginPath();
        c.moveTo(q[0] - 7, q[1]); c.lineTo(q[0] + 7, q[1]);
        c.moveTo(q[0], q[1] - 7); c.lineTo(q[0], q[1] + 7); c.stroke();
      } else {
        const r = m.focused ? 9 : 7;
        c.strokeStyle = m.focused ? th.accent : th.marker;
        c.globalAlpha = m.focused ? 1 : 0.7; c.lineWidth = m.focused ? 2 : 1.4;
        c.beginPath(); c.arc(q[0], q[1], r, 0, 6.2832); c.stroke();
        if (m.focused && pulseT > 0) {
          c.globalAlpha = 1 - pulseT; c.lineWidth = 1.5; c.beginPath();
          c.arc(q[0], q[1], r + pulseT * 16, 0, 6.2832); c.stroke();
        }
        c.globalAlpha = 1;
      }
      c.fillStyle = m.focused ? th.accent : th.fg; c.globalAlpha = m.focused ? 1 : 0.8;
      c.fillText(String(m.surface), q[0] + 11, q[1] - 8); c.globalAlpha = 1;
    }

    _axes(c, th, s) {
      const x0 = this.toWorld(0, 0), x1 = this.toWorld(this.w, this.h);
      const xs = [Math.min(x0[0], x1[0]), Math.max(x0[0], x1[0])];
      const ys = [Math.min(x0[1], x1[1]), Math.max(x0[1], x1[1])];
      c.lineWidth = 1; c.fillStyle = th.muted; c.strokeStyle = th.grid;
      const sx = niceStep(xs[1] - xs[0], 8), sy = niceStep(ys[1] - ys[0], 6);
      const fmt = (v, st) => v.toFixed(Math.max(0, -Math.floor(Math.log10(st))));
      c.textAlign = "center";
      for (let v = Math.ceil(xs[0] / sx) * sx; v <= xs[1]; v += sx) {
        const p = this.toScreen(v, 0)[0];
        c.beginPath(); c.moveTo(p, 0); c.lineTo(p, this.h); c.stroke();
        c.fillText(fmt(v, sx), p, this.h - 6);
      }
      c.textAlign = "left";
      for (let v = Math.ceil(ys[0] / sy) * sy; v <= ys[1]; v += sy) {
        const p = this.toScreen(0, v)[1];
        c.beginPath(); c.moveTo(0, p); c.lineTo(this.w, p); c.stroke();
        c.fillText(fmt(v, sy), 6, p - 3);
      }
      c.fillStyle = th.fg; c.textAlign = "right";
      c.fillText(s.axes.x.label, this.w - 8, this.h - 20);
      c.textAlign = "left"; c.fillText(s.axes.y.label, 8, 14);
    }
  }

  GM.Renderer = Renderer;
})(window.GM = window.GM || {});
