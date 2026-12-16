// interaction.js - pan, zoom, hover, click, double-click, Enter, marker drag.
(function (GM) {
  "use strict";
  const HOVER_PX = 10, MARKER_PX = 14, DRAG_PX = 4;

  GM.attachInteraction = function (canvas, r, tip, cb) {
    const st = { dragEnabled: false, dragReason: "", mode: null, sx: 0, sy: 0, moved: false,
                 marker: -1, selected: -1, raf: 0, last: null };

    function pos(e) { const b = canvas.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; }

    function showTip(html, px, py) {
      tip.innerHTML = html; tip.style.display = "block";
      const w = tip.offsetWidth;
      tip.style.left = Math.min(px + 14, r.w - w - 4) + "px";
      tip.style.top = Math.max(py - 34, 4) + "px";
    }
    function hideTip() { tip.style.display = "none"; }

    function pointHtml(i) {
      const s = r.scene, p = s.extra[i], f = (v) => (typeof v === "number" ? v.toFixed(4) : v);
      let h = "<b>" + esc(s.names[i]) + "</b> <span>" + esc(s.catalogs[i]) + "</span><br>" +
        "<span>" + esc(s.axes.y.label) + "</span> " + f(s.y[i]) + "&nbsp; <span>" + esc(s.axes.x.label) + "</span> " + f(s.x[i]);
      if (typeof p.dpgf === "number") h += "<br><span>&Delta;PgF</span> " + p.dpgf.toFixed(4);
      return h;
    }
    function esc(t) { return String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]); }

    function setHover(i, px, py) {
      if (i !== r.hover) { r.hover = i; r.dirty = true; cb.onHover(i >= 0 ? r.scene.keys[i] : null); }
      if (i >= 0) showTip(pointHtml(i), px, py); else hideTip();
    }

    function flushDrag() {
      st.raf = 0;
      if (st.last && st.marker >= 0) {
        const m = r.markers[st.marker];
        cb.onDrag(m.surface, st.last[0], st.last[1]);
      }
    }

    canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      canvas.focus();
      const [px, py] = pos(e);
      st.sx = px; st.sy = py; st.moved = false;
      const mi = r.pickMarker(px, py, MARKER_PX);
      if (mi >= 0 && r.markers[mi].kind !== "model") {
        if (st.dragEnabled) { st.mode = "marker"; st.marker = mi; }
        else { showTip("<span>" + esc(st.dragReason || "Dragging unavailable") + "</span>", px, py); st.mode = "pan"; }
      } else st.mode = "pan";
    });

    window.addEventListener("mousemove", (e) => {
      const [px, py] = pos(e);
      if (st.mode) {
        const dx = px - st.sx, dy = py - st.sy;
        if (!st.moved && Math.hypot(dx, dy) < DRAG_PX) return;
        st.moved = true; hideTip();
        if (st.mode === "pan") { r.pan(px - (st.px ?? st.sx), py - (st.py ?? st.sy)); }
        else if (st.mode === "marker") {
          const w = r.toWorld(px, py); st.last = w;
          r.markers[st.marker].x = w[0]; r.markers[st.marker].y = w[1]; r.dirty = true;
          if (!st.raf) st.raf = requestAnimationFrame(flushDrag);
        }
        st.px = px; st.py = py; return;
      }
      if (e.target !== canvas) return;
      setHover(r.pick(px, py, HOVER_PX), px, py);
    });

    window.addEventListener("mouseup", (e) => {
      if (!st.mode) return;
      const mode = st.mode, moved = st.moved;
      st.mode = null; st.px = st.py = undefined;
      if (mode === "marker" && moved && st.last) {
        const m = r.markers[st.marker];
        if (st.raf) { cancelAnimationFrame(st.raf); st.raf = 0; }
        cb.onRelease(m.surface, st.last[0], st.last[1]);
      } else if (!moved) {
        const [px, py] = pos(e), i = r.pick(px, py, HOVER_PX);
        if (i >= 0) { st.selected = i; cb.onClick(r.scene.keys[i]); }
      }
      st.marker = -1; st.last = null;
    });

    canvas.addEventListener("dblclick", (e) => {
      const [px, py] = pos(e), i = r.pick(px, py, HOVER_PX);
      if (i >= 0) cb.onActivate(r.scene.keys[i]);
    });

    canvas.addEventListener("wheel", (e) => {
      e.preventDefault(); const [px, py] = pos(e);
      r.zoom(Math.exp(-e.deltaY * 0.0015), px, py);
    }, { passive: false });

    canvas.addEventListener("mouseleave", () => { if (!st.mode) setHover(-1, 0, 0); });

    canvas.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        const i = r.hover >= 0 ? r.hover : st.selected;
        if (i >= 0 && r.scene) cb.onActivate(r.scene.keys[i]);
      } else if (e.key === "Home") r.fit();
    });

    return {
      setDrag(on, reason) { st.dragEnabled = !!on; st.dragReason = reason || ""; },
      reset() { st.selected = -1; },
    };
  };
})(window.GM = window.GM || {});
