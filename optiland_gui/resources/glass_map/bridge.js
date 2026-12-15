// bridge.js - QWebChannel glue. Python calls GM.call(method, jsonString);
// JS reports back through the registered "bridge" object's slots.
(function (GM) {
  "use strict";
  let bridge = null, renderer = null, inter = null, frame = 0;
  const pending = [];

  function lost(reason) { if (bridge) bridge.contextLost(reason); else pending.push(["contextLost", reason]); }

  const methods = {
    set_scene(d) { renderer.setScene(GM.parseScene(d), false); inter.reset(); },
    set_theme(d) { renderer.setTheme(d); },
    highlight(d) {
      renderer.setHighlight(d);
      if (d.length && renderer.scene) {
        const i = renderer.scene.indexByKey.get(d[0]);
        if (i !== undefined) renderer.flyTo(renderer.scene.x[i], renderer.scene.y[i]);
      }
    },
    set_design_markers(d) {
      const prev = renderer.markers.find((m) => m.focused);
      renderer.setMarkers(GM.normalizeMarkers(d));
      const cur = renderer.markers.find((m) => m.focused);
      if (cur && (!prev || prev.surface !== cur.surface)) renderer.startPulse();
    },
    set_drag_enabled(d) { inter.setDrag(d.enabled, d.reason); },
  };

  GM.call = function (name, json) {
    if (!renderer || !methods[name]) return;
    try { methods[name](JSON.parse(json)); } catch (e) { console.error("GM." + name + ": " + e); }
    renderer.dirty = true;
  };

  function loop() {
    renderer.draw();
    requestAnimationFrame(loop);
  }

  function boot(b) {
    bridge = b;
    const gl = document.getElementById("gl"), ov = document.getElementById("overlay");
    renderer = new GM.Renderer(gl, ov, lost);
    inter = GM.attachInteraction(gl, renderer, document.getElementById("tip"), {
      onHover: (k) => b.hover(k === null ? "" : k),
      onClick: (k) => b.click(k),
      onActivate: (k) => b.activate(k),
      onDrag: (s, x, y) => b.drag(s, x, y),
      onRelease: (s, x, y) => b.release(s, x, y),
    });
    renderer.resize();
    new ResizeObserver(() => renderer.resize()).observe(document.getElementById("stage"));
    requestAnimationFrame(loop);
    while (pending.length) { const p = pending.shift(); b[p[0]](p[1]); }
    b.ready();
  }

  function start() {
    if (typeof QWebChannel === "undefined") { document.body.dataset.noChannel = "1"; return; }
    new QWebChannel(qt.webChannelTransport, (ch) => boot(ch.objects.bridge));
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})(window.GM = window.GM || {});
