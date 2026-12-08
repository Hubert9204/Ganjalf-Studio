// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the browser of a TV or an old device cannot run the whole interface; it gets /lite.html
// instead of a blank page. Written for those browsers: no syntax after ES5 here.
(function () {
  var KEY = "ganjalf_whole_interface";
  try {
    if (/[?&]whole=1(&|$)/.test(location.search)) sessionStorage.setItem(KEY, "1");
    if (sessionStorage.getItem(KEY) === "1") return;
  } catch (error) {
    // Without storage the check below decides.
  }
  // What the interface is built for (Tailwind 4): Chrome and Edge 111, Safari 16.4, Firefox 128.
  var enough =
    "noModule" in document.createElement("script") &&
    window.CSS &&
    CSS.supports &&
    CSS.supports("color", "oklch(50% 0 0)") &&
    CSS.supports("color", "color-mix(in srgb, red, blue)");
  if (!enough) location.replace("/lite.html");
})();
