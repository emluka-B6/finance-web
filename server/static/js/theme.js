/*
 * Central theme helpers.
 *
 * Chart libraries need concrete colour values, but the palette lives in
 * theme.css. Read the CSS custom properties instead of hard-coding colours in
 * JavaScript, so changing a token re-themes charts and UI together.
 *
 * Usage:
 *   AppTheme.color("--app-primary", "#1d4ed8")
 *   AppTheme.rgba("--app-primary", 0.18, "#1d4ed8")
 */
(function () {
  "use strict";

  const root = document.documentElement;

  function cssVar(name, fallback, depth) {
    const level = depth || 0;
    const value = getComputedStyle(root).getPropertyValue(name).trim();
    if (!value) {
      return fallback || "";
    }
    // Resolve one level of aliasing (e.g. --app-chart-line: var(--app-primary))
    // in case the browser reports the custom property without substituting it.
    const alias = value.match(/^var\(\s*(--[\w-]+)\s*(?:,\s*([^)]*))?\)$/);
    if (alias && level < 5) {
      return cssVar(alias[1], alias[2] || fallback, level + 1);
    }
    return value;
  }

  function toRgba(color, alpha) {
    const value = String(color || "").trim();

    const hex = value.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
    if (hex) {
      let digits = hex[1];
      if (digits.length === 3) {
        digits = digits.split("").map(function (char) { return char + char; }).join("");
      }
      const number = parseInt(digits, 16);
      return "rgba(" + ((number >> 16) & 255) + ", " + ((number >> 8) & 255) +
        ", " + (number & 255) + ", " + alpha + ")";
    }

    const rgb = value.match(/^rgba?\(([^)]+)\)$/i);
    if (rgb) {
      const parts = rgb[1].split(/[,\s/]+/).filter(Boolean).slice(0, 3);
      return "rgba(" + parts.join(", ") + ", " + alpha + ")";
    }

    return value;
  }

  window.AppTheme = {
    color: cssVar,
    rgba: function (name, alpha, fallback) {
      return toRgba(cssVar(name, fallback), alpha);
    },
  };

  document.addEventListener("DOMContentLoaded", function () {
    // Mark the parent dropdown as the current section when one of its entries
    // is the active page, and expose the current page to assistive technology.
    document.querySelectorAll(".app-navbar .dropdown-item.active").forEach(function (item) {
      item.setAttribute("aria-current", "page");
      const dropdown = item.closest(".nav-item.dropdown");
      const toggle = dropdown && dropdown.querySelector(".nav-link.dropdown-toggle");
      if (toggle) {
        toggle.classList.add("active");
      }
    });

    // Bootstrap-style validation: block submit, show inline feedback and move
    // focus to the first invalid field.
    document.querySelectorAll("form.needs-validation").forEach(function (form) {
      form.addEventListener("submit", function (event) {
        if (form.checkValidity()) {
          return;
        }
        event.preventDefault();
        event.stopPropagation();
        form.classList.add("was-validated");
        const firstInvalid = form.querySelector(":invalid");
        if (firstInvalid) {
          firstInvalid.focus();
        }
      });
    });
  });
})();
