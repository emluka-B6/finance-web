"""Regression tests for the desktop navbar dropdowns that open on hover.

The menus are opened by CSS (:hover), not by a click, so the pointer has to be
able to travel from the nav link down into the menu without the :hover chain
breaking. Two details in ``theme.css`` make that work and must not be lost:

* a transparent ``::before`` bridge that spans the ``margin-top`` gap between
  the trigger and the menu (without it the pointer leaves the ``.nav-item``
  while crossing the gap, the menu closes and slow mouse movements fail while
  fast flicks still work),
* hiding the menu with ``visibility`` instead of ``display``, so a short close
  delay gives the pointer time to enter a menu it approached diagonally.

The rules are scoped with ``:not(.show)`` because menus opened by mouse click
or keyboard are driven by Bootstrap's dropdown JavaScript through ``.show``.

These tests parse ``theme.css`` instead of running a browser: they are fast,
need no extra dependencies and fail loudly if the bridge is removed, the
breakpoint drifts away from ``navbar-expand-*`` or the ``.show`` scope is lost.
They cannot prove real pointer behaviour - a browser test would be needed for
that - but they pin the invariants that were verified manually.
"""

import re
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]
THEME_CSS = SERVER_DIR / "static" / "css" / "theme.css"
BASE_TEMPLATE = SERVER_DIR / "templates" / "base.html"

MENU = ".app-navbar .dropdown-menu"
HIDDEN_MENU = ".app-navbar .nav-item.dropdown > .dropdown-menu:not(.show)"
HOVERED_MENU = ".app-navbar .nav-item.dropdown:hover > .dropdown-menu:not(.show)"
BRIDGE = ".app-navbar .nav-item.dropdown > .dropdown-menu::before"

# Bootstrap's breakpoints, used by the `navbar-expand-*` class in base.html.
NAVBAR_BREAKPOINTS = {"sm": 576, "md": 768, "lg": 992, "xl": 1200, "xxl": 1400}


def _declarations(body):
    """Turn the body of a rule into a {property: value} dict."""
    declarations = {}
    for chunk in body.split(";"):
        if ":" not in chunk:
            continue
        name, value = chunk.split(":", 1)
        declarations[name.strip()] = " ".join(value.split())
    return declarations


def _parse_rules(css):
    """Parse `css` into [{'prelude', 'declarations'} | {'prelude', 'children'}]."""
    rules = []
    position = 0
    while True:
        opening = css.find("{", position)
        if opening < 0:
            return rules
        prelude = " ".join(css[position:opening].split())
        depth = 0
        closing = opening
        while closing < len(css):
            if css[closing] == "{":
                depth += 1
            elif css[closing] == "}":
                depth -= 1
                if depth == 0:
                    break
            closing += 1
        body = css[opening + 1:closing]
        if prelude.startswith("@"):
            rules.append({"prelude": prelude, "children": _parse_rules(body)})
        else:
            rules.append({"prelude": prelude, "declarations": _declarations(body)})
        position = closing + 1


def _theme_rules():
    css = THEME_CSS.read_text(encoding="utf-8")
    return _parse_rules(re.sub(r"/\*.*?\*/", "", css, flags=re.S))


def _desktop_block(rules):
    """The media block that holds the desktop hover rules for the nav menus."""
    for rule in rules:
        if not rule["prelude"].startswith("@media (min-width:"):
            continue
        if any(child["prelude"] == HOVERED_MENU for child in rule["children"]):
            return rule
    raise AssertionError(
        "theme.css no longer opens the navbar dropdowns on hover: "
        f"no `{HOVERED_MENU}` rule was found in a min-width media block"
    )


def _rule(rules, prelude):
    for rule in rules:
        if rule["prelude"] == prelude:
            return rule["declarations"]
    raise AssertionError(f"theme.css has no `{prelude}` rule any more")


def _length_in_rem(value):
    if value.endswith("rem"):
        return float(value[:-len("rem")])
    if value.endswith("px"):
        return float(value[:-len("px")]) / 16
    raise AssertionError(f"unexpected CSS length {value!r}")


def test_hover_bridge_spans_the_gap_between_trigger_and_menu():
    rules = _theme_rules()
    desktop = _desktop_block(rules)["children"]

    gap = _length_in_rem(_rule(rules, MENU)["margin-top"])
    assert gap > 0, (
        "the hover bridge only matters while the menu is offset from its "
        "trigger; the gap comes from `margin-top` on the dropdown menu"
    )

    bridge = _rule(desktop, BRIDGE)
    assert bridge["position"] == "absolute", (
        "the bridge must be positioned over the gap above the menu"
    )

    top = _length_in_rem(bridge["top"])
    height = _length_in_rem(bridge["height"])
    assert top <= -gap, (
        f"the bridge starts {top}rem above the menu but the gap is {gap}rem, "
        "so the pointer would still leave the hovered .nav-item"
    )
    assert top + height >= 0, (
        f"the bridge ends at {top + height}rem and does not reach the top "
        "edge of the menu, so it leaves a dead strip below the trigger"
    )
    assert "left" in bridge and "right" in bridge, (
        "the bridge also extends sideways so the pointer can drift beside the "
        "trigger on its way to the menu"
    )


def test_hover_keeps_the_menu_visible_instead_of_toggling_display():
    desktop = _desktop_block(_theme_rules())["children"]

    hidden = _rule(desktop, HIDDEN_MENU)
    assert hidden["display"] == "block", (
        "a closed menu must stay in the layout (hidden through visibility), "
        "otherwise the delayed close cannot give the pointer time to enter it"
    )
    assert hidden["visibility"] == "hidden", (
        "a closed menu must not be hit-testable, so the bridge cannot "
        "intercept clicks meant for the navbar underneath"
    )

    hovered = _rule(desktop, HOVERED_MENU)
    assert hovered["visibility"] == "visible", (
        "hovering the parent has to reveal the menu without a click"
    )
    assert hovered["opacity"] == "1", "the menu must be fully opaque on hover"


def test_hover_rules_do_not_override_bootstraps_show_class():
    """Menus opened by a mouse click or the keyboard use Bootstrap's `.show`.

    Without the `:not(.show)` scope the rules below would also apply to those
    menus and force `visibility: hidden`, breaking click and keyboard access.
    """
    desktop = _desktop_block(_theme_rules())["children"]
    selectors = {child["prelude"] for child in desktop if "children" not in child}
    for selector in (HIDDEN_MENU, HOVERED_MENU):
        assert selector in selectors, (
            f"`{selector}` must stay scoped with :not(.show) so Bootstrap's "
            "click/keyboard menus keep working"
        )


def test_desktop_hover_rules_follow_the_navbar_breakpoint():
    html = BASE_TEMPLATE.read_text(encoding="utf-8")
    match = re.search(r"navbar-expand-(sm|md|lg|xl|xxl)", html)
    assert match, "base.html no longer expands the navbar with `navbar-expand-*`"
    expected = NAVBAR_BREAKPOINTS[match.group(1)]

    prelude = _desktop_block(_theme_rules())["prelude"]
    assert prelude == f"@media (min-width: {expected}px)", (
        f"the navbar becomes horizontal at {expected}px (navbar-expand-"
        f"{match.group(1)}), so the hover rules belong in "
        f"`@media (min-width: {expected}px)` - found `{prelude}`"
    )
