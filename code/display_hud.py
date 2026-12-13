"""
display_hud.py - RobotDisplay that runs ui_hud.run_ui (blocky HUD) instead of ui.run_ui.

display.py / ui.py are not modified. ui_hud.run_ui is ui.run_ui plus SET_HUD, so the classic
calls (set_frame, set_status, set_buttons, poll_events) work the same.

    disp = HudDisplay(fullscreen=True, fps=30, size=(800, 480))
    disp.set_hud(hud_dict)        # throttle to ~10-15 Hz
"""

import display as _display
from display import RobotDisplay
from ui_hud import run_ui as _run_ui_hud


class HudDisplay(RobotDisplay):
    def __init__(self, *args, **kwargs):
        orig = _display.run_ui
        _display.run_ui = _run_ui_hud      # RobotDisplay.__init__ looks run_ui up at call time
        try:
            super().__init__(*args, **kwargs)
        finally:
            _display.run_ui = orig

    def set_hud(self, hud):
        self._send_cmd({"type": "SET_HUD", "hud": hud})

    def set_screen(self, screen, menu=None):
        """"HUD" or "MENU" (title menu, see menu_screen.py)."""
        self._send_cmd({"type": "SET_SCREEN", "screen": screen, "menu": menu or {}})
