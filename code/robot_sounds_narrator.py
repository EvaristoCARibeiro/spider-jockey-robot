"""
robot_sounds_narrator.py

RobotSoundManager plus zone narration for the location service.
robot_sounds.py is unchanged; this subclass:
  - loads the narrator clips' durations like the step/idle ones, so _play works
  - announce(zone) plays location_config.ZONE_CLIPS[zone] at PRIORITY_NARRATOR,
    cutting off step and idle sounds; the newest zone wins
  - narration plays in every mode (AUTO too); step/idle keep their behavior
  - respects the Triangle mute (enabled flag)
  - never repeats the same clip within NARRATOR_REPEAT_S
"""

import os
import time

import pygame

import location_config as C
from robot_sounds import PRIORITY_NARRATOR, SOUNDS_DIR, RobotSoundManager


class NarratorSoundManager(RobotSoundManager):
    def __init__(self, sound_controller, sounds_dir=SOUNDS_DIR):
        super().__init__(sound_controller, sounds_dir)
        self.zone_paths = {}
        for zone, name in C.ZONE_CLIPS.items():
            if not name:
                continue
            path = os.path.join(sounds_dir, name)
            try:
                self.durations[path] = pygame.mixer.Sound(path).get_length()
                self.zone_paths[zone] = path
            except Exception as e:
                print(f"Sound warning, skipping {path}: {e}")
        self.last_clip = None
        self.last_clip_time = -1e9

    def narrating(self):
        return self.current_priority == PRIORITY_NARRATOR and time.monotonic() < self.busy_until

    def announce(self, zone):
        """Play the zone's clip (if any). Returns the clip path played, else None."""
        if not self.enabled:
            return None
        path = self.zone_paths.get(zone)
        if path is None:
            return None             # silent zone (e.g. TURN_ZONE until a clip exists)
        now = time.monotonic()
        if path == self.last_clip and now - self.last_clip_time < C.NARRATOR_REPEAT_S:
            return None
        if now < self.busy_until:
            self._stop()            # cut step/idle, or an older zone's clip: newest wins
        self._play(path, PRIORITY_NARRATOR, now)
        self.last_clip, self.last_clip_time = path, now
        return path

    def set_active(self, active):
        # Like the base class (step/idle stop when leaving Manual/Precision), but a
        # narrator clip that is playing is not cut off by the mode change.
        if active == self.active:
            return
        self.active = active
        if not self.narrating():
            self._stop()
        if active:
            self.next_idle_time = self._new_idle_time(time.monotonic())
