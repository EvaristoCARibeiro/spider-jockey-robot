"""
robot_sounds.py

Non-blocking Minecraft spider-jockey sounds for Manual and Precision modes:
footsteps while moving, random spider/skeleton idles while stopped.
The main loop calls update(is_moving) once per pass; it returns right away.
Only one sound plays at a time. Narrator clips are reserved for AUTO later:
add an announce(path) method using PRIORITY_NARRATOR.
"""

import os
import random
import time

import pygame

SOUNDS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds")
STEP_FILE = "Spider_step1.wav"
IDLE_FILES = [
    "Spider_idle1.wav", "Spider_idle2.wav", "Spider_idle3.wav",
    "Skeleton_idle1.wav", "Skeleton_idle2.wav", "Skeleton_idle3.wav",
]

IDLE_DELAY_MIN = 5.0    # s between idle sounds
IDLE_DELAY_MAX = 15.0
START_MARGIN = 0.03     # s added to each clip: the worker thread starts it slightly late

PRIORITY_IDLE = 1
PRIORITY_STEP = 2
PRIORITY_NARRATOR = 3   # reserved, not used yet


class RobotSoundManager:
    def __init__(self, sound_controller, sounds_dir=SOUNDS_DIR):
        self.sound = sound_controller
        self.enabled = True
        self.active = True
        self.busy_until = 0.0
        self.current_priority = None
        self.last_idle_file = None
        self.durations = {}     # path -> clip length, for the files that loaded

        self.step_path = os.path.join(sounds_dir, STEP_FILE)
        self.idle_paths = [os.path.join(sounds_dir, name) for name in IDLE_FILES]
        for path in [self.step_path] + self.idle_paths:
            try:
                self.durations[path] = pygame.mixer.Sound(path).get_length()
            except Exception as e:
                print(f"Sound warning, skipping {path}: {e}")
        self.idle_paths = [p for p in self.idle_paths if p in self.durations]
        self.next_idle_time = self._new_idle_time(time.monotonic())

    def _new_idle_time(self, start):
        return start + random.uniform(IDLE_DELAY_MIN, IDLE_DELAY_MAX)

    def _stop(self):
        self.sound.stop_sound()
        self.busy_until = 0.0
        self.current_priority = None

    def _play(self, path, priority, now):
        self.sound.play_audio(path)
        self.busy_until = now + self.durations[path] + START_MARGIN
        self.current_priority = priority

    def set_active(self, active):
        # True only in Manual/Precision. Leaving stops all sound; returning restarts the idle timer.
        if active == self.active:
            return
        self.active = active
        self._stop()
        if active:
            self.next_idle_time = self._new_idle_time(time.monotonic())

    def toggle_enabled(self):
        # Muting stops the sound; unmuting starts a fresh idle timer.
        self.enabled = not self.enabled
        if self.enabled:
            self.next_idle_time = self._new_idle_time(time.monotonic())
        else:
            self._stop()
        print(f"Sounds {'ON' if self.enabled else 'MUTED'}")

    def update(self, is_moving):
        if not self.active or not self.enabled:
            return
        now = time.monotonic()
        speaker_free = now >= self.busy_until

        if is_moving:
            if not speaker_free and self.current_priority == PRIORITY_IDLE:
                self._stop()            # a footstep cuts off an idle
                speaker_free = True
            if speaker_free and self.step_path in self.durations:
                self._play(self.step_path, PRIORITY_STEP, now)
        elif speaker_free and now >= self.next_idle_time and self.idle_paths:
            choices = [p for p in self.idle_paths if p != self.last_idle_file] or self.idle_paths
            path = random.choice(choices)
            self._play(path, PRIORITY_IDLE, now)
            self.last_idle_file = path
            self.next_idle_time = self._new_idle_time(self.busy_until)

    def shutdown(self):
        self._stop()
