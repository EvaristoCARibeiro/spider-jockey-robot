# S1J1: The Spider Jockey Robot

A Minecraft-themed robot that drives a road course on its own: it stays in its lane, reads signs, turns at intersections and stops at the finish.

Built by **Evaristo Campos de Abreu Ribeiro** ([LinkedIn](https://www.linkedin.com/in/evaristoribeiro/)) for CSE 40883 Robotics Studio at the University of Notre Dame, Fall 2026.

<p align="center">
  <img src="assets/hero.jpg" width="450" alt="S1J1 with its skeleton rider">
</p>

| 360° view | Final exam run |
|:---:|:---:|
| <img src="assets/spin_360.gif" width="400" alt="360 degree view"> | <img src="assets/final_course.gif" width="400" alt="Final exam run"> |

S1J1 is a spider with a skeleton plushie riding it. **S1J1** stands for **S**pider **J**ockey, written like R2D2. The "1" is for the 1% chance of a spider jockey spawning in Minecraft.

## What it can do

- Drive manually with a PS5 controller, with a slower precision mode
- Follow the lane using a camera and an IMU
- Read **left**, **right**, **straight** and **stop** signs
- Turn or cross at intersections
- Find the finish mat, park on it, dance and play a song
- Show a Minecraft-style menu and HUD, and make spider and skeleton sounds

## The robot's screen

<p align="center">
  <img src="assets/screen_menu.png" width="700" alt="Minecraft-style title menu on the robot screen">
  <br><em>The title menu, where you pick a mode</em>
</p>

<p align="center">
  <img src="assets/screen_cameras.png" width="700" alt="Driving screen with front camera, side camera and Minecraft hotbar">
  <br><em>Driving: front camera, side camera in the corner, lane line in red, and a Minecraft hotbar</em>
</p>

## How it works

### Hardware

```text
   Pi Camera 3 (front) ──┐                      ┌── 7" touch display
   USB camera (side) ────┤                      ├── USB sound card ── amp ── 2 speakers
   BNO055 IMU ───────────┼──►  Raspberry Pi 5  ─┤
   PS5 controller ···────┘     (Bluetooth)      └── Sabertooth 2x12 ──┬── left motor
                                                                      └── right motor

   12 V battery ── switch ── low-voltage cutoff ── fuses ──► Pi, motors, audio
```

### Autonomous driving

```text
            ┌──────────────────────────────────────────────┐
            ▼                                              │
      FOLLOW LANE ──► READ SIGN ──► STOP ──┬─► TURN ───────┤
            │                              └─► CROSS ──────┘
            │
            └──► finish mat ──► PARK ──► DANCE
```

## Main components (bill of materials)

| | Part | What it does |
|:---:|---|---|
| <img src="assets/bom_pi.png" width="120"> | Raspberry Pi 5 (8 GB) | Runs all the code |
| <img src="assets/bom_camera.png" width="120"> | Raspberry Pi Camera Module 3 | Front view: lane, signs, finish |
| <img src="assets/bom_sabertooth.png" width="120"> | Sabertooth 2x12 | Motor controller |
| <img src="assets/bom_motor.png" width="120"> | 2 DC drive motors | Rear wheels, with a passive front wheel |
| <img src="assets/bom_imu.png" width="120"> | BNO055 IMU | Heading for turns and recovery |
| <img src="assets/bom_display.png" width="120"> | 7" touch display | Menu, camera view, HUD |
| <img src="assets/bom_battery.png" width="120"> | 12 V rechargeable battery | Powers the whole robot |
| <img src="assets/bom_controller.png" width="120"> | PS5 DualSense controller | Manual driving and menu |

Also on board: a USB side camera, a USB sound card, an amplifier and two speakers.

## The build

### 1. Brainstorming

I had the idea over the summer: a robot that looks like a Minecraft spider jockey.

The hard part was proportions. A Minecraft spider does not fit well on a 14 × 8 in wooden base, so I redrew it many times on a whiteboard until it looked right. Then I built a full-size cardboard version with a knife and a lot of hot glue, starting with the top and building the side walls from it.

| The inspiration | Cardboard prototype |
|:---:|:---:|
| <img src="assets/sq_inspiration.png" width="350"> | <img src="assets/sq_cardboard.jpg" width="350"> |

### 2. 3D design

All parts were modeled in Onshape, using the cardboard prototype as the reference.

- Battery and switch mounts
- Display mount
- Spider body side panels
- Head, top back and back pieces
- Print-in-place legs

The first parts were the battery and switch mounts, checked in the slicer before printing.

| Battery box | Switch mount |
|:---:|:---:|
| <img src="assets/sq_slicer_battery_box.png" width="350"> | <img src="assets/sq_slicer_switch_mount.png" width="350"> |

The first side panels were held together with magnets. They printed well, but the magnets were far too weak, so I redesigned them.

| First version (magnets) | Redesign |
|:---:|:---:|
| <img src="assets/sq_cad_panels_v1.png" width="350"> | <img src="assets/sq_cad_panels_v2.png" width="350"> |

| Head shell | Shell with camera posts |
|:---:|:---:|
| <img src="assets/sq_cad_head_shell.png" width="350"> | <img src="assets/sq_cad_camera_shell.png" width="350"> |

### 3. Manufacturing and wiring

- Moved the motor mounts together at the back, then hand-sawed openings so the wheels sit inside the base
- Cut two more pieces from the front to fit the spider head, and sanded them
- Rewired everything around the final layout, with most parts under the base
- Soldered a custom Pi hat for the IMU and voltage converter
- 3D printed the parts, then assembled and painted the spider

| Cut chassis | Wiring layout |
|:---:|:---:|
| <img src="assets/sq_chassis.jpg" width="340"> | <img src="assets/sq_wiring.jpg" width="340"> |

| Cameras, display and IMU added | Printed mounts |
|:---:|:---:|
| <img src="assets/sq_first_electronics.jpg" width="340"> | <img src="assets/sq_mounts_printed.jpg" width="340"> |

| Testing prototype shell | Final assembly before painting |
|:---:|:---:|
| <img src="assets/sq_assembly_blue.jpg" width="340"> | <img src="assets/sq_assembly_bench.jpg" width="340"> |

| Final wiring | Paint job done |
|:---:|:---:|
| <img src="assets/sq_wiring_final.jpg" width="340"> | <img src="assets/sq_paint_job_done.jpg" width="340"> |

### 4. Code

Everything is in Python, in [`code/`](code). Vision uses OpenCV and NumPy, with no trained models.

**Lane following**

```text
camera frame ─► keep yellow pixels ─► find center dashes ─► fit a line ─► steer toward it
```

If the line disappears or the robot gets bumped, the IMU heading is used to get back on track.

**Signs.** The robot finds the sign's black frame, classifies what is inside, and waits for several frames to agree before acting.

**Turns.** A smooth 90° arc that follows the IMU heading, then lines up with the new lane using the camera.

| Reading a sign (debug view) | Finding the sign frame |
|:---:|:---:|
| <img src="assets/screen_reading_sign.png" width="400" alt="Debug view while reading a right sign"> | <img src="assets/sign_detection.png" width="400" alt="Green boxes around four signs"> |

<p align="center">
  <img src="assets/stop_approach.png" width="800" alt="Three camera frames approaching a stop sign">
  <br><em>Coming up on a stop sign, as seen by the front camera</em>
</p>

| The course from the front camera | Finish mat |
|:---:|:---:|
| <img src="assets/course_view.jpg" width="400"> | <img src="assets/finish_mat.png" width="400"> |

**Main files**

```text
code/
├── robot_controller_auto.py    main program: menu, modes, driving logic
├── dash_detector_light.py      lane detection
├── location_detect_stop.py     where the robot is at an intersection
├── sign_reader_light.py        sign reading
├── turn_service.py             turns
├── mat_finder.py               finds the finish mat
├── ui_hud.py, menu_screen.py   screen and menu
├── robot_sounds_narrator.py    sounds and narration
└── sabertooth.py, imu_controller.py, ps5_controller.py    hardware drivers
```

Other files in the folder are earlier versions, quiz code and test tools.

### 5. Testing: what broke and how I fixed it

| Problem | Fix |
|---|---|
| Robot spun nonstop on first power-up | Corrected the motor controller switches and one motor's polarity |
| Magnets could not hold the panels | Redesigned the panels |
| Lane detector followed the crossroad's dashes | Sort dashes by shape before fitting the line |
| Side camera mostly saw the classroom | Repositioned the camera |
| New lighting made grass look like yellow dashes | Only count yellow that is surrounded by road |
| Turns lurched and overshot | Follow a target heading instead of a turn rate |
| Robot turned too early at rounded corners | Ignore the corner while the crossroad is still far away |

Most testing was on the real robot, with saved camera captures to replay and tune.

| A test run | On the practice mat |
|:---:|:---:|
| <img src="assets/sq_test_run.gif" width="340"> | <img src="assets/sq_course_top_view.jpg" width="340"> |

## How I used AI

My first coding sprint did not go well. What worked was a three-step loop:

```text
1. Plan with Claude      ─►  2. Claude Code builds it  ─►  3. Test on the robot
   (write a short spec)                                        │
        ▲                                                      │
        └──────────────────────────────────────────────────────┘
```

I rejected overcomplicated ideas and anything that did not work on the real robot.

## Controls and running it

| PS5 input | Action |
|---|---|
| Options | Open the menu (stops the motors) |
| Cross / Circle | Select / close the menu |
| Left stick | Drive |
| D-pad up / down | Drive forward / back |
| D-pad left / right | Automatic 90° turn |
| Hold L3 | Precision mode on/off |
| Hold Share | Start / stop autonomous mode |
| Hold L2 + R2 | Resume a stopped full course |
| Triangle | Mute sounds |
| Square / Circle | Snapshot / burst capture |

Menu modes: **Full Course**, **Manual**, **Lane**, **End** and **Intersection**.

On the robot's Raspberry Pi, from the `code/` folder:

```bash
python3 robot_controller_auto.py
```

It needs OpenCV, NumPy, pygame, Picamera2, pyserial, pydub and the Adafruit BNO055 library.

## More

The full week-by-week story is in my [engineering log](assets/engineering_log.md).

## Credits

Designed, built and programmed by Evaristo Campos de Abreu Ribeiro. Find me on [LinkedIn](https://www.linkedin.com/in/evaristoribeiro/).

Some of the fundamental drivers and the initial controller template were provided by Prof. Robert McLaughlin.

<sub>Fan project, not affiliated with Mojang or Microsoft. May include copyrighted elements from Minecraft.</sub>
