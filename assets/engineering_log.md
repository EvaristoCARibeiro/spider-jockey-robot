# Engineering Journal: S1J1

University of Notre Dame  
Department of Computer Science and Engineering  
Robotics Studio CSE 40883



Evaristo Campos de Abreu Ribeiro  
Prof. Robert McLaughlin  
Fall 2026


## Engineering Log #1

**Date:** Aug 24, 2026 **\| Notes:** 1st Class (Intro)

**Goal (What were you trying to accomplish?)**  
Introduction to the class, overview of the project, and first steps with the kit

**Approach (How did you attack the problem?)**  
Took a few notes during class and submitted the 3D printable parts to the EIH

**Tests (What evidence did you collect?)**  
N/A

**Result (What worked, failed, or changed?)**  
Started this log journal (as suggested, for credit) and waiting for 3D parts.  

**AI use (What did you accept, reject, and modify?)**  
N/A


## Engineering Log #2

**Date:** Aug 26, 2026 **\| Notes:** Initial 3D printing and brainstorming

**Goal (What were you trying to accomplish?)**  
Collect 3D printed parts from EIH, leave them inside my KIT, and start brainstorming ideas

**Approach (How did you attack the problem?)**  
Over the summer, I already had an idea for my robot and started exploring it.   
My goal for this project is to create a robot that looks like a “Spider-Jockey” from Minecraft. Thus, the robot code S1J1, meaning Spider Jockey in a format like R2D2 and with the “1” easter egg because 1% is the chance of a Spider-Jockey spawning in minecraft.

**Tests (What evidence did you collect?)**  
** 

<p><img src="inspiration.png" width="260"></p>

 **  
Measured the size of the wood chassis of the KIT: 14 in by 8 in

Googled size of the spider components (may be adapted for feasibility):   
Head: 8 × 8 × 8 units  
Neck: 6 × 6 × 6 units  
Body: 10 × 8 × 12 units  
Legs: 8 × 2 × 2 units 

My idea is buying a Minecraft skeleton plushie and putting it on top of my 3D printed spider cover with velcro to make the Spider Jockey. According to Google AI (I might do a smaller skeleton than this):  
Full Height (Foot to Head): 32 units, Seated Height (Butt to Head): 20 units  
Options found: 

- Official Minecraft Product Skeleton Stuffed Plush Toy Gray 12" Jinx Mojang Gray

**Result (What worked, failed, or changed?)**  
Early to say, but finding a similar sized skeleton plushie could be hard. I would be ok with downsizing

**AI use (What did you accept, reject, and modify?)**  
Google AI mode was used along Google searches to define the size of the Spider Jockey pieces to be 3D printed. Also asked the same Google AI thread about the skeleton plushie.  

## Engineering Log #3

**Date:** Aug 31, 2026 **\| Notes:** 2nd Class (CAD)

**Goal (What were you trying to accomplish?)**  
Build rolling chassis of robot and design Quiz 1 3D parts.

**Approach (How did you attack the problem?)**  
Built the robot during class collecting feedback from the professor/TA and designed parts right after class.

**Tests (What evidence did you collect?)**  
Final measurements for .5 wooden screw hole: 8mm diam. head, 4mm diam. body, 2.5mm head height.  
Battery size:  

<p><img src="battery_measure_1.jpg" width="260"> <img src="battery_measure_2.jpg" width="260"> <img src="slicer_switch_mount_v1.png" width="260"> <img src="slicer_battery_box_v1.png" width="260"> <img src="slicer_battery_box_v2.png" width="260"> <img src="slicer_switch_mount_v2.png" width="260"></p>

     
ThinkerCAD: “Robotics Studio Class 2 Example” (simple cube example from class).  
OnShape: Battery and Switch Mounts v1 and v2:  
v1    v2    

**Result (What worked, failed, or changed?)**  
Version 1 of my Quiz 1 parts (battery and switch mounts), looked ok, but after further inspection in the Bambu software I realized some fails:

1) Missing S1J1 text   
2) Screw and screw head holes with wrong dimensions  
3) Parts could use visual small improvements 

On the other hand, the parts:

1) Apparently fulfill all Quiz 1 requirements  
2) Are efficient (not long to print and only the switch holder uses supports: only 0.13g of supports vs. 3.56g total)

Parts submitted to the EIH on September 1st.

Rolling chassis design will be customized to bring back wheels “inside” and make the overall robot thinner. Will visit the EIH workshop soon to reposition motors and cut wood soon.

**AI use (What did you accept, reject, and modify?)**  
N/A  

## Engineering Log #4

**Date:** Sep 1, 2026 and Sep 4, 2026 **\| Notes:** Chassis and Quiz 1

**Goal (What were you trying to accomplish?)**  
Customize wooden chassis at the EIH and test/install 3D parts printed for Quiz 1

**Approach (How did you attack the problem?)**  
For chassis: re-positioned the metal motor mounts as close as possible to each other and centered in the back of the chassis. Traced on the wood the area where the wheels need to roll. Cut these wooden pieces out using a hand saw and re-installed motors/wheels. Ran robot with my hands to check clearance. Turning tests with the motors will only be possible when electronics are done and connected to the PS5 controller.

For parts: picked them up from the EIH when print was one, tested interface with battery/switch, double-checked the Quiz 1 guidelines, and installed them on the robot using .5 Wood Screws.

**Tests (What evidence did you collect?)**  
Quiz 1 3D parts:  

<p><img src="mounts_printed.jpg" width="260"> <img src="chassis.jpg" width="260"></p>

 Chassis:   

**Result (What worked, failed, or changed?)**  
I attached the parts to the robot using wood screws. The interface between the screws and plastic was perfect and the parts seem appropriate for my idea of how I want the robot to be. 

**AI use (What did you accept, reject, and modify?)**  
N/A  

## Engineering Log #5

**Date:** Sep 7, 2026 **\| Notes:** 3rd Class (Pi)

**Goal (What were you trying to accomplish?)**  
Setup Raspberry Pi 5 and backup (connect to wifi, ssh/vnc into it, and connect our [nd.edu](http://nd.edu) Google Drive).

**Approach (How did you attack the problem?)**  
As a class, we followed the instructions from the .pdf guide. I ran into some connection problems, but was able to solve it through updating the Raspberry Pi OS using the ND Device network.

**Tests (What evidence did you collect?)**  
Didn’t collect any evidence besides the working Pi. After the Google Drive finishes syncing up, I will move to the PS5 controller settings.  
I left the Pi connected after class and came back at \~9pm to finish setting up the controller and the SD backup. 

**Result (What worked, failed, or changed?)**  
Connecting the Raspberry Pi to wifi and finding a reliable way to connect to it was harder than expected and different from the manual. In the end, this worked out well and I connected the Pi to my Raspberry Pi account and am able to use Pi connect as a better alternative to VNC. I also completed the SD card backup.  
Besides that, I connected the PS5 controller and used [https\://hardwaretester.com/gamepad](https://hardwaretester.com/gamepad) to make sure the controller was actually connected and working.

**AI use (What did you accept, reject, and modify?)**  
Some eventual Google AI searches for troubleshooting the WiFi connection. Nothing much, besides using terminal commands like “hostname \-I”  

## Engineering Log #6

**Date:** Sep 14, 2026 **\| Notes:** 4th Class

**Goal (What were you trying to accomplish?)**  
Learn about circuits and build the first circuit for our robot. This means having the robot run with the Pi and controller we set up last class.  
Quiz 1: battery and switch mounts turned it to Prof. McLaughlin and received full approval

**Approach (How did you attack the problem?)**  
Followed class instructions to prepare wires, wired the robot according to the schematics on the slides, and got it checked out by Priscilla.   
After firing the Raspberry Pi up and running the test code the robot started spinning indefinitely in one direction. Prof. McLaughlin pointed out that that could be a data issue or motor controller setting issue.   
I fixed the motor controller switches and it worked, but the polarity of one motor was wrong.   
I decided to fix it by switching the terminals of one of the motors physically.

**Tests (What evidence did you collect?)**  
No videos from when the robot was spinning indefinitely, but it was a clear fail related to the motor controller. After fixing that and fixing the polarity of the motors, this is how the robot performed:

**Result (What worked, failed, or changed?)**  
Both my Battery Mount and Switch Mount received approval from the professor.  
Robot fully wired up and got approval from Priscilla to fire it.  
Robot running appropriately with the PS5 remote.

[https\://drive.google.com/file/d/16UCXEtjfAI3eMQxIQv7F2y9tysiWconh/view?usp=sharing](https://drive.google.com/file/d/16UCXEtjfAI3eMQxIQv7F2y9tysiWconh/view?usp=sharing)

**AI use (What did you accept, reject, and modify?)**  
N/A


## Engineering Log #7

**Date:** Sep 20, 2026 **\| Notes:** Preparation Leading to 5th Class

**Goal (What were you trying to accomplish?)**  
Organize the final layout of components on the robot and re-wire everything.

**Approach (How did you attack the problem?)**  
Reorganized the components on the rolling chassis given the direction of the wires.  
Cut and crimped new wires according to the new dimensions needed for the layout.  
Soldered wires to a custom Pi hat for the IMU and voltage converter with the wiring diagrams from class.

**Tests (What evidence did you collect?)**  
Fired the PS5 code once again after re-wiring everything.

**Result (What worked, failed, or changed?)**  
Given that the robot worked exactly like the video in the last log, I was able to assume that the energy, raspberry pi, motor, and voltage controller wires were all appropriate, because the movements lie in all of these. The IMU wiring will be tested in the future.

 

<p><img src="wiring.jpg" width="260"></p>

 

**AI use (What did you accept, reject, and modify?)**  
N/A  

## Engineering Log #8

**Date:** Sep 21, 2026 **\| Notes:** 5th Class

**Goal (What were you trying to accomplish?)**  
Learn about the wiring and usage of the cameras, IMU, and display  
Learn more details about the Quiz 2 requirements and final course

**Approach (How did you attack the problem?)**  
Listened to the lecture, wired the cameras, display and IMU (later re-wired as a part of my custom Pi-Hat), and experimented with the test code and sample code made with AI.

**Tests (What evidence did you collect?)**  
No real tests performed. I was just using the test/sample code to see if the new additions were connected properly and it looks like they were.

**Result (What worked, failed, or changed?)**  
Cameras, IMU, display connected properly. I will need to have my final design/case in mind to set on positions for the cameras ASAP.

 

<p><img src="first_electronics.jpg" width="260"></p>

 

**AI use (What did you accept, reject, and modify?)**  
Used Claude to write simple/disposable code just to test the IMU.  

## Engineering Log #9

**Date:** Sep 28, 2026 **\| Notes:** 6th Class (lane centering)

**Goal (What were you trying to accomplish?)**  
Learn about the wiring and usage of the cameras, IMU, and display  
Learn more details about the Quiz 2 requirements and final course

**Approach (How did you attack the problem?)**  
Used test code to collect evidence of the camera position.  
Brainstormed a few architectures for my quiz 2 code.

**Tests (What evidence did you collect?)**  
**Center:  

<p><img src="camera_test_center.png" width="260"> <img src="camera_test_left.png" width="260"> <img src="camera_test_right.png" width="260"></p>

 Left:**    
**Right:**   

**Result (What worked, failed, or changed?)**  
All sensors seem to be working so far and robot is in a good place for me to start coding the lane centering algorithm slowly.

**AI use (What did you accept, reject, and modify?)**  
N/A


## Engineering Log #10

**Date:** Oct 4, 2026 **\| Notes:** Box prototype

**Goal (What were you trying to accomplish?)**  
Create a prototype of my Minecraft Spider case

**Approach (How did you attack the problem?)**  
Used cardboard, a knife, and (a lot) of hot glue to create a prototype of my case.

**Tests (What evidence did you collect?)**  
Because the spider proportions don’t fit the proportion of the wooden base well, I drew many versions of the minecraft spider on a whiteboard trying to change the proportions. I used my girlfriend’s opinion for a test of what looked good and what was very off. 

**Result (What worked, failed, or changed?)**  
I was able to find a design I was happy with. I built the top view first using cardboard (top part of the robot), and then created the side walls from it.  
It looks very decent so far\! This cardboard prototype will help me design all the parts in 3D. 

 

<p><img src="cardboard.jpg" width="260"></p>

 

**AI use (What did you accept, reject, and modify?)**  
N/A  

## Engineering Log #11

**Date:** Oct 5, 2026 **\| Notes:** 7th class (work time)

**Goal (What were you trying to accomplish?)**  
Start coding the Quiz 2 lane centering code and design a display mount.

**Approach (How did you attack the problem?)**  
Quickly designed a display mount in OnShape and sent to the EIH.  
Slowly implementing the code by:

1) Following my initial/general brainstorming of the codebase architecture  
2) Brainstorming and writing a spec with Claude Chat for each featured to be implemented (this is done inside a Claude Project with all the physical information about the robot  
3) Give spec to Claude Code and see how it implements it. I’m doing some fine tuning directly with Claude Code

**Tests (What evidence did you collect?)**  
All tests for both manual and auto modes were done by me on the actual robot. Most of the testing and iteration needed was during tuning the PID coefficients.

**Result (What worked, failed, or changed?)**  
My first coding spring wasn’t great and I did a poor job of using and understanding AI, so I decided to try again.  
After starting over in the 3-step structure approach, the process was very smooth. These were my main interactions with AI:

1) Edit robot controller, create to states (manual/auto), and flip between them while holding button  
2) Using given code, display image of main camera on the screen and draw road line using yellow dashes only  
3) Using the position of the yellow line and considering the camera center on the robot, create a simple PID control to solve the x error for a given y value

After this, I did some manual adjustments in the code such as improving organization, tuning the PID coefficients, increasing the robot speed, and implementing a sub-state inside manual for precision.

During this class, I also designed the display mount using OnShape and installed it during the week.

**AI use (What did you accept, reject, and modify?)**  
Claude Code with model Opus 5.5 over SSH was used extensively for brainstorming ideas/centering algorithms, writing specs for the coding agent, and actually coding. At this stage, I rejected all ideas and code that implemented unnecessary overengineering features and anything that didn’t work when I tested on the robot. I listed my modifications above.  

## Engineering Log #12

**Date:** Oct 9, 2026 **\| Notes:** 3D Design of Minecraft Spider (partial)

**Goal (What were you trying to accomplish?)**  
Design the 3D printable structure that goes around my robot

**Approach (How did you attack the problem?)**  
Designed all the side parts for the spider I’m envisioning using Onshape. Sent and already grabbed the print from the EIH.

**Tests (What evidence did you collect?)**  
Because all panels were printed separately, I made an assembly in Onshape to make sure everything was roughly fitting as I designed it. 

**Result (What worked, failed, or changed?)**  
The structure was printed well as designed, but it didn’t work as expected. I attached magnets to holes in the 3d printed plastic to hold the panels together, but they were far from strong enough to hold it well.

**AI use (What did you accept, reject, and modify?)**  
N/A

 

<p><img src="cad_panels_v1.png" width="260"></p>

   
Body sides of my Minecraft Spider design


## Engineering Log #13

**Date:** Oct 12, 2026 **\| Notes:** Quiz 2 Report

**General State-Machine View of my code:**  
 

<p><img src="state_machine_early.png" width="480"></p>

 

**Tests (What evidence did you collect?)**  
Photos of Quiz 2: \[?\]  

**Result (What worked, failed, or changed?)**  
Feedback received on Quiz 2: \[?\]  

**AI use (What did you accept, reject, and modify?)**  
AI used to create the diagram above.   
If needed, AI will be used on the day of the quiz to adjust yellow range inside **dash\_detector.py**  
Current yellow range: HSV (18,25,170)–(40,255,255)


## Engineering Log #14

**Date:** Nov 2, 2026 **\| Notes:** Wiring Sound System and Cutting Base

**Goal (What were you trying to accomplish?)**

- Cut two pieces out of the front-side robot base to help me fit my Minecraft Spider theme better  
- Wire the sound system according the instructions from class and organize it in the robot

**Approach (How did you attack the problem?)**

- Manually cut the two desired pieces and used the EIH belt sander to make it smoother  
- Wired the sounds system, tested it worked, and mounted it on the robot following my organized pattern (with most pieces underneath the wood base). I had to change the location of a few other electronics to fit everything.

**Tests (What evidence did you collect?)**

- Played a song on Youtube after wiring the sound system both off and on the robot to test it worked. Used my fingers to make sure both channels were working.

**Result (What worked, failed, or changed?)**

- I’m happy with the physical build quality and organization. The sound system works well.   
- I’ll only be able to fully know that the cuts were good and big enough when my Spider head is printed and I mount it on the robot. 

**AI use (What did you accept, reject, and modify?)**  
N/A (physical build)  

## Engineering Log #15

**Date:** Nov 5, 2026 **\| Notes:** More 3D Design and Print \+ Ambient Sound 

**Goal (What were you trying to accomplish?)**  
Redesign the spider sides with the learnings from a few weeks ago  
Code the randomized ambient sound in manual mode \+ prepare the area for the sounds needed in the auto mode intersection detection code

**Approach (How did you attack the problem?)**  
Redesigned the spider side panels using lessons from Oct 9 (weak magnets)  
Brainstormed the sound logic with Claude, using the Week 9 slides

**Tests (What evidence did you collect?)**  
Checked idles play only when still, and steps play on joystick movement

**Result (What worked, failed, or changed?)**  
Ambient sounds and step sounds work in manual and precision mode  
New parts: printed and picked up from the EIH; fit and strength compared to the magnet version \[?\]  

<p><img src="cad_head_shell.png" width="260"> <img src="cad_panels_v2.png" width="260"></p>

**AI use (What did you accept, reject, and modify?)**  
Used AI to explore different ideas for my Minecraft themed ambient sound. Also used Claude Code to code the ambient sound logic that pulls from the official minecraft sound files I downloaded. 


## Engineering Log #16

**Date:** Nov 7, 2026 **\| Notes:** Intersection Detection

**Goal (What were you trying to accomplish?)**  
Start working on intersection detection:

1) Understand better what are the requirements, suggestions from Prof., and different approaches  
2) Define one architecture/approach and start working on it (taking photos of the intersection, etc)   
3) Start coding

**Approach (How did you attack the problem?)**  
Read the slide deck with Claude and listed the lab mission: define inputs/outputs, document the approach, start experiments  
Defined some potential references: signs on the left on the grass, almost always a right branch, and the side USB camera facing right.

**Tests (What evidence did you collect?)**  
Drove through an intersection and captured frames from both cameras at each step:

**Result (What worked, failed, or changed?)**  
Problems with AUTO conflict with crossing an intersection  
Discovered current positioning of cameras doesn’t work

<p><img src="course_view.jpg" width="260"></p>

**AI use (What did you accept, reject, and modify?)**  
Little AI usage for test code and brainstorming. Mostly was measuring the track and tacking screenshots myself


## Engineering Log #17

**Date:** Nov 11, 2026 **\| Notes:** Intersection, Signs, and 3D parts

**Goal (What were you trying to accomplish?)**  
Keep working on intersection detection  
Start sign detection   
Install newly printed parts

**Approach (How did you attack the problem?)**  
1) Wrote a spec with Claude for the location service (runs only in AUTO, restarts at “continue travel”)  
2) Added a flag to test detection while pushing the robot by hand  
3) Switched the front camera to the full sensor view and flipped the side camera image  
4) Built a standalone sign reader, then a v2 where the box follows the sign and the robot says “left”, “right”, “straight”, or “stop”  
5) Installed the newly printed parts

**Tests (What evidence did you collect?)**  
Took front and side camera snapshots at each step of the intersection. Tested the sign reader on drawn test images.

**Result (What worked, failed, or changed?)**  
The front camera now sees 75% of the sensor width instead of 50%. The snapshots showed that the lane detector picks up the crossroad’s horizontal dashes, and that the side camera was mostly seeing the classroom, so it needs to be tilted down. The sign reader worked on test images but still needs real frames. New parts fit \[?\]

<p><img src="assembly_blue.jpg" width="260"></p>

**AI use (What did you accept, reject, and modify?)**  
Used Claude to write the specs and Claude Code to implement them. Modified the sign reader so the box moves with the sign and speaks the result.




## Engineering Log #18

**Date:** Nov 13, 2026 **\| Notes:** Fine tuning intersection detection for Quiz 3

**Goal (What were you trying to accomplish?)**  
Tune already working intersection detection code before Quiz 5  
Test finalized intersection detection and sign recognition code

**Approach (How did you attack the problem?)**  
1) Gave my coding agent’s report of the zone triggers to Claude and tuned where each zone starts  
2) Moved “read sign” closer to the intersection, based on how big the sign looks  
3) Added a small speed trim to fix drift, a stop in the pause zone, and slow speed through the intersection  
4) Cross-checked the class slides to see what was still missing for the quiz

**Tests (What evidence did you collect?)**  
Ran the robot through the intersection and used snapshots at measured distances to adjust the trigger values \[?\]

**Result (What worked, failed, or changed?)**  
The intersection code made for left turns also handled T intersections, so I kept it instead of “correcting” it. On a 4-way with the red hexagon sign, “read sign” didn’t trigger at all. The cross-check showed I was still missing pauses at every zone change, the turn zone audio, and a Sign Reading mode. Quiz result \[?\]  
Follow-up (Nov 16): upgraded the sign reader to draw the box on the sign’s black frame and handle dim light. On synthetic images it never read a wrong sign and ran at about 39 fps.

**AI use (What did you accept, reject, and modify?)**  
Used Claude for tuning specs and the requirements check, and Claude Code to implement. Rejected a change to the intersection code because my tests showed it already worked.




## Engineering Log #19

**Date:** Nov 23, 2026 **\| Notes:** Free class: working on final 3d parts

**Goal (What were you trying to accomplish?)**  
Model all final 3D parts needed: head and back top pieces, improve back piece, print-in-place legs

**Approach (How did you attack the problem?)**  
Modeled the head, the top back piece, an improved back piece, and print-in-place legs in Onshape, using what I learned from the earlier panels. Sent them to the EIH \[?\]

**Tests (What evidence did you collect?)**  
Onshape models of the new parts (below) to check proportions and fit before printing.

**Result (What worked, failed, or changed?)**  
All final parts were modeled. Still need to print, check the leg joints, and see if the head fits the cuts I made on the base \[?\]

**AI use (What did you accept, reject, and modify?)**  
N/A (CAD work) \[?\]



 

<p><img src="cad_small_mount.png" width="260"> <img src="cad_camera_shell.png" width="260"></p>

   
  


## Engineering Log #20

**Date:** Dec 5, 2026 **\| Notes:** Assembly and paint

**Goal (What were you trying to accomplish?)**  
Assemble the printed spider parts on the robot and paint them

**Approach (How did you attack the problem?)**  
Put the printed pieces together, painted them in Minecraft spider colors, and mounted them on the robot \[?\]

**Tests (What evidence did you collect?)**  
Photos of the parts before and after painting.

**Result (What worked, failed, or changed?)**  
The robot now looks like my Spider Jockey \[?\]. Some things to adjust: fit of the pieces, camera view, and access to the electronics \[?\]

<p><img src="assembly_bench.jpg" width="260"> <img src="paint_job_done.jpg" width="260"></p>

**AI use (What did you accept, reject, and modify?)**  
N/A (physical build) \[?\]




## Engineering Log #21

**Date:** Dec 10, 2026 **\| Notes:** Code turns, adapt sign reading, test in Corbett

**Goal (What were you trying to accomplish?)**  
Code the turns at intersections  
Adapt sign reading to work while driving the course  
Test everything in Corbett

**Approach (How did you attack the problem?)**  
1) Worked on the turn routines and the stop zones for the exam course  
2) Tuned them using captures from around 4 pm, which match the exam lighting  
3) Added a finishing step: when the robot sees the black finish mat, it drives to the middle, dances, and plays a song

**Tests (What evidence did you collect?)**  
Recorded runs and checked the captures. Tests in Corbett \[?\]

**Result (What worked, failed, or changed?)**  
Turning and finish logic are in place. I decided to tune the logic and not the colors or lighting. Also fixed Esc so it closes the whole program.

<p><img src="course_top_view.jpg" width="260"> <img src="test_run.gif" width="260"></p>

**AI use (What did you accept, reject, and modify?)**  
Accept: turn, stop zone, and finishing logic from Claude Code    
Reject: overcomplicated algorithms, camera-based turning




## Engineering Log #22

**Date:** Dec 11, 2026 **\| Notes:** Mostly aesthetic changes, organizing code

**Goal (What were you trying to accomplish?)**  
Make the robot screen Minecraft themed and easier to read  
Fix problems from my last recordings  
Organize the code

**Approach (How did you attack the problem?)**  
1) Listed everything on my screen, made a mockup with Claude, and wrote specs for the new screen and start menu  
2) Had Claude Code build the title menu (Lane Centering, Sign Reading, Full Course), with Options stopping the motors  
3) Fixed the late turn, missed stop zone, and IMU recovery on carpet  
4) Made the sign box fit the black frame and the label fade out

**Tests (What evidence did you collect?)**  
Tested on a small track in a different room and replayed my recordings.

**Result (What worked, failed, or changed?)**  
In replay, the robot now stops 16 frames earlier before the turn. Share now restarts the mode I’m in instead of always Full Course. Lane Centering shows only the lane.

**AI use (What did you accept, reject, and modify?)**  
Accepted the mockup, specs, and fixes. Modified how Share and the Lane Centering screen work after testing them.




## Engineering Log #23

**Date:** Dec 12, 2026 **\| Notes:** Polishing everything, standalone turn and end

**Goal (What were you trying to accomplish?)**  
Polish everything  
Add standalone modes for the turn (Intersection) and the end of the course (End)

**Approach (How did you attack the problem?)**  
1) Redid the menu to look like the Minecraft title screen, with five modes: Full Course, Manual, Lane, End, and Intersection  
2) Built Intersection mode (one junction: read, turn, re-center, stop) with its audio  
3) Built End mode with a new mat finder that doesn’t depend on fixed colors, then a dance  
4) Added L2+R2 to resume Full Course where it stopped  
5) Changed the drive trim from -0.05 to -0.07

**Tests (What evidence did you collect?)**  
Test runs on the robot, including an End mode run. Checked the early turn fix against about 60 recorded stops.

**Result (What worked, failed, or changed?)**  
End mode had a perfect run, but the dance ended facing left, so the robot now rotates back to straight. Fixed a too-early turn caused by the rounded green corners. Also checked the scoring sheet and added “continue travel” after the intersection.

**AI use (What did you accept, reject, and modify?)**  
Used Claude Code for the changes. Accepted only one of the four scoring gaps it suggested (kept the rest as is). Also used Claude to help fill out this journal.
