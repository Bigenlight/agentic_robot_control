Scene family notes (building an arch from bars):
- This scene allows `tilt` in move_to (see TILT in get_task_info). It replaces the general rule that the gripper always
  points straight down.
- All bars have the same square section; the beam is longer than the pillars. Read each bar's centre and direction
  from the top view, and measure lengths and heights instead of guessing them.
- Grip a lying bar across its width, so the fingers close perpendicular to its long side. Turning the hand by a quarter
  turn of tilt then turns the bar from lying to standing. Lift it well clear of the table first: its ends sweep down.
- Lower a standing bar with guarded=true until it touches the table, check in the images that it is vertical, and
  only then open. Then back the hand straight out along the direction it points, away from the bar. Raise the hand
  clear of everything before you change the tilt or call go_home.
- Plan where both pillars and the open fingers will be before you place the first one. The fingers open along their
  closing direction and need free space there, also next to a pillar that already stands.
- Choose the pillar spacing from the beam's length: the opening must be clearly visible, and the beam must reach well
  onto both tops.
- Standing bars tip over easily. Move around or above them, not through them, and check after each step that they
  still stand. The front and side views show whether a bar is upright.
- Nothing counts while a bar is held or touched: open the gripper and move away before you call finish.
