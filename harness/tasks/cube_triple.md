Scene family notes (coloured cubes and ghost goals):
- The solid cubes are small and identical in size. Grasp each one top-down with the fingers closing across two
  opposite faces; a cube's faces repeat every quarter turn, so use the face-aligned yaw closest to the current one.
- Translucent "ghost" cubes mark the goals. They are visual only: they do not collide, cannot be grasped, and the
  gripper and cubes pass through them. A cube is placed when it sits inside the ghost of its own colour: centred
  on it horizontally AND at its height (ghosts drawn on top of each other mean a stack).
- Where ghosts and solid cubes overlap they are hard to tell apart: compare the top, front and side views.
- probe ignores the translucent ghosts: on a ghost's pixels it returns the surface behind it (the table, or a
  solid cube inside it). Locate a ghost with `plane_z` set to its centre height (half a cube above its support),
  or from the top camera.
- A cube of another colour sitting in a ghost must be moved away first, to a free spot away from all ghosts.
  Take towers apart from the top. Build towers bottom, middle, top, checking each level in the side view.
- Release cubes low and gently so they do not bounce or tip; a cube that lands tilted must be re-grasped.
- A cube counts as placed only when it is released and resting: open the gripper and lift away before you
  call finish. A cube still held, or touched by the fingers, at its ghost does not count.
