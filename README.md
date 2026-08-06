# HOMEWORK 5 - THE VAULT
By Chase Brock

A randomly generated first-person maze with traps and powerups, built with pygame and OpenGL.

Ten artefacts are scattered throughout the vault: five helpful, and five harmful.
They all spawn bone-white and only ever show their true colour once you have
triggered one of that kind, so the five platonic shapes are the only
clue you get. Each solid covers one boon and one bane, and tells you what sort
of thing is about to happen but never whether you want it.

Spike racks hang in the ceiling of straight corridors and hit the floor on an interval.
While a rack is down the corridor is blocked, so they cannot be squeezed past.
If one lands on you it puts you back at the entrance with the clock still
running.

Try to reach the blue portal on the other side of the maze as fast as possible! But beware, you only have 20 seconds of minimap before it can't be opened anymore, so use it wisely!

## Controls:

W A S D: walk
mouse: look
SHIFT: sprint
ESC: release / recapture the mouse
H: show an arrow to the exit (if you have one)
F: drop a flare (if you have one)
SPACE: survey the vault (if you can)
TAB: hold for the minimap
R: restart this vault
N: new random vault
[ ] (square brackets): shrink / grow the grid, then re-randomise
F1: show / hide the key panel

## Textures

The textures wall.png, floor.png, ceiling.png, exit.png, glow.png and
path_hint.png must be in the same folder as this file.

Ceiling, wall, and floor textures sourced from `https://architextures.org/textures`. Portal sourced from Google images. Path hint sourced from me and `photopea.com`.