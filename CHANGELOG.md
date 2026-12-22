# Changelog

## 2.2.0

**New**
- Paste Matrix sets the cage from a 4x4 matrix on the clipboard, as written by Copy Matrix.
- Flat meshes can be warped: their cage is given some depth.

**Fixed**
- Flat faces stay flat away from the world origin, including after Collada export. Baked objects now have their origin at the centre of their geometry.
- Bake no longer puts the result slightly out of place far from the origin.
- A corner dragged too far inwards stops at its last valid position instead of flipping the cage.
- Corners respond again after a saved file is reopened.

## 2.1.0

First public version.
