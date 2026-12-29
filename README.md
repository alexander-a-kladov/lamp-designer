# Lamp Designer

An interactive desktop app for designing decorated lamps: revolved bodies, grayscale-image relief and bent tubes, with STL and OBJ export. All dimensions are in millimetres.

## Install and run

Requires Python 3 and OpenGL.

```
pip install numpy pillow PySide6 pyvista pyvistaqt manifold3d
python lamp_designer.py
```

The app opens your last saved project, if it still exists.

## Quick start

1. On the **Bodies** tab, draw a closed cross-section. It is revolved around the red axis.
2. On the **Decoration** tab, add a layer, load a grayscale image and choose what to apply it to.
3. On the **Tubes** tab, draw each tube path and set its shape, diameter and wall thickness.
4. **Save** the project, then **Export**.

## Editor controls

| Action | How |
|---|---|
| Add or move a point | Left click or drag |
| Delete a point or line | Right click, or hover and press Delete / Backspace |
| Make lines horizontal / vertical | Hold Shift while dragging a point; it slides along the nearest line |
| Rotate the axis in 15° steps | Hold Shift while dragging the diamond |
| Toggle straight / curved edge | Shift+click the edge or tube segment |
| Undo | Ctrl+Z (points and axis) |
| Lock both drawings against editing | **Lock drawing** in the top bar, or Ctrl+L |
| Zoom | Mouse wheel |
| Pan | Middle drag or Alt+drag |
| Move a whole body | **Move body tool**, or Ctrl+drag |
| Move a body only sideways or only up/down | Hold Shift while moving it |
| Move / rotate the axis | Drag the red square / diamond |

On macOS, use Cmd in place of Ctrl.

Keep each polygon on one side of its axis and do not let its edges cross.

## Sizes

**Show sizes** (under "Blueprint and view") draws, in mm: the whole lamp's width and height in front view (green), the selected body's diameter and height or the selected tube's span and path length (red), and the straight-line length of edges at the point under the cursor (white). Decoration relief is not included.

Number fields and lists react to the mouse wheel only after you click into them.

## Bodies

- **Add, Duplicate, Remove** manage the list. The checkbox beside a name shows or hides that body. Hidden bodies are not exported.
- Each body has its own color or texture, texture repeat count and axis (X, Z, rotation).

## Tubes

- **Add, Duplicate, Remove** manage the list. The checkbox beside a name shows or hides that tube.
- Each tube has its own path, size, color or texture, and decoration layers.
- Path segments can be straight or curved. **Corner bend radius** rounds the corner between two straight segments.
- Hovering over a body or tube in either editor shows its name.
- **Round** or **Keyhole** cross-section. A keyhole is a round head plus a straight stem with a rounded end, set by stem width and length. **Section rotation** turns it around the path. The wall is limited to less than half the stem width.

## Joints and threads

- **Holes for tubes** (body) subtracts every tube from that body. **Holes for other tubes** (tube) lets a tube receive other tubes. **Clearance** belongs to the part being cut, and a hole only goes as far as the tube path does.
- **Screw thread** (round tubes only) puts a printable thread on the start or end of the path. Any hole cut where the threaded end sits gets the matching internal thread.
- Each threaded end gives a thread to **one part only**: of the bodies (or tubes) with holes that it passes through, the one nearest the tip. The others get a plain clearance hole.
- The thread is cut into the existing wall and no material is added. For more turns, draw the wall thicker where the tube screws in (ideally at least two pitches).
- Keep the threaded end straight for at least the thread length, and end it just past the wall it screws into. Thread depth is up to 1 mm and needs a tube wall of at least 1.6 mm for full depth.
- Print a test joint first. 0.2–0.4 mm clearance is a typical starting point.
- A tube with holes is shown in its color, without texture.

## Decoration

White is high and black is flat (**Invert gray** reverses this). A negative height engraves. Keep it shallower than the material.

Each layer has: repeats around, height, **From / To** (percent of the body's perimeter from "start", or of the tube's length), tile width, rotation, twist and smoothing. The decorated stretch of a body is highlighted in blue.

## Blueprints

1. **Blueprint…** loads an image behind both editors.
2. **Calibrate**: click two points and enter the real distance between them.
3. **Set zero**: click the point that should be X = 0, Z = 0.
4. **Move print** and the opacity slider adjust it.

Projects store the image's path, not the image. The app cannot rotate or correct a skewed scan.

## Preview

- **Shape only** hides decorations and uses a coarse mesh for fast editing.
- **3D preview options** set live update while dragging and manual update. In manual mode the **Apply** button turns red when edits are waiting.
- **Edit triangles** (top bar) lowers the preview detail to save time and memory. **Export triangles** sets the detail of STL and OBJ files separately. The status bar shows the preview triangle count.

## Files and export

- A `*` in the title means unsaved changes.
- **STL**: one file per visible part, without color. You choose the allowed surface deviation for simplifying: 0.02 mm by default, larger for smaller files, 0 for full detail.
- **OBJ**: one file with colors and textures, not simplified. In Blender, set Z as the up axis when importing. Holes are included.

## Limitations

- No automatic lips, sockets or screw holes.
- Parts are exported as separate solids. Join them in Blender if needed.
- Tight tube bends and thick decoration on sharp corners can make surfaces intersect. Check files in your slicer before printing.
- A lamp that holds a bulb gets hot. Use LED bulbs, choose a heat-tolerant material, and use certified electrical parts.
