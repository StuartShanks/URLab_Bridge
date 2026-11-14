# Robot workbench render fixture

This self-contained MuJoCo scene is the reusable visual acceptance fixture for
the typed render server. It uses primitives and a built-in checker texture, so
XML upload needs no sidecar assets.

- `hero`: three-quarter view of the blue articulated arm, dark gripper, orange
  block, green cylinder, yellow ball, and checker workmat.
- `overhead`: layout and occlusion check.
- `gripper_detail`: close view of the wrist, fingers, and grasp targets.
- `key`, `rim`, and `fill`: explicit white/warm lights with bounded physical
  intensities. No default headlight or environment fill is assumed.

The deterministic qpos is four arm joints followed by three free-joint records:
`[18, -28, -52, 22]` degrees expressed in radians, then each object's
`x y z qw qx qy qz`. The preview script preserves the authored object poses.

Run `scripts/preview_robot_workbench.py` with the usual `URLAB_RENDER_SERVER`,
`URLAB_RENDER_TARGET`, and `URLAB_UPROJECT` variables. Set
`URLAB_CAMERA_MONITOR=1` to publish the exact RGBA capture to the persistent
OpenCV monitor.

Light intensities are physical (lux for the directional key, candela for the
spot and point lights), so the scene renders at the same brightness in URLab
and in MuJoCo's Filament renderer.
