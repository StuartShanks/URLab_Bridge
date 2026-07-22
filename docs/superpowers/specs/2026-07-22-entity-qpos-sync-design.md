# Entity qpos Sync Fix — Design

> Spec for the client-side fix to the quick-converted-entity mirror desync that
> blocks picking existing Unreal/Fab scene objects.

**Goal:** Make the bridge client's local `data.qpos` reflect the live position of
free-based entities (quick-converted dynamic scene bodies), so that any consumer
which drives MuJoCo kinematics from `qpos` — the whole-body RRT planner in
particular — plans against where those bodies *actually are*, not where they were
at handshake.

**Architecture:** A minimal, additive change to one method
(`URLabClient._absorb_step_reply`, the non-articulation entity loop). Each step
reply already ships every entity's live world pose as `xpos`/`xquat`. Today the
client writes those into `data.xpos`/`data.xquat` only. For a free-based entity a
free joint's generalized coordinates *are* its world pose — `qpos = [pos(3),
quat-wxyz(4)]` — so we additionally write the same wire values into the entity's
free-joint slice of `data.qpos`. No server change, no wire-format change.

**Tech stack:** Python 3, `mujoco`, `numpy`; `pytest` (existing
`tests/test_entities.py` conventions).

## Global Constraints

- No server/engine change and no wire-protocol change — client-only fix.
- No new dependencies.
- Additive: existing `data.xpos`/`data.xquat` writes and the `root_pos_w` /
  `root_quat_w` accessors keep behaving exactly as they do now.
- Fixed-position entities (no free base, `qpos_offset is None`) must be left
  untouched — they have no qpos to write.
- Articulations routed through `entities` must remain handled by
  `_mirror_state_into_data` (the existing `isinstance(entity, _Art)` skip stays).

---

## Background: the defect

Traced end-to-end (client `src/urlab_client/client.py` + engine
`Source/URLab/Private/`). The engine side is **consistent**; the defect is
entirely client-side.

- **Engine build** (`MjPhysicsEngine.cpp:180-220`): each Simulate-start makes a
  fresh `mj_makeSpec()`, bakes every `UMjQuickConvertComponent` (plus a
  `FreeJoint` for dynamic ones) into it, and compiles. The handshake `mjb`
  therefore includes dynamic scene bodies with correct qpos layout — provided the
  convert happened before Simulate (the authoring flow does exactly this).
- **Engine step reply** (`RpcDispatcher.cpp` `BuildEntitiesBlock`, 949-982):
  per-entity live state is `xpos`/`xquat` (Cartesian). The
  `qpos_offset`/`qvel_offset`/`free_joint` fields are *layout indices* for puppet
  write-back, not live qpos values.
- **Client apply** (`client.py` `_absorb_step_reply`, entity loop ~1426-1440):
  writes `xpos`/`xquat` into `data.xpos`/`data.xquat`, deliberately overriding
  `mj_forward`. **Entity `data.qpos` is never written** — it stays frozen at the
  handshake value. Articulations get live qpos via `_mirror_state_into_data`;
  entities do not.
- **Consumer** (planner `PlanContext.from_client`): seeds a scratch buffer from
  `client.data.qpos`, then `mj_kinematics` → `mj_collision`. `mj_kinematics`
  *derives* `xpos` from `qpos`, so a stale entity qpos re-places the body at its
  handshake spot regardless of the live `data.xpos` — the planner collides against
  phantom bodies. `find_actors(in_pie)` reads a different (live UE actor) path,
  which is why it disagreed and was correct.

**Why the fix is at qpos, not xpos:** the planner does not read a pose; it runs a
kinematics pipeline whose source is `qpos`. Writing the live pose into `xpos`
alone is discarded by the planner's own `mj_kinematics`. Writing it into the
free-joint qpos slice makes the normal `qpos → kinematics → xpos → collision`
flow produce the right answer. Verified empirically: for a free joint,
`qpos[off:off+7] = [xpos(3), xquat(4)]` and `mj_kinematics` reproduces that exact
`xpos`/`xquat`; `data.xquat` and free-joint qpos use the same MuJoCo wxyz order,
so the copy is order-safe by construction.

## Approaches considered

- **A — write entity qpos in the step-apply (chosen).** After the existing
  `xpos`/`xquat` writes, for free-based entities copy the same values into
  `data.qpos[qpos_offset : qpos_offset+7]`. Smallest change; keeps `data`
  self-consistent for every qpos consumer; the client already holds
  `entity.qpos_offset` from the handshake.
- **B — make the planner read entity pose via `data.xpos`.** Narrower blast
  radius but re-plumbs the collision pipeline (inject `xpos` between
  `mj_kinematics` and `mj_collision`, for free bodies only), leaves `data.qpos`
  internally inconsistent for any other qpos reader, and only fixes the one
  consumer we know about. Rejected.
- **C — server also emits entity qpos in the step reply.** Redundant: the client
  can reconstruct qpos from the `xpos`/`xquat` it already receives, so shipping it
  wastes wire and still needs the client to apply it. Rejected.

## The change

In `URLabClient._absorb_step_reply`, inside the existing
`for name, block in entity_block.items()` loop, **after** the `xpos`/`xquat`
writes, add a free-base qpos write:

```python
# Free-based entities: a free joint's generalized coords ARE its world
# pose (qpos = [pos(3), quat wxyz(4)]). The step reply ships that pose as
# xpos/xquat; mirror it into the free-joint qpos slice so consumers that
# drive kinematics from qpos (e.g. the whole-body planner) see the live
# body position, not the frozen handshake value. data.xquat and free-joint
# qpos use the same MuJoCo wxyz order, so the copy is order-safe.
if (
    entity.qpos_offset is not None
    and "xpos" in block
    and "xquat" in block
    and self.model is not None
):
    off = int(entity.qpos_offset)
    if off >= 0 and off + 7 <= self.model.nq:
        self.data.qpos[off : off + 3] = np.asarray(block["xpos"], dtype=np.float64)
        self.data.qpos[off + 3 : off + 7] = np.asarray(block["xquat"], dtype=np.float64)
```

Notes:
- Guard requires **both** `xpos` and `xquat` present — a partial write would
  corrupt the 7-vector.
- `qpos_offset is None` (fixed props) → skipped, matching their lack of qpos.
- Bounds check `off + 7 <= model.nq` mirrors the defensive style of the
  per-articulation loop (`src_idx + n > qpos_arr.size`); tolerates a malformed
  handshake without an IndexError.
- No extra `mj_forward` here. The loop already runs *after*
  `_mirror_state_into_data`'s `mj_forward`, and it already overrides entity
  `data.xpos`/`xquat` to the wire values. The added qpos write is purely for
  downstream qpos consumers, which run their own forward pass; `data` stays
  consistent for pose reads (xpos still authoritative) and now also for qpos
  reads.

## Non-goals (explicitly out of scope)

- Mid-session `quick_convert`: converting while a Simulate session is live does
  not recompile the model, so a newly converted body won't appear until the next
  Simulate. Convert-before-Simulate is the supported flow. Tracked separately.
- Setting the UE actor's Mobility to Movable on convert
  (`add_quick_convert(static=False)` does not) — separate engine gap.
- Entity linear/angular velocity (`qvel`) sync — the planner needs position only;
  `root_lin_vel_w`/`root_ang_vel_w` stay zero for plain entities as today.

## Testing

New tests in `tests/test_entities.py`, following the existing
`test_entity_root_pose_absorbs_from_step_reply` pattern (build a real `MjModel`
from an MJCF string, set `client.model`/`client.data`, drive `_apply_handshake`
then `_absorb_step_reply` directly — no live engine).

- [ ] **Test 1 — regression / the bug (free body qpos goes live).**
  MJCF with a `<freejoint/>` body `pallet`. Handshake entity block with
  `has_free_base: True`, `free_joint`, `qpos_offset` set to the body's real
  `jnt_qposadr`. Pre-seed `data.qpos[off:off+7]` to a stale pose
  (e.g. `[0,0,0, 1,0,0,0]`). Absorb a step reply with
  `entities.pallet = {"xpos": [1,2,3], "xquat": [0.7071,0,0.7071,0]}`.
  Assert `data.qpos[off:off+7] == [1,2,3, 0.7071,0,0.7071,0]` (NOT the stale
  value). Fails before the fix, passes after.

- [ ] **Test 2 — planner path (kinematics from qpos reproduces the live pose).**
  Same setup; after absorb, copy `client.data.qpos` into a fresh
  `MjData`, run `mujoco.mj_kinematics(model, scratch)`, assert
  `scratch.xpos[pallet_id]` ≈ `[1,2,3]` and `scratch.xquat` ≈ the wire quat.
  This is the exact operation the planner's collision baseline performs; proves
  the fix reaches collision.

- [ ] **Test 3 — fixed prop untouched.** Extend/mirror the existing
  `test_entity_root_pose_absorbs_from_step_reply` (fixed `pallet`, no free base,
  `qpos_offset is None`): after absorb, `root_pos_w`/`root_quat_w` still surface
  the wire pose (unchanged behavior) and no qpos write occurs / no exception.

- [ ] **Test 4 — existing suite green.** `pytest tests/test_entities.py` — the
  current xpos/xquat absorb and handshake tests must still pass unchanged.

Run: `pytest tests/test_entities.py -v`

## Risks

- **Low.** One additive branch in a hot path guarded to free-based entities with a
  valid offset. It cannot affect articulations (skipped earlier) or fixed props
  (`qpos_offset is None`). The only `data` field it writes is the entity's own
  free-joint qpos slice.
- The step loop runs per reply; the added work is a 7-element slice assignment per
  free entity — negligible.
