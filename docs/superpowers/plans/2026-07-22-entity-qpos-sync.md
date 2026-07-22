# Entity qpos Sync Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mirror each free-based entity's live world pose into its free-joint `qpos` slice during step-reply absorption, so qpos-driven consumers (the whole-body RRT planner) see live scene-body positions instead of frozen handshake values.

**Architecture:** One additive branch in `URLabClient._absorb_step_reply`'s non-articulation entity loop. The step reply already ships each entity's `xpos`/`xquat`; for a free-based entity a free joint's generalized coords *are* its world pose (`qpos = [pos(3), quat-wxyz(4)]`), so we copy the same wire values into `data.qpos[qpos_offset : qpos_offset+7]`. No server, wire-format, or dependency change.

**Tech Stack:** Python 3, `mujoco`, `numpy`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-07-22-entity-qpos-sync-design.md`

## Global Constraints

- Client-only fix: no server/engine change, no wire-protocol change, no new dependencies.
- Additive: existing `data.xpos`/`data.xquat` writes and `root_pos_w`/`root_quat_w` accessors keep behaving exactly as now.
- Fixed-position entities (`qpos_offset is None`) must be left untouched.
- Articulations routed through `entities` stay handled by `_mirror_state_into_data` (the existing `isinstance(entity, _Art)` skip in the loop is unchanged).
- A free joint's qpos layout is `[x, y, z, qw, qx, qy, qz]`; `data.xquat` uses the same MuJoCo wxyz order, so the wire `xpos`/`xquat` copy into qpos is order-safe by construction (verified empirically).

---

### Task 1: Mirror free-based entity pose into qpos on step absorb

**Files:**
- Modify: `src/urlab_client/client.py` (method `_absorb_step_reply`, the non-articulation entity loop; the block ending at the `block["xquat"]` write near line 1439)
- Test: `tests/test_entities.py` (add three tests + a shared helper)

**Interfaces:**
- Consumes (already present, do not add): `URLabEntity.qpos_offset: Optional[int]` (set at handshake in `_apply_handshake`, `client.py`), `self.model` (`mujoco.MjModel`), `self.data.qpos` (`np.ndarray`). Step-reply entity block shape: `{"xpos": [3], "xquat": [4 wxyz]}`.
- Produces: no new public symbols. After a step absorb, for every free-based entity, `client.data.qpos[entity.qpos_offset : entity.qpos_offset + 7]` equals `[*xpos, *xquat]` from the reply.

The current loop to modify (for reference — the `xpos`/`xquat` writes stay; the new block is appended inside the loop):

```python
        entity_block = reply.get("entities") or {}
        for name, block in entity_block.items():
            entity = self.entities.get(name)
            if entity is None or self.data is None or isinstance(entity, _Art):
                continue
            if entity.body_id < 0:
                continue
            if "xpos" in block:
                self.data.xpos[entity.body_id] = np.asarray(
                    block["xpos"], dtype=np.float64
                )
            if "xquat" in block:
                self.data.xquat[entity.body_id] = np.asarray(
                    block["xquat"], dtype=np.float64
                )
```

- [ ] **Step 1: Add a shared test helper + the three new tests**

Append to `tests/test_entities.py`:

```python
def _absorbed_free_pallet():
    """Build a client holding one free-based 'pallet' entity, apply a handshake,
    seed a STALE free-joint qpos (body at origin, identity quat), then absorb a
    step reply that places the pallet at (1,2,3) rotated 90deg about +y. Returns
    (client, model, pallet_id, off) where off is the free-joint qpos offset."""
    import mujoco

    mjcf = """
    <mujoco>
      <worldbody>
        <body name="pallet">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)
    pallet_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pallet")
    jnt = int(model.body_jntadr[pallet_id])
    off = int(model.jnt_qposadr[jnt])

    client = URLabClient(step_mode="direct")
    client.mujoco_version_check = False
    client.model = model
    client.data = data
    client._apply_handshake(
        {
            "op": "hello_ok",
            "session_id": "s",
            "urlab_version": "u",
            "mujoco_version": mujoco.__version__,
            "articulations": [],
            "entities": {
                "pallet": {
                    "id": pallet_id,
                    "has_free_base": True,
                    "free_joint": "pallet_free",
                    "free_joint_id": jnt,
                    "qpos_offset": off,
                    "qvel_offset": int(model.jnt_dofadr[jnt]),
                }
            },
        }
    )
    # Stale seed: body at origin, identity orientation.
    client.data.qpos[off : off + 7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    client._absorb_step_reply(
        {
            "time": 0.5,
            "step": 50,
            "per_articulation": {},
            "entities": {
                "pallet": {
                    "xpos": [1.0, 2.0, 3.0],
                    "xquat": [0.7071, 0.0, 0.7071, 0.0],
                }
            },
        }
    )
    return client, model, pallet_id, off


def test_free_entity_qpos_absorbs_from_step_reply():
    """The bug: a free-based entity's live pose is mirrored into its free-joint
    qpos slice, replacing the frozen handshake value."""
    client, _model, _pallet_id, off = _absorbed_free_pallet()
    assert np.allclose(client.data.qpos[off : off + 3], [1.0, 2.0, 3.0])
    assert np.allclose(client.data.qpos[off + 3 : off + 7], [0.7071, 0.0, 0.7071, 0.0])


def test_free_entity_qpos_drives_kinematics():
    """The planner path: driving mj_kinematics from client.data.qpos reproduces
    the live body pose (the exact operation the collision baseline runs)."""
    import mujoco

    client, model, pallet_id, _off = _absorbed_free_pallet()
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = client.data.qpos
    mujoco.mj_kinematics(model, scratch)
    assert np.allclose(scratch.xpos[pallet_id], [1.0, 2.0, 3.0])
    assert np.allclose(scratch.xquat[pallet_id], [0.7071, 0.0, 0.7071, 0.0], atol=1e-4)


def test_fixed_entity_qpos_untouched():
    """A fixed prop (no free base, qpos_offset is None) triggers no qpos write:
    the guard leaves data.qpos exactly as seeded, and the wire pose still
    surfaces via root_pos_w (xpos path unchanged)."""
    import mujoco

    mjcf = """
    <mujoco>
      <worldbody>
        <body name="prop">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)
    prop_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "prop")

    client = URLabClient(step_mode="direct")
    client.mujoco_version_check = False
    client.model = model
    client.data = data
    # Registered as a FIXED prop: has_free_base False, no qpos_offset (as the
    # server reports non-free-base entities).
    client._apply_handshake(
        {
            "op": "hello_ok",
            "session_id": "s",
            "urlab_version": "u",
            "mujoco_version": mujoco.__version__,
            "articulations": [],
            "entities": {"prop": {"id": prop_id, "has_free_base": False}},
        }
    )
    seed = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    client.data.qpos[:] = seed

    client._absorb_step_reply(
        {
            "time": 0.5,
            "step": 50,
            "per_articulation": {},
            "entities": {"prop": {"xpos": [1.0, 2.0, 3.0], "xquat": [1.0, 0.0, 0.0, 0.0]}},
        }
    )
    # No qpos write happened (offset is None) -> seed preserved.
    assert np.allclose(client.data.qpos, seed)
    # xpos path unchanged: live pose still surfaces.
    assert np.allclose(client.entities["prop"].root_pos_w, [1.0, 2.0, 3.0])
```

- [ ] **Step 2: Run the new tests and confirm the two bug tests FAIL**

Run: `pytest tests/test_entities.py::test_free_entity_qpos_absorbs_from_step_reply tests/test_entities.py::test_free_entity_qpos_drives_kinematics tests/test_entities.py::test_fixed_entity_qpos_untouched -v`

Expected: `test_free_entity_qpos_absorbs_from_step_reply` FAILS (qpos still `[0,0,0,1,0,0,0]`, the stale seed) and `test_free_entity_qpos_drives_kinematics` FAILS (kinematics reproduces the origin, not `[1,2,3]`). `test_fixed_entity_qpos_untouched` PASSES already (no qpos write exists yet). This proves the two failing tests actually exercise the defect.

- [ ] **Step 3: Implement the qpos write**

In `src/urlab_client/client.py`, inside the `_absorb_step_reply` entity loop, immediately after the `if "xquat" in block:` write block (the block ending near line 1439), add:

```python
            # Free-based entities: a free joint's generalized coords ARE its
            # world pose (qpos = [pos(3), quat wxyz(4)]). The step reply ships
            # that pose as xpos/xquat; mirror it into the free-joint qpos slice
            # so consumers that drive kinematics from qpos (e.g. the whole-body
            # planner) see the live body position, not the frozen handshake
            # value. data.xquat and free-joint qpos use the same MuJoCo wxyz
            # order, so the copy is order-safe.
            if (
                entity.qpos_offset is not None
                and "xpos" in block
                and "xquat" in block
                and self.model is not None
            ):
                off = int(entity.qpos_offset)
                if off >= 0 and off + 7 <= self.model.nq:
                    self.data.qpos[off : off + 3] = np.asarray(
                        block["xpos"], dtype=np.float64
                    )
                    self.data.qpos[off + 3 : off + 7] = np.asarray(
                        block["xquat"], dtype=np.float64
                    )
```

- [ ] **Step 4: Run the full entities suite and confirm all PASS**

Run: `pytest tests/test_entities.py -v`

Expected: PASS — the three new tests plus every pre-existing test in the file (including `test_entity_root_pose_absorbs_from_step_reply` and the handshake/xfrc/camera tests) are green.

- [ ] **Step 5: Commit**

```bash
git add src/urlab_client/client.py tests/test_entities.py
git commit -m "fix(client): mirror free-based entity pose into qpos on step absorb

Free-based scene entities (quick-converted dynamic bodies) shipped their
live pose only as xpos/xquat; data.qpos stayed frozen at the handshake
value. Consumers that drive kinematics from qpos (the whole-body RRT
planner) collided against phantom bodies. Copy the wire xpos/xquat into
the free-joint qpos slice so qpos reflects the live pose.

Spec: docs/superpowers/specs/2026-07-22-entity-qpos-sync-design.md"
```
