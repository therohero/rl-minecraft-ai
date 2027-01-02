# Bot Bridge: plugging the trained model into a real Minecraft client/server

> **Warning:** using this bot on a public server is mostly not allowed and can
> get you kicked or banned (including your Minecraft account). Only run it on
> servers you own or that explicitly permit bot testing.

This directory is the seam between the trained PyTorch policy and an
actual live Minecraft game. Nothing in the training pipeline (Rust sim,
PPO, self-play) needs to know this exists; nothing here needs to know
about PyTorch internals beyond loading a TorchScript file.

## Pieces

- `model/policy.pt`, `model/spec.json` - produced by
  `training/python/export_model.py` from a training checkpoint. Not committed;
  regenerate whenever you export a new checkpoint.
- `inference_server.py` - loads `model/policy.pt` and serves a tiny HTTP
  API (`POST /act`) that takes a JSON observation and returns a JSON
  action, using the exact same feature engineering (`training/python/features.py`)
  the policy was trained on - the repo's `pytest` suite cross-checks the
  bridge's per-observation decode against training's vectorized one so the
  two never drift. It also serves the whole `spec.json` at
  `GET /spec` so a live bot can fetch the sim constants + hotbar layout the
  policy trained against instead of hardcoding them.
- `azalea_bot/` - a ready-made reference client instead of the "write your
  own integration" path below: a real Minecraft client (via the `azalea`
  crate) that connects to an actual server, builds the observation from
  live game state every tick, calls `inference_server.py`, and applies the
  returned action. Inference runs **off the tick loop** (a slow model never
  freezes the client) and every action passes through a **client-side
  legality guard** before it hits the wire. See its own doc comment
  (`azalea_bot/src/main.rs`) and the section below for details, plus the
  auth / ViaProxy notes.

There is also a second consumer of this same seam: [`mod/`](../mod/README.md)
is a Fabric **client** mod that adds a `/fight` command driving the policy
from inside a real vanilla client (and `/fight train` to record live
episodes as a dataset). Its `ObservationBuilder.java` is a Java port of
`azalea_bot`'s `build_observation` - keep the two in sync.

## Why HTTP instead of embedding PyTorch in the bot?

Real Minecraft bot frameworks are usually not Python:
[mineflayer](https://github.com/PrismarineJS/mineflayer) is Node.js,
[Baritone](https://github.com/cabaletta/baritone) and Fabric/Forge mods
are Java/Kotlin. Rather than forcing one of those ecosystems to embed
libtorch, the trained model is served over localhost HTTP+JSON - any
client that can make an HTTP request can drive the bot.

Note this is a *different* seam from the training transport. The
sim↔trainer link (`training/sim/` ↔ `training/python/`) is a hot loop that runs millions of
steps with one fixed peer, so it uses binary batches over UDP for speed.
This bridge runs at ~20 Hz against an arbitrary-language client, so
correctness and reach matter far more than microseconds - plain HTTP+JSON
stays. Measured localhost `/act` round-trip (full observation, pooled
keep-alive connection) is ~1 ms median / low-single-digit-ms mean, well
inside the 50 ms tick, and `azalea_bot` runs inference **off** the tick
loop anyway - so an occasional slow response costs nothing. The bot logs a
rolling `inference /act round-trip` summary (mean / max / count over
budget) every 30 s; if that ever shows a real problem on your hardware,
the fix that keeps the language-agnostic seam is an optional binary
(flat-`f32`) body on the same endpoint rather than a whole new transport.

`inference_server.py` runs the policy on CPU by default (a single tiny
observation per request is usually faster there than paying a host↔GPU
copy). Pass `--device auto` / `cuda` / `mps` / `xpu` / `directml` to use
an accelerator (see `training/python/device.py`).

## The one-command path

`./run_bot.sh` (bash) or `.\run_bot.ps1` (native Windows PowerShell) does
the whole sequence for you: export `training/checkpoints/latest.pt` if it is
newer than `model/policy.pt` (or there is none yet), start `inference_server.py` in the background
(reusing one already on port 8800), then build and run `azalea_bot`
against the server, stopping the background server again on exit. All args
are optional:

(For the [`mod/`](../mod/README.md) Fabric client instead of the headless
bot, use `./run_bot_mod.sh` - it exports + serves the model and nothing
else.)

```
./run_bot.sh  [ip] [port] [username] [inference_url] [mc_version]
.\run_bot.ps1 [ip] [port] [username] [inference_url] [mc_version] [auth]
# defaults: localhost 25565 TrainedBot http://127.0.0.1:8800/act
```

To run a bot that was compiled elsewhere, set `BOT_BINARY` to the program; cargo isn't needed then.

To play another exported model, set `MODEL_DIR` to its folder; nothing is
exported then: `MODEL_DIR=../my-model ./run_bot.sh` (PowerShell:
`$env:MODEL_DIR = "..\my-model"` first). A server already on port 8800 keeps
its own model.

Both scripts use the repo-local `.venv/` Python (the torch the model was
exported with) if `run.sh`/`run.ps1` has created it, else a system Python.

**Authentication** (`AUTH=` env for bash, 6th arg for PowerShell, or
`--auth` straight on the bot): `offline` (default) connects unauthenticated;
`microsoft` runs azalea's device-code login (a code + URL is printed the
first time) and caches the token under `~/.minecraft/azalea-auth.json`,
keyed by the username argument.

**Other Minecraft versions** (`MC_VERSION=` env / the 5th arg): the bot
speaks exactly the protocol `azalea` is pinned to in `Cargo.toml`: Minecraft
26.4.1. To reach a server on any other version, set `mc_version` to the
server's version - the scripts then download [ViaProxy](https://github.com/ViaVersion/ViaProxy)
into `azalea-bot/viaproxy/` (again whenever `Cargo.toml` is newer than the
download, as an old ViaProxy doesn't know a new Minecraft version), run it locally (needs a JRE 17+ on PATH),
and point the bot at it. ViaProxy translates between the two versions;
`azalea-bot/viaproxy/viaproxy.yml` is rewritten on every run; set
`AUTH=microsoft` for an online-mode server (see "ViaProxy online-mode" below).

**Troubleshooting:**
- `disconnected by the server: <reason> - auto-reconnecting in ~5s` on a
  loop: the server is refusing the bot. Common causes: it's whitelisted /
  online-mode (use `--auth microsoft`), a duplicate login (a previous
  `azalea_bot` still connected), or a Minecraft-version mismatch (set
  `mc_version` to run through ViaProxy).
- The guard log shows nearly everything being dropped ("300 illegal
  attacks dropped, 280 mid-air jumps denied ..."): the policy isn't trained
  yet - a random policy emits mostly illegal actions and the guard
  correctly suppresses them. Train longer, re-export, restart.

## The `azalea_bot` reference client

`azalea_bot` is not just a thin "read state → POST → apply" loop. Two
layers sit between the policy and the server:

### How one tick flows

`main.rs::handle` is an `azalea` event handler. The interesting events:

- **`Event::Spawn`** - learn the bot's own network entity id (needed to
  tell its own hurt animation from everyone else's).
- **`Event::Packet`** - fed straight to `mod tracker`, which rebuilds state
  the 26.4.1 protocol doesn't hand a client as one field: scoreboard
  teams (`SetPlayerTeam`), other players' main-hand item (`SetEquipment`),
  the bot's own hurt window (`HurtAnimation` / `DamageEvent`) and shield
  lock-out (`Cooldown` naming the shield).
- **`Event::Tick`** (every 50 ms): (1) `build_observation` reads live client
  state into the same `Observation` struct `features.py` expects and
  `send_replace`s it into a `watch` channel for the async worker; (2) the
  worker's `Decision` for that observation is awaited (up to 25 ms), run through
  `guard::Guard::sanitize`, and applied via `apply_action` (which only
  *performs* - every choice was already made in the guard).
- **`Event::Death`** - reset the tracked look direction and the guard's
  rotation low-pass (the server snaps orientation on respawn).
- **`Event::Disconnect`** - log the kick reason (azalea's bundled
  `AutoReconnectPlugin` retries in ~5 s), so a version mismatch shows up as
  a logged loop rather than a silently frozen bot.

`build_observation` maps live Minecraft items onto the training kit's 34
`Item` ids (`Item::from_stack` - a sword → `Sword`, or `KnockbackSword` if it has Knockback;
enchanted golden apple or player head → `GoldenHead`, …), scans the loaded world for the
block-top heights and the yaw-rotated `block_view` grid
(`block_column_view`, a port of `sim/src/blocks.rs::column_view`), reads
its own tab-list latency for `self_ping_ms`, fills `self_effects` from the
`ActiveEffects` component, and asks `mod tracker` for the four
reconstructed timers.

Some sim fields need converting on a real server: `self_dist_from_center` is a
fixed 0.5 (there is no arena centre), heights are relative to the ground under
the bot (`self_ground_height` is 0), other players' velocity is measured from
their last positions (`Tracker::movement_of` - servers only send velocity on
knockback) with the sim's friction applied, and `self_vel_y` is shifted by the
one gravity step, because the sim reports the speed of the last move.

The observation constants (`max_hp`, `arena_radius`, the combat-timing
numbers the tracker needs, `input_order`, …) are fetched once from
`GET /spec` at startup and fall back to `SimConfig::default()` if that
fails - a warning tells you the normalization may be wrong if you trained
with a non-default config.

### Off-the-tick-loop inference (`azalea_bot/src/inference.rs`)

The HTTP round-trip to `inference_server.py` runs on its own Tokio task.
Each game tick the handler drops the freshest observation into a channel
(overwriting one the worker hasn't taken yet) and waits up to 25 ms for
**the answer to that observation**, as in training, where an action always
belongs to the current state (an answer normally takes 2-3 ms). If it is late,
the last answer is used, so the client still acts on every 50 ms tick; an answer
from before the bot's last click can't click again, and the handler logs a
warning if inference falls more than ~8 ticks behind. The old bridge `await`ed the request inside the
tick, so a slow model or a network hiccup froze the whole client.

For an `--lstm` checkpoint (`spec.json`'s `arch.lstm_hidden > 0`), this is
also where the carried `(h, c)` recurrent state lives - the worker
processes one observation at a time, in order, so a plain local variable
is enough, no extra synchronisation needed. It's sent as `lstm_state` on
every `/act` request and read back from the response (see
"A minimal example request/response" below); `Event::Death` bumps a
generation counter the worker checks each iteration to zero it, the
closest thing this bot has to training's episode boundary. For the
default memoryless MLP policy this is a no-op - `lstm_state` is never sent
or read.

**Debug trace:** `AZALEA_TRACE=1` logs one `azalea_trace` line per tick (position, velocity, on-ground, every input sent, server "using item" flag, yaw/pitch) so a GrimAC flag's timestamp can be matched to what the bot was doing. Off by default.

**Who it fights:** the nearest living player on another team. Players in creative or
spectator mode are ignored, because they can't be hurt; with nobody to fight the bot
stands still and looks level instead of asking the policy, which always had an enemy
in training.

**Vendored azalea patch:** `vendor/azalea-physics` is upstream `azalea-physics` (MIT, the commit pinned in `azalea_bot/Cargo.toml`) plus vanilla's cobweb slowdown in `collision::move_colliding` (upstream leaves `stuckSpeedMultiplier` as a TODO, so the client moved and took knockback at full speed inside a web while the server slowed it - GrimAC Simulation / AntiKB). It is wired in with the `[patch]` section in `azalea_bot/Cargo.toml`; drop it once upstream has this.

**Vendored azalea-client:** `vendor/azalea-client` is upstream `azalea-client` (MIT, same commit) with five movement fixes, one for the attack charge and three for right-clicking, marked `rl-minecraft-ai patch`. Upstream never sprints on a diagonal (it wants a forward input above 0.8, a diagonal has 0.71), and it restarts the sprint by itself after every hit, where vanilla needs a W-tap before the next sprint hit. It also slows the attacker one tick too late, and ignores the speed the server sends after a sprint hit (a player only walks until the next W-tap); GrimAC's Simulation check flagged both on every sprint hit. And it doesn't walk slower while an item is in use. Another item in the main hand now starts the attack charge again, as on the server; upstream kept it, so the bot saw a full charge after taking its sword back and hit for 0.1 HP. Right-clicking a block only sent "use on block", so a potion aimed at the ground was never thrown; now the item itself is used too, as in vanilla, and only after the change to its slot is sent. Right-clicking a player sends only the use of the item (the interact packet had a wrong hit location, GrimAC's InvalidInteractCursor).

### Client-side legality guard (`azalea_bot/src/guard.rs`)

The policy trained in a sim that is vanilla-*shaped*, not vanilla-*exact*,
so its raw output can be something a real client physically cannot do -
and a modern server anticheat (GrimAC, Vulcan, Themis, NCP, ...) will kick
the bot for exactly that. Before any action is applied, the guard rewrites
it to stay inside legit-client bounds:

| check | what it does | default |
|---|---|---|
| rotation rate | clamps yaw/pitch change per tick, with a low-pass so the aim is never a perfectly linear ramp | 80 deg/tick yaw, 60 deg/tick pitch, smoothing 0.7 |
| rotation realism | adds a sub-degree per-tick gaussian "hand tremor" so no two deltas are identical, then snaps the absolute rotation to the **vanilla 0.15 deg mouse-sensitivity grid** - the "GCD" every rotation-analysis check locks onto (`azalea` snaps to the same grid; the guard mirrors it so its aim math and the wire never drift) | tremor sigma 0.4 deg |
| attack target | only swings when a **player hitbox is genuinely under the crosshair**, within reach, with a clear line of sight (voxel raycast against the loaded world) - and attacks *that* entity, not just the nearest one | reach 3.0, exact hitbox, LOS on |
| aim settle | holds fire for one tick right after a big turn (no "spun 50+ deg and hit on the same tick") | 50 deg |
| click cadence | enforces a **randomised** minimum gap between clicks (jittered so the inter-click series isn't a metronome) plus a hard 1 s-window ceiling | 12 CPS avg, 25 ms jitter |
| jump | dropped unless the client is actually on the ground (a mid-air jump is a textbook Fly / NoFall signature) | - |
| sprint | drops sprint when hunger is too low, an item is being used, sneaking, or not moving forward | food > 6 |
| sneak | can't toggle crouch faster than a minimum hold (rapid crouch spam is its own flag) | 3 ticks |
| attack vs. use | never sends an attack and a `use_item` on the same tick | - |
| movement while using an item | walks at vanilla's 0.2x speed and never sprints while the server has an item in use, and stands still on the tick that starts a *held* use (bow, crossbow, golden apple/head - instant items like splash potions, blocks and an empty hand do not slow you) | - |
| rotation on item use | holds the previous rotation on any tick that starts an item use. 1.21+ `UseItem` packets embed yaw/pitch and GrimAC's BadPacketsJ requires them to match the rotation the server last received; azalea writes the use packet before the new rotation reaches the server | - |
| entity right-click | when the crosshair is on another entity, a `use_item` sends a bare `UseItem` packet instead of azalea's entity-interact (which puts the hit location in world coordinates where vanilla sends it entity-relative - GrimAC InvalidInteractCursor) | - |
| reach margin | off by default, so attacks fire from vanilla's full 3.0 like a real player's. The client's view of a moving target lags the server's by a tick or two, so exactly-3.0 here can be 3.3 there: if GrimAC flags Reach, set `AZALEA_GUARD_REACH_MARGIN=0.35`. Measured with sword-v1.3 at 20 to 150 ms: GrimAC took back 19-28% of its hits without a margin and 5-10% with it; Intave bans the bot without one and less often with it | reach 3.0, margin 0 |
| diagonal walking | allowed by default, because policies are trained with it: without diagonals a trained model went from winning every sim match to 64 % and circled its enemy. `AZALEA_GUARD_ALLOW_DIAGONAL=0` collapses `ForwardLeft`/`BackwardRight`/... to the axis the policy pushed harder. GrimAC's Simulation check used to flag diagonals, because azalea 0.15 walked the other way for left and right than it told the server; with the current azalea two bots fought for 50 s with diagonals and no Simulation flag | diagonals on |
| use-item repeat | a `UseItem` is sent at most every 4 ticks (vanilla's held-right-click repeat) and never while the server already has the item in use; a policy asking every tick otherwise sends one per tick (GrimAC `Post`) | 4 ticks |
| bow release | sends one `ReleaseUseItem` when the policy stops holding a drawn bow (azalea only ever *starts* using; without it the bow stays "in use" server-side and the arrow never fires) | - |

It is **geometry, rate limiting and humanisation only** - it never invents
inputs. Every limit has an env override; it logs a periodic summary of what
it corrected:

```
AZALEA_GUARD_MAX_YAW_DEG,  AZALEA_GUARD_MAX_PITCH_DEG   per-tick rotation caps (degrees)
AZALEA_GUARD_SMOOTHING        rotation low-pass factor 0.05..1.0 (1.0 = off)
AZALEA_GUARD_AIM_JITTER_DEG   per-tick rotation tremor sigma (degrees; 0 = off)
AZALEA_GUARD_AIM_SETTLE_DEG   turn size above which the attack waits a tick
AZALEA_GUARD_REACH           melee reach in blocks
AZALEA_GUARD_REACH_MARGIN    blocks subtracted from the reach before swinging (default 0; 0.35 if GrimAC flags Reach)
AZALEA_GUARD_HITBOX_EXPANSION crosshair hitbox inflation in blocks
AZALEA_GUARD_MAX_CPS         average attacks/second (min click gap = 1000/this ms)
AZALEA_GUARD_CLICK_JITTER_MS  sigma of the random jitter on that gap
AZALEA_GUARD_MIN_FOOD_SPRINT  hunger floor for sprinting
AZALEA_GUARD_MIN_SNEAK_HOLD_TICKS  minimum ticks a crouch state is held
AZALEA_GUARD_LOS=0/1       require line of sight to attack
AZALEA_GUARD_DISABLE=1     pass the raw policy action straight through
```

This keeps an honest RL policy from *looking* like a cheat on servers you
are authorized to run (your own test servers, research, CTF events). It is
not a tool for hiding one - it only ever makes the bot *more* vanilla.

The [`mod/`](../mod/README.md) Fabric client has a Java counterpart,
`ClientGuard`, that goes further on rotation - it drives a modelled mouse
(reaction lag, acceleration cap, whole-mouse-count quantisation on the
client's real sensitivity curve, applied via `changeLookDirection`) rather
than snapping the absolute angle - since a client-side mod can, where the
headless `azalea` client only exposes an absolute set-rotation.

## Steps to test the bot live (by hand)

1. Train a while, then export a checkpoint:
   ```bash
   cd training/python
   python export_model.py --checkpoint ../checkpoints/latest.pt --out-dir ../../azalea-bot/model
   ```
2. Start the inference server:
   ```bash
   cd ../../azalea-bot
   python inference_server.py --model-dir ./model --port 8800
   ```
3. In your Minecraft bot integration (if you're not using the `azalea_bot`
   reference client above - this is the part you write for your specific
   client/bot framework, since it's otherwise game-specific), on every
   decision tick:
   - Read the bot's own position/velocity/look/HP from the game, and the
     nearest few other players' position/velocity/HP.
   - Report the bot's own real connection latency (ms) as `self_ping_ms` -
     the policy was trained with a randomized simulated latency in this
     field (see the main `README.md`) and expects a real value here, not a
     constant. In training this ping also delays the policy's own melee
     hit detection (it swings at where a target was a round-trip ago, like
     vanilla client-side hit registration), so an accurate `self_ping_ms`
     matters for more than just the observation. `azalea_bot` reads it
     straight from the client's tab-list entry for itself, which is the
     same value vanilla displays.
   - Build the observation dict per `model/spec.json` (`obs_field_order`):
     the `self_*` scalars (HP/vel/look/`self_held`/`self_absorption`/
     `self_eating`/`self_bow_draw`/`self_burning`/`self_shield_disabled`/
     `self_arrows`/`self_slot`/`self_swap_lockout`/`self_food` (0-20)/
     `self_sneaking`/`self_mining` (0-1 block-break progress)/`self_sprint_ready` (1 while
     the server counts the bot as sprinting, 0 after a sprint hit until the next W-tap)/`self_effects` (9 floats,
     `amplifier + 1` per status effect) ...), an `inventory` list
     (per-item counts, order = `spec.json`'s `inventory_items`), a `hotbar`
     list (the `kit::Item` id in each of the 9 physical slots - see
     `spec.json`'s `hotbar_layout`), then `enemies`, `teammates`,
     `projectiles` - lists of blocks with the nearest first, zero-padded
     server-side - and `block_view`, a row-major list of
     `[top_rel, water, lava, cobweb]` columns for the yaw-rotated
     `block_view_size` x `block_view_size` grid around the bot. An
     other-player block is `{present, hp, rel_x, rel_y, rel_z, vel_x,
     vel_y, vel_z, ground_height, blocking, eating, held_ranged, sneaking,
     hurt}`;
     `rel_x/y/z` are relative to the bot, rotated into its own yaw frame -
     `rel_x` toward its left, `rel_z` straight ahead - and so are `vel_x/z`
     and `self_vel_x/z` (see `training/sim/src/observation.rs`). The
     server refuses a model exported for another `wire_version`: convert a
     version 10, 11 or 12 checkpoint with `training/python/upgrade_checkpoint.py` and
     export it again, retrain older ones. `ground_height` is
     the top of the highest full block under that player minus the one under the
     bot, and `top_rel` the same per column minus the bot's own y, divided by
     `terrain_max_amplitude`; report 0 only if you have no world data. (The sim's
     `uhc` kit also rings the arena rim with a 3-block wall, which surfaces
     through exactly these `block_view` / `ground_height` fields - a live
     bridge just reports whatever real geometry the server has, no special
     handling.) A `sword`-kit
     bridge can
     leave `inventory`, `projectiles`, `block_view` and the kit-only
     `self_*` fields at their defaults; a bridge that can't tell allies
     from enemies can report everyone as an enemy (`azalea_bot` reads
     scoreboard teams and only falls back to that when a server sets none).
   - `POST` that as JSON to `http://127.0.0.1:8800/act`.
   - Apply the returned `move_x`/`move_z` as strafe/forward input,
     `yaw_delta`/`pitch_delta` as look-direction changes, trigger
     jump/attack when `jump`/`attack` are `true`, act on `held_slot`
     (`0-8` = press that number key; `9-25` = a vanilla number-key
     **hotkey** - drop `spec.json`'s `item_ids[held_slot - 9]` into the
     selected slot; `azalea_bot` just selects the slot if the item is
     already on the hotbar, and otherwise opens the inventory screen, sends
     the swap and closes it - rate-limited), fire `use_item` for the held
     item (shield / bow / eat / place - placement uses an eye raycast at
     ~4.5 blocks, so look where you want it), toggle crouch on `sneak`, and
     actually toggle your client's sprint state (not just fast forward
     movement) when `sprint` is `true` - vanilla's sprint-attack knockback
     bonus and crit-cancelling only kick in when the client is really
     flagged as sprinting, and a landed sprint-hit clears the flag.
4. Re-export periodically as training improves; `inference_server.py` picks up
   the new files on its own (see "Inference server hot-reload").

## A minimal example request/response

```
POST /act
{
  "self_hp": 17.0, "self_vel_x": 0.0, "self_vel_y": -1.2, "self_vel_z": 0.4,
  "self_yaw": 1.57, "self_pitch": 0.0, "self_on_ground": true,
  "self_attack_cooldown": 0.0, "self_ping_ms": 34.0,
  "self_shield": 0.0, "self_hurt": 0.0,
  "self_dist_from_center": 0.3, "self_ground_height": 0.0,
  "self_slope_forward": 0.0, "self_slope_right": 0.0,
  "self_held": 1, "self_absorption": 0.0, "self_eating": 0.0,
  "self_bow_draw": 0.0, "self_burning": 0.0, "self_shield_disabled": 0.0,
  "self_arrows": 6, "self_slot": 0, "self_swap_lockout": 0.0,
  "self_food": 20, "self_sneaking": 0,
  "self_effects": [0, 0, 0, 0, 0, 0, 0, 0, 0],
  "time_left": 18.0, "enemies_alive": 1, "teammates_alive": 0,
  "inventory": [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  "hotbar": [1, 2, 4, 5, 0, 0, 0, 0, 0],
  "enemies": [
    { "present": true, "hp": 12.0,
      "rel_x": 1.1, "rel_y": 0.0, "rel_z": 2.4,
      "vel_x": -0.5, "vel_y": 0.0, "vel_z": 0.2,
      "ground_height": 0.0, "blocking": 1.0, "eating": 0.0,
      "held_ranged": 0.0, "sneaking": 0.0, "hurt": 0.0 }
  ],
  "teammates": [],
  "projectiles": [],
  "block_view": []
}

200 OK
{ "move_x": 0.12, "move_z": 0.98, "yaw_delta": -0.07, "pitch_delta": 0.0,
  "jump": false, "attack": true, "sprint": false, "use_item": false,
  "sneak": false, "held_slot": 1 }
```

`held_slot` in the response is `0..spec.json["hotbar_action_dim"]` (26 for
the current kits): `0-8` selects that physical hotbar slot, `9-25` hotkeys
`item_ids[held_slot - 9]` into the selected slot (`9` = empty hand).
`spec.json`'s `hotbar_layout` is the kit's starting slot -> item.
Under `--input-order legacy` (the default), a slot change / hotkey on the
same tick the bot attacks triggers the sim's attribute swap; under
`modern`, it costs a one-tick lockout. Missing optional
observation fields default to 0 / absent, so a simpler `sword`-kit bridge
can omit `inventory`, `hotbar`, `projectiles`, `block_view` and the
kit-only `self_*` fields and just send the melee-relevant state.

### Recurrent (`--lstm`) checkpoints

`export_model.py` also exports a checkpoint trained with `--lstm`, and
`spec.json`'s `arch.lstm_hidden` tells you whether the one you loaded is
one (`0` = the default memoryless MLP - the request/response shapes above
are then exactly as written, nothing else to do). For a recurrent one, the
server is otherwise stateless (no per-bot session, no bot identity in the
request), so *you* carry the state between ticks: send back whatever
`lstm_state` the previous `/act` response gave you, and store the new one
it returns.

```
POST /act
{ ...the observation fields above..., "lstm_state": {"h": [...], "c": [...]} }

200 OK
{ ...the action fields above..., "lstm_state": {"h": [...], "c": [...]} }
```

Both `h` and `c` are `arch.lstm_hidden` floats. Omit `lstm_state` (or send
`null`) to start from a zeroed state - do this once per bot at the start
of each match/episode, the same point the sim zeros it during training
(`ppo_agent.py`'s `zero_hidden`); `azalea_bot` does this on `Event::Death`,
the closest thing it has to that boundary (see `src/inference.rs`). A
malformed or wrong-width `lstm_state` is treated as absent rather than
erroring.

The `azalea_bot` reference client fills all of this from live game state -
real inventory / hotbar / arrow counts, real nearby arrows, a real block
view scanned from the loaded world, the real block-top height under and
around the bot's feet (`self_slope_forward` / `self_slope_right`), real `self_food` (hunger bar) and `self_sneaking`
(crouch state), best-effort enemy HP, each nearby player's `sneaking` bit,
their `hurt` timer (20 ticks from each `DamageEvent` packet), and (from `SetEquipment`) their main-hand item, so `blocking` / `eating` /
`held_ranged` are real rather than a bare "hand active" bit. The
`enemies` / `teammates` split follows `SetPlayerTeam`; with no scoreboard
teams in play everyone is an enemy, as before.

Four fields the 26.4.1 protocol doesn't hand a client as one ready-made
value `azalea_bot` reconstructs itself (`src/tracker.rs`):

| field | how it's derived |
|---|---|
| `self_hurt` | 20-tick timer restarted by the `HurtAnimation` / `DamageEvent` packet for the bot's own entity |
| `self_shield_disabled` | timer from the `Cooldown` packet that names the shield item (an axe hit) |
| `self_bow_draw` | ticks the bot has held right-click with a bow in hand, over `bow_max_draw_seconds` |
| `self_swap_lockout` | ticks since the bot's last hotbar swap (non-zero only when `spec.json`'s `input_order` is `modern`) |

`export_model.py` writes the constants these normalizations need into
`spec.json`'s `combat_constants`, so a non-default `--sim-config` still
normalizes correctly.

### Deterministic vs. sampled actions

`inference_server.py` takes the policy's **deterministic mode** by default
(`tanh(mean)` continuous, each binary head thresholded at 0.5, `argmax`
held-slot), except for the buttons in `spec.json`'s `sampled_buttons` (jump),
which are pressed by their chance, as in training. A jump is right in a few ticks out of
many, so its chance rarely passes 0.5: thresholded, the policy stayed stuck below a block
(5% of its matches against a standing enemy were draws, 0 of 2205 with the chance).
A model exported without that field is thresholded everywhere.
The rest is stable but predictable - a frozen policy is easy for a
human opponent to read. Pass `--sample` to instead draw every action from
the trained distribution (`tanh(mean + std·noise)`, a Bernoulli per binary
head, a categorical held-slot), which "uses the training more"; `--temperature`
(default `1.0`) widens (`>1`) or sharpens (`<1`) that sampling. The
exported `policy.pt` returns `(cont_mean, cont_std, binary_probs,
slot_probs)` so both paths work from one artifact.

### Live frame stacking and recurrent (`--lstm`) inference

`--frame-stack N>1` and `--lstm` checkpoints both export and run live (the mod
supports only `--lstm` so far). `inference_server.py` stays stateless (no bot identity, no session), so the **client** carries
whatever history the policy needs and sends it along each request:

- **frame stacking** (`spec.json`'s `frame_stack > 1`): add a `prev_frames`
  key to the `/act` body - a JSON array of up to `frame_stack - 1` older
  observation dicts, **newest first**. Fewer than that (just connected, or
  just respawned) is fine - missing history is zero-padded server-side,
  exactly like a fresh training episode
  (`training/python/frame_stack.py::FrameStacker.reset`). `azalea_bot` keeps
  this history itself (`State::frame_history`, a ring of the last
  `frame_stack - 1` observations) and clears it on respawn.
- **recurrent** (`spec.json`'s `arch.lstm_hidden > 0`): add
  `"lstm_state": {"h": [...], "c": [...]}` (flat float arrays of that width -
  the hidden state carried from the previous call) to the body; omit it on the
  very first call - treated as all-zero, the same as a fresh sim episode. The
  response then includes the updated `lstm_state` to send back next time.
  `azalea_bot` carries it in the inference worker (`inference::run_worker`),
  zeroed whenever `Event::Death` bumps `State::episode_gen`.

Both are purely additive - a plain body without these keys behaves exactly
as it always has for a `frame_stack=1`, non-recurrent policy, and a
checkpoint trained with *neither* flag needs no client changes at all.
Combining `--frame-stack` with `--lstm` in the same run is still refused at
export time (an untested live interaction, not a fundamental limit).

### Inference server hot-reload

`inference_server.py` now picks up a freshly-exported `policy.pt` /
`spec.json` without a restart: every request cheaply stat()s `policy.pt`,
and a changed mtime triggers a reload under a lock (a request in flight
during the swap sees either the fully-old or fully-new policy, never a torn
mix). `kill -HUP <pid>` (the PID is printed at startup) forces a reload
immediately even without a fresh mtime. A reload that fails (e.g.
`export_model.py` still mid-write) logs and keeps serving the last-good
policy rather than crashing the server.

### Optional binary `/act` body

JSON stays the default seam. For the case where JSON encode/decode ever
shows up in the round-trip stats (`RoundTripStats` in `azalea_bot`'s
console log), POST with `Content-Type: application/octet-stream` and the
body is the raw little-endian float32 **wire** observation row -
`spec.json`'s `wire_floats_per_slot` floats, the same pre-normalization
layout `sim/src/protocol.rs::Observation::write_wire` emits (not
`obs_dim` - yaw/pitch are 2 raw floats here vs. 4 sin/cos floats once
normalized). The server decodes it with the already-tested
`features.wire_batch_to_obs` - reusing the sim/trainer's own code path
rather than adding a second normalization implementation to keep in sync.
The response is then also raw little-endian float32, 10 floats in wire
action order (`move_x, move_z, yaw_delta, pitch_delta, jump, attack,
sprint, use_item, sneak, held_slot`, booleans as `0.0`/`1.0`). Only
defined for a `frame_stack=1`, non-recurrent policy - there's no binary
layout for frame history / LSTM state yet, so that combination gets a
400. `azalea_bot` builds this row via `Observation::to_wire_f32`.

### Live splash potions

`azalea_bot` now distinguishes a splash potion's brewed contents - all the
same generic `minecraft:splash_potion` `ItemKind` since 1.20.5's item
components - by reading its `PotionContents` data component
(`Item::from_stack`, used everywhere inventory/hotbar items are resolved).
Throwing one needs no new action: a splash potion completes on the same
"use item" packet `bot.start_use_item()` already sends for eating / raising
a shield / drawing a bow, so `use_item` with a splash potion selected
already throws it.

When the item in the main hand does nothing (a sword), `use_item` uses the
off-hand, so a potion there is thrown with the sword in hand. A potion hotkey
takes the next one out of the inventory into the selected slot, as long as
there is one there, and the last slot action swaps both hands (F).

### Live mining (`uhc` kit)

Holding a pickaxe or axe, an `attack` action now mines a placed block under
the crosshair instead of swinging, mirroring `sim/src/arena.rs::mine_step`'s
priority over melee (`self_mining` reports real progress 0..1 via azalea's
own `MineProgress` component). Deliberately narrower than "anything the
tool can mine at any speed": only a plank variant or cobweb - the blocks
the `uhc` kit can itself place - is a valid target
(`is_minable_placed_block`), never arbitrary world terrain or builds. A
live server's terrain and structures are real, unlike the sim's closed
arena where every minable block came from a player's own hand; mining
blocks the kit never placed would be indistinguishable from griefing.

### UHC placement parity

Planks / cobweb / bucket placement (`use_item` with one selected) and the
mining above both go through azalea's own crosshair hit-testing
(`Client::start_use_item`'s internal raycast, `Client::left_click_mine`'s
target), which reads the *live* `block_interaction_range` attribute -
vanilla survival's 4.5 blocks, matching the sim's `place_reach` exactly.
So this already has parity by construction rather than needing a
hand-rolled raycast to match. The golden head (`Item::GoldenHead`) is
reachable the same way any hotkeyed item is - `apply_held_slot`'s
inventory-swap fallback isn't limited to the 9 physical hotbar slots, it
opens the inventory and swaps a matching item in from wherever it's
carried. None of this has been checked against a real server yet (needs a
live match to confirm placement actually lands where the policy expects,
not just that the reach constant matches on paper) - see `TODO.md`.

### ViaProxy online-mode (Microsoft) auth

`run_bot.sh` / `run_bot.ps1` used to hardcode ViaProxy's `auth-method:
NONE`, so joining a real online-mode server through ViaProxy needed a
manual `viaproxy.yml` edit plus knowing ViaProxy's own account UI/CLI.
`AUTH=microsoft` (bash) / `-Auth microsoft` (PowerShell) now drives that
setup automatically: the script checks `azalea-bot/viaproxy/saves.json`
for a saved account, and if there isn't one, launches ViaProxy's `cli`
mode and feeds it `account add microsoft` - which prints a device-code URL
or the script to open in a browser and sign in. That one human step can't
be scripted away (it's Microsoft's own OAuth device flow), but everything
around it now is: the saved login is reused on every run after, and
`viaproxy.yml` is written with `auth-method: ACCOUNT`. Note this now means
`AUTH`/`-Auth` picks *ViaProxy's* upstream auth when going through it, not
the bot's own - the bot always connects to the local ViaProxy as `offline`
(ViaProxy is the one doing the real authentication upstream).
