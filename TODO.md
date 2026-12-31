# TODO

Features and improvements to build. Derived from gaps and `// not implemented`
notes in the code — prune / reprioritise freely. An item leaves this list in the
commit that finishes it.

## All MCTiers kits

The sim, the trainer and what both live clients see cover every MCTiers mode; one policy per kit. Left:

- [ ] **Live clients: use the new items.** Neither `azalea_bot` nor the mod presses F, takes off a chestplate
  for an elytra, glides, places crystals or anchors, or charges a spear (`self_spear_charge` stays 0) yet.
- [ ] **Scripted opponents that play the new kits.** They only swing the sword, so a from-scratch run has nobody
  to learn totems, potions or crystals from.
- [ ] **Match length, arena size and network size for the big kits.** The defaults (90 s, radius 12, 2x256) fit sword.
- [ ] **Confirm the axe kit.** The sword kit is right (the user confirmed it).
- [ ] Durability (an elytra in the mace kit lasts 150 s) and bottles o' enchanting.

## Training (`training/`)

- [ ] **Confirm reward shaping actually breaks the from-scratch plateau.** The
  `--reward-approach-per-block` / `--reward-aim-bonus` / `--reward-draw-penalty`
  flags are implemented and covered (sim unit tests, `smoke_train.py`), but
  whether a real overnight run then leaves `avg_return ≈ 0` and starts winning
  vs the scripted bot is empirical - tune the weights from the first few
  thousand updates (the unshaped run stalled with entropy flat ~12, returns ~0).

- [ ] **Punish more of a person's missed swings.** Judge free hits (no enemy hit within 8 ticks) against people or
  `--human-opponents`, not against other models: two models that miss 0-2% of their swings and attack as soon as they are in
  reach mostly trade (7% free hits against sword-v1.1). Between equals only movement gives free hits, see the guide below. Against a person 50-56% of the trained bot's hits
  are free, against human hands 62% of sword-v1.2's, and it lands a hit after 66% of their misses. 400 updates each of
  `--human-opponents 0.4`, of a higher cost for hits taken (0.15 per HP) and of showing the policy the enemy's swing
  (experimental sim, also made it weaker) didn't raise that.
  Learned with sword-v1.2: a reward for the distance to the enemy charges more for a sprint hit's knockback than the hit
  earns, so policies prefer crits; `--reward-deflect-bonus` gets farmed; a jump penalty of 0.12 costs strength.
- [ ] **Train the sword model with memory (`--lstm`).** The current models only see the present tick, so they can't notice
  an enemy's habits (like always jumping or strafing one way) and adapt within a fight. It starts as sword-v1.2
  with an LSTM added (`add_memory.py`; tested, plays the same at first). Running since 2026-12-31 with
  `--human-opponents 0.4`, goal update 14,000. Compare it with sword-v1.2 against the whole opponent archive, and with itself when its memory is wiped every tick: only that shows whether it uses it.
- [ ] **Use the sword guide** ("How to Actually Get Good at Minecraft PvP", Intel Edits, High Tier 2:
  https://www.youtube.com/watch?v=G_-FqCxdnAE). Its core: whoever moves faster toward the other at contact hits from outside
  the other's reach (a "stun"), so leave a trade, run up for half a second (full sprint), then come back. Already in:
  scripted opponents that deflect, punish-crit, fly out, lunge, double-crit and W-tap. Most useful first:
  - [ ] **Get out of trades and run up again.** Only 0.6% of sword-v1.2's hits against v1.1 (1.5% against exploiter_09) open a
    new exchange; otherwise it stays in reach and trades. Against exploiter_09 its hits are 36-40% free when it is at
    least as fast as the enemy and 10-15% when slower. The guide's way out: hit first, then hold S and jump just *before* the
    next hit arrives, best when the enemy deflects; far enough for a full run-up, but not waiting so long that the enemy is there first.
  - [ ] **Measure every technique before training any.** A probe that counts fly-outs, run-ups (speed at contact), deflections
    (also S-tap and reverse ones), jump resets, delayed hits and baits, each with how often a free hit follows, for
    sim fights and recordings. Don't pay for a technique itself: the deflection bonus got farmed. Pay for what it leads to.
  - [ ] **Start matches in the middle of a situation,** as the guide says to practise one technique at a time: being comboed,
    just after a fly-out, the enemy too close to deflect, both running at each other. Like `random_start_view`.
  - [ ] **Take hits while falling, give them to an enemy on the ground.** Somebody hit while falling isn't lifted and is fast again
    sooner. Only 4-7% of the hits v1.2 takes are like that, and it lands the next hit after 64% of them (49% of the others) against v1.1.
    Also in a combo: wait for the enemy to land, a hit that comes too early gives them exactly this.
  - [ ] **Jump resets, rarely and only when sure:** jump in the tick the hit arrives while sprinting forward, then punish-crit and fly out.
    First check with a unit test that the sim cancels the knockback like vanilla.
  - [ ] **New scripted opponents:** one that jump-resets the 2nd to 4th hit of a combo (the answer is a *delayed* sprint hit), one that
    baits (runs in, then holds S so the swing or crit misses), one that waits out of reach after its fly-out and lunges for
    a crit at whoever follows, and one that combos with uppercuts (sprint hit while rising) and hops into a lunge.
  - [ ] **Sprint crits:** after a sprint hit without a sprint reset, crits work with W held and reach farther. Check that the
    fidget and sweep penalties don't stand in the way.
  - [ ] **Ping:** the more ping both have together, the longer trades last and the harder it is to get out, so run up from farther
    away. The lower ping lands the first hit and reverse deflections, the higher ping the second hit and deflections.
    Compare the model's results by ping with that.
  - [ ] **Weak hits, only where the guide uses them:** one or two quick extra hits before the enemy leaves reach, as a lead-in to a
    free crit or double crit, or right after a miss on an enemy who holds S, to keep the combo. Not as spam in a normal trade.
  - [ ] **Turn around in mid-air during a fly-out** to get farther away, then face the enemy again before the next trade.
    The turn penalties must allow it, and `probe_human.py` must not count it as a spin.
  - [ ] **Strafing** to fine-tune the distance in a combo or before a deflection; W alone when chasing.
  - Everything in the guide is wanted in sword-v1.3 (the user's decision, 2026-12-31), including sprint sweeps (own item below).
- [ ] **Train a sword version that may use sprint sweeps.** A sprint sweep is a charged hit with W still held after a
  sprint hit: normal damage, less knockback, no sweep sound or area damage. It keeps an enemy who backs away (holds S)
  in reach and counters deflections (hit, keep W, sweep, then a punish crit when they deflect, then fly out). Now `sweep_penalty` charges it like any other plain hit, so no model uses it.
  Give it its own small penalty and keep the full one for real sweeps and weak hits. Only start once a version
  deflects and combos well, so it doesn't unlearn letting go of W, and compare it with that version.
- [ ] **Measure the newest sword model at 20, 50 and 90 ms ping live.** The sim has late
  attacks and knockback and pings of 5 to 90 ms, but live a model was only ever
  tested at about 0 ms.
- [ ] **Train against a copy of the user's playstyle.** `clone_player.py` makes the copy from
  the test server's recordings, `--style-checkpoint` lets it practise. Needs more recorded
  fights in varied styles (5 minutes so far), then a league run with it as a pinned opponent.
- [ ] **Make new copies of the user's playstyle.** `clone_player.py` had A and D swapped
  until 2026-12-30, so every older copy strafes mirrored.
- [ ] **Replace the TorchScript export.** torch 2.16 removed `torch.jit.trace`, so
  torch is capped below 2.16. Export the plain weights plus the network shape
  instead, and let `inference_server.py` rebuild the model with `ppo_agent.py`
  (it already imports `features.py`); then lift the cap in `requirements.txt`,
  `ensure_deps.py`, `Dockerfile` and `ci.yml`.
- [ ] **Mirror the wasted-swing, fidget, jump and strafe penalties and the combo
  and crit bonuses in `train_from_episodes.py`.** The other three human-likeness penalties are
  mirrored; these are sim-only.

## Live bridge (`azalea-bot/`)


- [ ] **`azalea_bot` live features need a real-server check.** LSTM inference,
  frame stacking, splash potions, `uhc` mining, and the ViaProxy Microsoft-auth
  setup were all implemented and unit/protocol-tested (`cargo test`, a live
  `inference_server.py` round-trip for JSON/binary/frame-stack/LSTM/hot-reload),
  but none have run against a *real* server / real match yet - see
  `azalea-bot/README.md`'s new sections for what to look for:
  correct behaviour under live latency, mining actually breaking a placed
  plank/cobweb block without misfiring on world terrain, a potion actually
  landing its effect, and the ViaProxy device-code flow actually completing
  end to end (needs a human to open the printed URL - untestable here).
- [ ] **UHC placement / golden head: real-server check.** Reasoned to already
  be correct by construction (`azalea_bot`'s placement and the block-view
  reach both go through azalea's own `block_interaction_range`-driven
  crosshair hit-testing, which is vanilla's 4.5 blocks - matching the sim's
  `place_reach` exactly - see azalea-bot/README.md), but never checked
  against a real server.

- [ ] **Confirm the GrimAC fixes on a real server, and the leftovers.** Against
  `mod/test-server` (Paper 1.21.11 + GrimAC 2.3.74) the guard now holds still /
  releases the bow during item use (NoSlow), keeps the previous rotation on
  item-use ticks (BadPacketsJ), swings only within `reach - 0.35` (Reach; off by default since
  2026-12-29, `AZALEA_GUARD_REACH_MARGIN=0.35` brings it back), sends a
  bare `UseItem` when the crosshair is on an entity (InvalidInteractCursor),
  throttles `UseItem` to vanilla's 4-tick repeat (Post). The Simulation flags came
  from sprint hits (slowdown one tick late, speed update ignored) and are gone since
  2026-12-30: 0 in 50 s of two bots fighting with diagonals, on Paper 26.4.1 +
  GrimAC 2.3.76. That run still had 13 Reach flags (the bot hits at the full 3.0
  blocks) and one Timer flag. AntiKB + the vendored cobweb-slowdown patch (`vendor/azalea-physics`)
  are now also confirmed clean (2026-09-28, ~12 min session, no trained policy -
  a scripted non-policy bot instead, to isolate guard.rs from policy behaviour):
  0 flags through real zombie-melee knockback while stuck in a web, two creeper
  explosions, 5 deaths/respawns, and full bow-draw and crossbow-charge/fire
  cycles. Only gap left vs. "real player hitting the bot": it was a zombie/mob,
  not a human - the knockback source is real server-side combat either way, but
  worth a human-hit pass too if anything looks off later. Using an item is a proper
  0.2x slowed walk now (vendored azalea-client), not yet checked against GrimAC. Also one unexplained ~10 s
  Simulation burst (offsets ~0.12 / ~0.005) on `rlbot` after ~4 min of clean play
  (20:23, "just jumping around"); a traced bot ran 3.5 min clean afterwards, and
  the 2026-09-28 session (~12 min, past that mark) didn't reproduce it either. If
  it recurs, run with `AZALEA_TRACE=1` and line the trace up with the flag
  timestamp.

- [ ] **Move azalea to its 0.18.0 release** once that is on crates.io; it is pinned to a
  git commit now. The vendored copies in `azalea-bot/vendor/` move along, and the
  patches in them could be offered upstream.

## Mod (`mod/`)

- [ ] **Bring the mod's live bridge up to parity with `azalea_bot`.**
  `azalea_bot` now supports live LSTM inference, live frame stacking, live
  splash potions (mapping + throwing), and live `uhc` mining (see
  azalea-bot/README.md for how each works and the wire-protocol additions
  `inference_server.py` now accepts). The mod caught up on LSTM (`InferenceClient`
  / `FightController` / `Action` / `Spec` now thread `lstm_state`, and the
  selftest's `lstm_state_carried` check covers it), but frame stacking,
  splash-potion throwing, and `uhc` mining still aren't wired into
  `FightController`'s action application, so a `--frame-stack N>1`,
  splash-potion, or `uhc`-mining checkpoint is still dead when played through
  `/fight`.
- [ ] **Tune the mod virtual-mouse against a real anticheat.** `ClientGuard`'s
  mouse model has plausible-but-guessed defaults (`max_yaw_accel_deg`,
  `aim_latency_ticks`, `max_cps`, tremor). An initial pass (2026-09-14, the
  `RL_DEBUG_AUTORUN=realserver` unattended real-server run against a local
  Paper 1.21.11 + GrimAC 2.3.74) found ClientGuard needed no retuning: a
  continuous 3-minute `/fight` against a client-side dummy produced zero
  combat-related violations (no Reach, rotation/BadPackets, or
  MultiActions/killaura checks), only two trivial non-recurring Timer VL 1-2
  in the first second (harness setup, not the fight). Still open: that only
  exercised a stationary target with one account - a real second player (and
  ideally Vulcan too) is the remaining gap; consider a small rotation-log dump
  to eyeball the delta distribution if a real-player run turns up anything.
- [ ] **`/fight reload`.** Re-read `rl-minecraft-ai.properties` without a
  client restart.
- [ ] **Extend the debug-harness selftest to cover the outcome path.** The
  autorun selftest (`RL_DEBUG_AUTORUN=selftest ./gradlew runClient`) now runs
  end to end - opens the test world, drives `SelfTest` against a mock
  inference server, writes `run/rl-debug/selftest-*.json` with a pass/fail
  exit code. Gaps it can't reach solo: a landed hit / real CPS and a
  death-or-kill episode boundary both need a real second player (client-side
  dummies have no server entity). Add a headless second `azalea` bot (or a
  server-side fake player) so `cps_within_cap` and the win/loss outcome
  assertions become real, then the `mod/` self-merge gate can rely on them.
  A real in-fight episode boundary (kill/death/disengage) also unlocks
  testing an `--lstm` checkpoint's reset-at-episode-boundary half of the
  contract - `lstm_state_carried` in `SelfTest` today only covers that the
  state is round-tripped between ticks, not that it's zeroed at the
  boundary (verified by inspection: every boundary funnels through
  `FightController.resetEpisodeOutcome`, which calls
  `InferenceClient.resetLstmState`).
