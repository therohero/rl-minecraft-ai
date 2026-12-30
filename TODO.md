# TODO

Features and improvements to build. Derived from gaps and `// not implemented`
notes in the code — prune / reprioritise freely. An item leaves this list in the
commit that finishes it.

## All MCTiers kits (`feature/all-kits`)

The sim gets every MCTiers mode (sword, axe, uhc, pot, nethop, smp, mace, spear, vanilla = crystal),
with rules read from the decompiled 26.4.1 game. One policy per kit. Stages, each with tests:

- [ ] Items, kits, netherite armour, Blast Protection (also its explosion knockback resistance), Feather Falling,
  damage in vanilla's order (hurt timer on the raw damage, then armour), charge reset on a weapon switch.
- [ ] Off-hand and the swap key, totems, steak, ender pearls, wind charges, mace (Density, Breach, Wind Burst), spear
  (stab, Lunge, charge).
- [ ] Explosions (exposure, knockback, broken blocks and ground), end crystals, obsidian, respawn anchors, glowstone.
- [ ] Observation and action for all of it: wire version 13, `features.py`, `export_model.py`, checkpoint conversion, the mod.
- [ ] Elytra and rockets, slow falling arrows.
- [ ] Live clients: use the new items in `azalea_bot` and the mod.
- [ ] Scripted opponents that play the new kits.

## Training (`training/`)

- [ ] **Confirm reward shaping actually breaks the from-scratch plateau.** The
  `--reward-approach-per-block` / `--reward-aim-bonus` / `--reward-draw-penalty`
  flags are implemented and covered (sim unit tests, `smoke_train.py`), but
  whether a real overnight run then leaves `avg_return ≈ 0` and starts winning
  vs the scripted bot is empirical - tune the weights from the first few
  thousand updates (the unshaped run stalled with entropy flat ~12, returns ~0).

- [ ] **Finish and try the human-like model (`fix/look-delta-default`).**
  Every model up to wire version 9 saw enemy positions rotated the wrong way,
  so it could not learn to aim and learned to spin and spam attack. With that
  fixed, a 2400-update run faced its enemy and beat the scripted bot, but the
  user's live try (2026-12-29) showed it circling, jumping all the time and never
  comboing. Key-press movement, `--reward-combo-bonus` and new scripted styles
  fixed the combos. The next live try (same day, user about LT4 in sword, won
  10-4) showed it always circling to the right and never tapping W or S. Causes: nothing
  punished one-sided strafing, the sim gave the sprint back for free after a
  sprint hit, and the guard only allowed 2.65 of the 3.0 reach. The live
  bot also never sprinted on a diagonal (an azalea bug, now patched), so none of its
  hits had sprint knockback and it was easy to punish-crit. A run
  with all of this fixed follows. With the sprint fix alone the same model beat the
  user 7-1, but strafing the same way as it and punish-critting still works, so
  `league.py` now trains exploiters against it. The user wants it as strong as possible,
  against every playstyle. The strafing is
  fixed (update 2852, the user couldn't beat it once), but it looked at the sky when an
  enemy that doesn't fight ended up behind it. Three league rounds and a run just for that
  only got it to turn around in 0 to 3 of 7 live tries. A reflex in `azalea_bot` hid that
  for a while; the user wants the policy itself to aim, so it is gone and sword-v1.1 trains with
  `random_turns_per_minute` (its view is thrown around mid-match). The real cause was the
  sim: attacking thin air emptied the sword charge there, but live the clients don't click at
  nothing, so live it had to turn around in a state it had never trained in (fixed). sword-v1.1 also has to land
  only sprint hits and crits (`--reward-sweep-penalty`; 46% of sword-v1's hits were neither).
  At update 6600 practically all its hits were sprint hits (under 1% crits), because the jump penalty had
  taught it never to jump: it lost to the "basic" bot (27%) and drew 5-7% of its matches against a standing
  enemy, stuck below a block. Rewards alone didn't bring jumping back: a jump
  is worth +0.47 when stuck and -0.08 otherwise, and the many normal ticks pushed its chance to zero
  everywhere, so it now trains with `--explore-chance`. `--reward-crit-bonus` is only meant to get it
  started: once it can crit, train on without it and the combo bonus and compare. Goals:
  idle and crit 100% (unrounded: not one match lost or drawn), select 95%, punish 85%, combo 75%, basic 75%, without jumping all the time.
- [ ] **Measure sword-v1.1 at 50, 100 and 200 ms ping live.** The sim now has late
  attacks and knockback, pings up to 200 ms and lag spikes, but live it was only ever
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
