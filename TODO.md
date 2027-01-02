# TODO

Features and improvements to build. Derived from gaps and `// not implemented`
notes in the code — prune / reprioritise freely. An item leaves this list in the
commit that finishes it.

## All MCTiers kits

The sim, the trainer and what both live clients see cover every MCTiers mode; one policy per kit. Left:

- [ ] **Live clients: use the new items.** Neither `azalea_bot` nor the mod presses F, takes off a chestplate
  for an elytra, glides, places crystals or anchors, or charges a spear (`self_spear_charge` stays 0) yet.
- [ ] **Scripted opponents that play the new kits.** They use splash potions (`POTION_HABITS`), but not totems, food, pearls or
  crystals, so a run has nobody to learn those from.
- [ ] **pot-v1.** pot5 (trained from sword-v1.3 with the user's kit) passes `probe_human.py` and beats every scripted style; renewing its
  effects is taught afterwards (`teach_potions.py --effects-only`). Left: the user's verdict from live fights, then an LSTM
  (`add_memory.py`), because pot has playstyles to notice: train it and the plain model equally long against opponents that
  rush, run, save or waste their potions, let both fight, and wipe the memory to see whether it is used. Release the better one.
- [ ] **No effect potions left at all.** With all nine gone (about six minutes into a fight) the pot model sometimes holds a potion
  for up to 3 s. `teach_potions.SpentPotions` rarely shows that case: make it more common.
- [ ] **Keep renewing effects during training.** Every run unlearns it (speed and regeneration to nearly zero throws within 1,200
  updates). Ideas: keep a weak `teach_potions` loss on the ticks with a potion due, or a longer reward horizon (`--gamma`).
- [ ] **Match length, arena size and network size for the big kits.** The defaults (90 s, radius 12, 2x256) fit sword.
- [ ] **Confirm the axe kit.** The sword kit is right (the user confirmed it).
- [ ] Durability (an elytra in the mace kit lasts 150 s) and bottles o' enchanting.

## Live bot and anticheat

Measured 2027-01-01 on local servers with the default settings of GrimAC 2.3.76 and Intave 15 (`local/ac-server`): bot against bot, 20 to
150 ms, two minutes per pair. GrimAC takes back 19-28% of sword-v1.3's hits as too far (typically 3.1 to 3.2 blocks), 44-66% of v1.1's and
v1.2's. Intave bans for it, often within 30 seconds. With `AZALEA_GUARD_REACH_MARGIN=0.35` GrimAC takes back 5-10%, and Intave bans less often.

- [ ] **Aim at the enemy where vanilla would show it.** A vanilla client moves other players to a new position over 3 ticks; azalea puts them
  there at once, and the bot picks its hits from that. Probably the cause of the reach flags, not proven yet. Check the 26.4.1 code, then do
  the same in `azalea_bot` and repeat the test without a margin.
- [ ] **Find out why GrimAC's Simulation check still flags the bot** now and then, at every ping.
- [ ] **The same anticheat test for the mod**, which hits through the real client.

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
- [ ] **Give the sword model a reason to remember (`--lstm`).** Without a memory it only sees the present tick, so it can't notice habits (like
  always jumping or strafing one way) or count the hits of a combo. sword-v1.3 with an LSTM added (`add_memory.py`) and 1,200 updates of
  training doesn't use it: 70.6% wins against the archive, 70.3% with the memory wiped every tick, sword-v1.3 itself 71.3%.
  At 700 updates it looked useful (71.4% against 69.5%), which didn't last. Probably most opponents have no habit
  that a memory helps against. Next try: opponents that keep one habit for a whole match and can only be punished by remembering it
  (always jump-reset the 3rd hit, bait every second approach). Again wipe the memory to see whether it is used.
  Old copies of a policy with memory play one at a time on the CPU, so use `--opponent-pool-size 2`, or batch them first.
- [ ] **Improve on sword-v1.3** (released 2026-12-31: beats every older model, 11:0 live against one person, 56% of its live hits unanswered).
  Use everything in the sword guide (the user's decision, 2026-12-31): "How to Actually Get Good at Minecraft PvP", Intel Edits,
  https://www.youtube.com/watch?v=G_-FqCxdnAE. Free hits are near their limit, measured with specialists trained for them alone: 8-9% against
  a model that hardly ever misses (84% of both sides' swings come within a tick of each other), 72% against one with human hands (v1.3: 68%, v1.2: 72%).
  Still open: 4.1 button changes a second (`probe_human.py` allows 4), 0-0.4 sprint sweeps a minute (in fights that start right after a
  sprint hit it holds W and hits in 29%, with more damage dealt), 88-90% against the fly-out, weak-hit and sweep styles.
  In training since 2026-12-31: `--reward-free-hit-bonus`, own prices for sprint sweeps and weak hits, `--reward-chase-sweep-bonus`, looking away while
  flying out, `--random-start-exchange`, and opponents that jump-reset, bait, wait, uppercut, hop, sweep and hit weakly.
  To check on the finished model, and to train on purpose if it doesn't use them:
  - [ ] **Win the way back in.** About 75% of the model's hits come right after the two were over 4.5 blocks apart, but
    both run back in and hit at almost the same moment. The guide: be faster at contact (half a second of run-up), bait the swing, or delay the hit.
  - [ ] **Sprint sweeps:** the starting model has none, because they cost as much as any plain hit. Used to chase somebody who
    holds S, and against deflections (sprint hit, keep W, sweep, punish crit when they deflect, fly out).
  - [ ] **Weak hits, only where the guide uses them:** one or two before the enemy leaves reach, to set up a free or double crit, or
    right after a miss on an enemy who holds S. Not as spam in a normal trade.
  - [ ] **Take hits while falling, give them to an enemy on the ground** (falling knockback doesn't lift, so the speed is back sooner).
  - [ ] **Deflections** (also S-tap and reverse ones), **jump resets** (rarely), **punish and double crits, sprint crits** (W held),
    **uppercuts, lunges, hops, delayed sprint hits** (the 2nd to 4th hit of a combo) and **strafing** to fine-tune the distance.
  - [ ] **Turning around in mid-air during a fly-out** is free now, but at 0.2 rad per tick a half turn takes 16 ticks, longer than
    most fly-outs. More needs a higher `max_look_delta`, so a model trained anew. `probe_human.py` must not count it as a spin.
  - [ ] **Ping:** the more ping both have, the longer trades last, so run up from farther away. Compare the model by ping.
- [ ] **High ping is a weakness.** Measured 2027-01-01 with sword-v1.3 and both fighters at the same ping: against exploiters 7, 8 and 9
  it wins 61-79% at 5 and 20 ms, 47-61% at 50, about 43% at 90 and 19-27% at 150 and 200. The older models drop as much. Against human hands it
  won every match at every ping. Training mostly has 20 to 50 ms and nothing above 90: try more matches at 90 to 200.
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
