//! A reflex for an enemy that stays behind the bot.
//!
//! The policy can get stuck with a passive enemy at its back (a respawn, a
//! teleport): it strafes one way while it turns slowly the other way, which
//! keeps the enemy behind it for good. Training on that situation did not cure
//! it, so once it lasts [`PATIENCE_TICKS`] this turns the bot around and then
//! hands control back.

use std::f64::consts::PI;

use crate::Action;

/// How long the enemy has to be behind before the reflex starts (0.5 s).
const PATIENCE_TICKS: u32 = 10;
/// "Behind": further than this from straight ahead (100 deg).
const BEHIND: f64 = PI * 5.0 / 9.0;
/// The reflex ends once the enemy is this close to straight ahead (45 deg).
const FACING: f64 = PI / 4.0;
/// Turn rate, the fastest one the policy itself can ask for (rad/tick).
const TURN: f64 = 0.2;

#[derive(Debug, Default)]
pub(crate) struct TurnAround {
    behind_ticks: u32,
    /// The way it is turning, fixed at the start so an enemy straight behind
    /// can't make it dither. `None` = the policy is in control.
    direction: Option<f64>,
}

impl TurnAround {
    /// Call once per tick with the nearest enemy in the yaw frame (`x` right,
    /// `z` ahead), or `None` without one. Returns `action`, changed only while
    /// the reflex is turning the bot.
    pub fn apply(&mut self, enemy: Option<(f64, f64)>, pitch: f64, action: &Action) -> Action {
        let Some((x, z)) = enemy else {
            *self = Self::default();
            return action.clone();
        };
        let to_enemy = (-x).atan2(z); // the yaw change that would face it
        self.behind_ticks = if to_enemy.abs() > BEHIND { self.behind_ticks + 1 } else { 0 };
        if to_enemy.abs() < FACING {
            self.direction = None;
        } else if self.direction.is_none() && self.behind_ticks > PATIENCE_TICKS {
            self.direction = Some(to_enemy.signum());
        }
        match self.direction {
            None => action.clone(),
            Some(direction) => Action {
                yaw_delta: direction * TURN,
                pitch_delta: (-pitch).clamp(-TURN, TURN),
                move_x: 0.0,
                attack: false,
                ..action.clone()
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stuck policy: strafe one way, turn slowly the other way, look up.
    fn stuck() -> Action {
        Action { move_x: -1.0, yaw_delta: 0.03, pitch_delta: -0.04, attack: true, ..Action::default() }
    }

    #[test]
    fn turns_around_to_an_enemy_that_stays_behind() {
        for start in [PI, -PI + 0.01, 2.8, -2.8] {
            let (mut reflex, mut to_enemy, mut pitch) = (TurnAround::default(), start, -1.5_f64);
            let mut ticks = 0;
            while to_enemy.abs() >= FACING {
                let a = reflex.apply(Some((-to_enemy.sin(), to_enemy.cos())), pitch, &stuck());
                // Under the policy alone the enemy stays where it is.
                if a.yaw_delta.abs() == TURN {
                    to_enemy -= a.yaw_delta;
                    to_enemy = (to_enemy + PI).rem_euclid(2.0 * PI) - PI;
                    pitch += a.pitch_delta;
                }
                ticks += 1;
                assert!(ticks < 30, "still not facing from {start}");
            }
            assert!(pitch.abs() < 0.01, "looks level again: {pitch}");
            let a = reflex.apply(Some((-to_enemy.sin(), to_enemy.cos())), pitch, &stuck());
            assert_eq!((a.move_x, a.attack), (-1.0, true), "the policy is back in control");
        }
    }

    #[test]
    fn leaves_the_policy_alone_in_a_normal_fight() {
        let mut reflex = TurnAround::default();
        for t in 0..200 {
            // Behind for a moment only, now and then, and otherwise in front.
            let enemy = if t % 20 < 8 { (0.5, -2.0) } else { (0.5, 2.0) };
            let a = reflex.apply(Some(enemy), 0.0, &stuck());
            assert_eq!((a.yaw_delta, a.move_x, a.attack), (0.03, -1.0, true));
        }
        reflex.behind_ticks = PATIENCE_TICKS;
        assert_eq!(reflex.apply(None, 0.0, &stuck()).yaw_delta, 0.03);
        assert_eq!(reflex.behind_ticks, 0, "no enemy resets it");
    }
}
