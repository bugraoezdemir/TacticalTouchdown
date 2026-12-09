//! The run's configuration: the switch values that differ between the league and the arena (the only ones;
//! parity/gen_consts.py lists them in src/consts/config_dependent.txt), and the luck that comes with them.

use crate::luck::Luck;

#[derive(Clone, Debug)]
pub struct Config {
    /// decisions/off_ball.py SMOOTH_PACE (FB_SMOOTH_PACE=1)
    pub smooth_pace: bool,
    /// dice2.py ON (FB_DICE2=1)
    pub dice2: bool,
    /// luck.py KEYED (FB_KEYED_RNG=1)
    pub keyed: bool,
    /// luck.py SCALE (FB_LUCK_SCALE)
    pub luck_scale: f64,
}

impl Config {
    pub fn league() -> Self {
        Config { smooth_pace: false, dice2: false, keyed: false, luck_scale: 1.0 }
    }
    pub fn arena() -> Self {
        Config { smooth_pace: true, dice2: true, keyed: true, luck_scale: 1.0 }
    }
    pub fn by_name(name: &str) -> Option<Self> {
        match name {
            "league" => Some(Self::league()),
            "arena" => Some(Self::arena()),
            _ => None,
        }
    }
}

/// What a running match carries besides its state: the configuration and the keyed-luck counters.
#[derive(Clone, Debug)]
pub struct Ctx {
    pub cfg: Config,
    pub luck: Luck,
    /// mind.BALL: where the ball was at the start of this tick (mind.begin_tick)
    pub mind_ball: Option<crate::num::V2>,
}

impl Ctx {
    pub fn new(cfg: Config) -> Self {
        let luck = Luck::new(cfg.keyed, cfg.luck_scale);
        Ctx { cfg, luck, mind_ball: None }
    }
}
