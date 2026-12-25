//! Quality mode: a second pass of the engine over the clip at twice its frame rate, the frames in
//! between made by the network (`net`), mixed into the ordinary result where the engine is not sure
//! of its own motion (engine::BlurCfg::mix writes that mask).
//!
//! Why both: measured against 120 fps recordings the network's motion is
//! smoother in water, grass and next to hand-held objects, but it loses thin things that stand
//! still in front of fast scenery (an antenna, a HUD), exactly what the engine gets right.

use crate::engine::{self, Engine, SubmitOpts, Ticket};
use crate::net::{Mid, Net};
use crate::{Error, Result, Step, TilePlan};
use ash::vk;
use std::collections::VecDeque;

/// `Net::mismatch` above which two frames are treated like two scenes. Measured: at most 0.62 in
/// five recordings with flicks up to 500 px per frame; 0.8 and more for a picture that flashes up
/// for one frame, a teleport, and the worst tenth of a timelapse.
const MISMATCH: f32 = 0.75;

pub(crate) struct Second {
    net: Net,
    eng: Engine,
    plan: Option<TilePlan>,
    /// source frames of this pass per output frame
    step: u64,
    /// finished or running outputs, oldest first
    outputs: VecDeque<Ticket>,
    hud: bool,
}

impl Second {
    /// `step`: frames of the doubled clip per output frame; `plan`: see `TilePlan`
    pub fn new(net: Net, eng: Engine, plan: Option<TilePlan>, step: u32, hud: bool) -> Second {
        Second {
            net,
            eng,
            plan,
            step: step as u64,
            outputs: VecDeque::new(),
            hud,
        }
    }

    /// AI Masking: where the mask of source frame `i` goes: to frame i of the doubled clip (2 i)
    /// and to the picture after it.
    pub fn ai_vk(&self, i: u64) -> Result<[vk::Buffer; 2]> {
        Ok([self.eng.ai_vk(2 * i)?, self.eng.ai_vk(2 * i + 1)?])
    }

    /// The next source frame (NV12 bytes in `src`; free again on return), or the end.
    pub fn feed(&mut self, src: Option<vk::Buffer>, step: Step) -> Result<()> {
        let Some(src) = src else {
            return self.push(None);
        };
        if self.eng.frames_in() == 0 {
            let s = self.slot(0)?;
            self.net.next(src, None, Some(self.eng.staging_vk(s)))?;
            self.net.wait()?;
            return self.push(Some(s));
        }
        let (s1, s2) = (self.slot(0)?, self.slot(1)?);
        // nothing lies between two scenes or two copies of a frame
        let how = match step {
            Step::Cut | Step::Repeat => Mid::Copy,
            Step::Normal | Step::Fade => Mid::Net,
        };
        self.net.next(
            src,
            Some((self.eng.staging_vk(s1), how)),
            Some(self.eng.staging_vk(s2)),
        )?;
        self.net.wait()?;
        // Nothing in common: the network's picture would be both frames on top of each other.
        let step = if how == Mid::Net && self.net.mismatch() > MISMATCH {
            self.net.copy(src, self.eng.staging_vk(s1))?;
            self.net.wait()?;
            Step::Cut
        } else {
            step
        };
        match step {
            Step::Cut => self.eng.mark_cut(),
            Step::Repeat => self.eng.mark_repeat(),
            Step::Fade => self.eng.mark_fade(),
            Step::Normal => {}
        }
        self.push(Some(s1))?;
        match step {
            Step::Cut | Step::Repeat => self.eng.mark_repeat(),
            Step::Fade => self.eng.mark_fade(),
            Step::Normal => {}
        }
        self.push(Some(s2))
    }

    /// staging slot of the `ahead`-th next push, once its last upload has finished
    fn slot(&self, ahead: u64) -> Result<usize> {
        let n = self.eng.frames_in() + ahead;
        let nst = engine::NST as u64;
        if n >= nst {
            self.eng.wait_up(n - nst + 1)?;
        }
        Ok((n % nst) as usize)
    }

    fn push(&mut self, slot: Option<usize>) -> Result<()> {
        let next = self.eng.next_output_index();
        let jobs = match (self.plan.as_mut(), next) {
            (Some(pl), Some(c)) => {
                let mut jobs = pl.jobs(c, self.eng.sides(c, slot.is_none()))?;
                // Shown by itself (twice the frame rate), a made picture takes the HUD from the
                // real frame before it: the network bends letters in front of fast scenery.
                if self.step == 1 && c % 2 == 1 {
                    let targets = jobs.iter_mut().flat_map(|j| j.targets.iter_mut());
                    targets.flatten().for_each(|t| t.centre = -1);
                }
                Some(jobs)
            }
            _ => None,
        };
        let blur = match &jobs {
            Some(j) => !j.is_empty(),
            None => next.is_some_and(|c| c.is_multiple_of(self.step)),
        };
        if slot.is_none() && !blur {
            return Ok(());
        }
        if let Some(j) = jobs {
            self.eng.set_jobs(j)?;
        }
        if let Some(c) = next {
            let s = (c as usize) % engine::RING;
            if self.outputs.iter().any(|t| t.out_slot == s) {
                return Err(Error("internal: quality pass ran ahead".into()));
            }
        }
        let opts = SubmitOpts {
            blur,
            export_flow: false,
            hud_update: !blur && self.hud,
        };
        let t = self.eng.push(slot, opts)?.ticket;
        self.outputs.extend(t.filter(|t| t.has_output));
        Ok(())
    }

    /// Mixes this pass's next output into `first` (the ordinary output followed by its mask).
    pub fn mix_into(&mut self, first: vk::Buffer) -> Result<()> {
        let t = self
            .outputs
            .pop_front()
            .ok_or_else(|| Error("internal: quality pass is behind".into()))?;
        self.eng.wait(&t)?;
        self.net.mix(first, self.eng.out_vk(t.out_slot))?;
        self.net.wait()
    }

    /// Twice the frame rate: this pass's outputs are the result (`step` 1, nothing is mixed).
    /// The output slots the next `feed` writes to.
    pub fn next_slots(&self) -> [usize; 2] {
        // (nothing comes out of the first push)
        let c = self.eng.next_output_index().unwrap_or(0);
        [c, c + 1].map(|c| (c as usize) % engine::RING)
    }

    /// outputs not taken yet
    pub fn running(&self) -> usize {
        self.outputs.len()
    }

    /// Waits for the oldest output and hands over its slot.
    pub fn take(&mut self) -> Result<Option<usize>> {
        let Some(t) = self.outputs.pop_front() else {
            return Ok(None);
        };
        self.eng.wait(&t)?;
        Ok(Some(t.out_slot))
    }

    pub fn out_buf(&self, s: usize) -> engine::HostBuf {
        self.eng.out_buf(s)
    }

    pub fn idle(&self) {
        let _ = self.eng.idle();
    }
}
