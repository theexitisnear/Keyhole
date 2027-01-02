//! What the server and `chat` ask of the model (`Model`): each a field or a method of `Qwen4`, described where it stands.

use super::*;
use crate::model::{self, Model, Need};
use crate::sampling::Draws;

impl Model for Qwen4 {
    fn ctx(&self) -> usize { self.ctx }
    fn vocab(&self) -> usize { self.vocab }
    fn pos(&self) -> usize { self.pos }
    fn tune(&self) -> crate::tune::State { self.tune }
    fn batch(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> { Qwen4::batch(self, tokens, false) }
    fn write(&mut self, token: u32, pick: &mut dyn FnMut(Row, Option<u32>) -> (u32, bool)) -> io::Result<()> { Qwen4::write(self, token, pick) }
    fn rewind(&mut self, pos: usize) -> usize { Qwen4::rewind(self, pos) }
    fn goes_on_from(&self, shared: usize) -> usize { Qwen4::goes_on_from(self, shared) }
    fn call_pieces(&self) -> (usize, usize, usize) { Qwen4::call_pieces(self) }
    fn pin(&mut self, stay: Stay) { Qwen4::pin(self, stay) }

    fn batch_on(&mut self, tokens: &[u32]) -> io::Result<()> { Qwen4::batch_on(self, tokens) }
    /// A piece takes a second at the most: nobody is asked in its midst.
    fn batch_while(&mut self, tokens: &[u32], logits: bool, _on: &mut dyn FnMut(f64) -> bool) -> io::Result<Option<Vec<f32>>> {
        if logits { Qwen4::batch(self, tokens, false).map(Some) } else { Qwen4::batch_on(self, tokens).map(|()| Some(vec![])) }
    }
    fn batch_next(&mut self, tokens: &[u32]) { Qwen4::batch_next(self, tokens) }
    fn rounds(&self) -> bool { self.read16 }
    fn restart(&mut self) -> io::Result<usize> { Qwen4::restart(self) }
    fn no_wait(&self) -> bool { self.no_wait }
    fn checkpoints_ahead(&mut self) -> u64 { Qwen4::checkpoints_ahead(self) }
    fn drawing(&mut self, sampled: Option<bool>, draws: Option<Draws>) { (self.sampled, self.draws) = (sampled, draws) }
    fn looking(&mut self, _reach: Option<f64>) {} // the draws of `drawing` say which logits it sends (few.rs)
    fn weighing(&mut self, _most: Option<usize>) {} // as `looking`
    fn has_head(&self) -> bool { Qwen4::has_head(self) }
    fn kvram_report(&self) -> Option<String> { Qwen4::kvram_report(self) }

    fn pictures(&self) -> Option<(usize, u32)> { Some((self.d, self.image_token)) }
    fn see(&mut self, pictures: Vec<Picture>) { Qwen4::see(self, pictures) }
    fn gpu(&self) -> Option<&Gpu> { Some(Qwen4::gpu(self)) }
    /// The experts leave enough RAM, and the GPU may have theirs as memory of its own.
    fn lend(&mut self, _bytes: u64) -> io::Result<u64> { Ok(0) }
    fn take_back(&mut self) {}

    fn park_refused(&self) -> Option<&'static str> { Qwen4::park_refused(self) }
    fn park_need(&self, shared: usize) -> Need { Qwen4::park_need(self, shared) }
    fn park(&mut self, shared: usize, need: Need) -> Option<model::Parked> {
        let parked = Qwen4::park(self, shared, need);
        self.gpu.wait();
        parked.map(|p| {
            let (end, places, bytes) = (p.pos, p.places(), p.bytes);
            model::Parked::new(p, end, places, bytes)
        })
    }
    fn unpark(&mut self, parked: model::Parked, tokens: &[u32]) -> io::Result<()> {
        let done = Qwen4::unpark(self, parked.context(), tokens);
        self.gpu.wait();
        done
    }

    fn plan(&self) -> Result<Plan, &'static str> { Qwen4::plan(self) }
    fn went_back(&mut self) -> Option<usize> { Qwen4::went_back(self) }
    fn states(&self) -> Vec<Saved> { Qwen4::states(self) }
    fn end(&self) -> Saved { Qwen4::end(self) }
    fn pictures_held(&self) -> Vec<[usize; 3]> { Qwen4::pictures_held(self) }
    fn rows_whole(&self) -> io::Result<()> { Qwen4::rows_whole(self) }
    fn rows_out(&mut self, plan: &Plan, blocks: std::ops::Range<usize>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<()> { Qwen4::rows_out(self, plan, blocks, put) }
    fn state_out(&mut self, serial: Option<u64>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<bool> { Qwen4::state_out(self, serial, put) }
    fn take_saved(&mut self, plan: &Plan, states: &[Saved], pictures: &[[usize; 3]], tokens: &[u32], fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> { Qwen4::take_saved(self, plan, states, pictures, tokens, fill) }

    fn supports_multislot(&self) -> bool { true }
    fn multislot_slots(&self) -> usize { Qwen4::multislot_slots(self) }
    fn multislot_slot_pos(&self, slot: usize) -> Option<usize> { Qwen4::multislot_state(self, slot).map(|s| s.pos) }
    fn multislot_reset_slot(&mut self, slot: usize, base_pos: usize, cap: usize) -> io::Result<()> { Qwen4::multislot_reset_slot(self, slot, base_pos, cap) }
    fn multislot_fork_slot_live(&mut self, parent_slot: usize, child_slot: usize, child_base_pos: usize, child_cap: usize) -> io::Result<()> { Qwen4::multislot_fork_slot_live(self, parent_slot, child_slot, child_base_pos, child_cap) }
    fn multislot_prefill(&mut self, slots: &[usize], prompts: &[&[u32]]) -> io::Result<()> { Qwen4::multislot_prefill(self, slots, prompts) }
    fn multislot_step_argmax(&mut self, slots: &[usize], tokens: &[u32]) -> io::Result<Vec<u32>> { Qwen4::multislot_step_argmax(self, slots, tokens) }
    fn multislot_can_draft_main(&self) -> bool { self.head.is_some() && self.multislot.as_ref().is_some_and(|ms| !ms.def_layers.is_empty()) }
    fn multislot_slot_prev_acc(&self, slot: usize) -> usize { Qwen4::multislot_state(self, slot).map_or(0, |s| s.prev_acc) }
    fn multislot_verify_argmax(&mut self, slots: &[usize], slices: &[&[u32]]) -> io::Result<Vec<u32>> { Qwen4::multislot_verify(self, slots, slices, true).map(|(_, ids)| ids) }
    fn multislot_commit(&mut self, slot: usize, accepted: &[u32]) { Qwen4::multislot_commit(self, slot, accepted) }
    fn multislot_draft_main(&mut self, main_pos_before: usize, accepted: &[u32], next_tok: u32, draft: usize) -> io::Result<Vec<u32>> { Qwen4::multislot_draft_main(self, main_pos_before, accepted, next_tok, draft) }
}

#[cfg(test)]
mod tests {
    /// Qwen4 has everything the server can ask for, so no method of the trait may be left to its own body here: that one says
    /// the model has none of it, and the compiler takes it without a word.
    #[test]
    fn every_method_of_the_trait_is_qwen4s_own() {
        fn named(text: &str) -> Vec<&str> {
            text.lines().filter_map(|line| line.strip_prefix("    fn ")?.split('(').next()).collect()
        }
        let asked = include_str!("../model.rs").split("pub trait Model {").nth(1).expect("the trait");
        let (asked, own) = (named(asked), named(include_str!("served.rs").split("mod tests").next().expect("the part")));
        assert!(asked.len() > 10, "the trait's methods, one a line: {asked:?}");
        let left: Vec<&str> = asked.into_iter().filter(|name| !own.contains(name)).collect();
        assert!(left.is_empty(), "left to the trait's own body: {left:?}");
    }
}
