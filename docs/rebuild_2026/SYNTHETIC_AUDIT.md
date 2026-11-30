# Audit of the synthetic evaluation sets

## Timeline of the test-split rewrite (factual record)
1. **Version 0.** The generator, vocabulary and phrasing templates were written together with the deterministic context rules. This covered families 0–1 (dev) and 2–3 (test, version 0).
2. **Rule baselines A and B on dev and on test version 0** (no language model). Rules scored forward flag F1 0.951 on dev and 0.929 on test version 0. Because the rules and the test phrasing had been written together, this was recognised as circular.
3. **Rules frozen** as `rules-v1` (`rules.py`, `lexicon.py`). No rule or cue-lexicon change was made after this point.
4. **Test families 2–3 rewritten (version 1).** The new phrasing deliberately includes natural constructions outside the frozen cue lexicon. Test notes were also given synonym or abbreviation surface forms. The dev families and the vocabulary split were unchanged.
5. **Verifier design chosen on dev only.** All language-model design choices (extractor, verifier, judge/hybrid/blind, reverse mode) were made on the dev split and recorded in `experiments_2026/configs/frozen_choices.json` **before any language-model run on the test split.** No language model was ever run on test version 0.

## Assessment
**Bias risk.** The version 1 test phrasing was written by the same author, with knowledge of where the rules failed. It therefore probably understates rule performance relative to text the rules were not designed against: it is adversarial to rules-v1 by construction. It does **not** favour the language-model verifier through tuning, since no verifier setting was chosen on test. However, the rewrite was not blind to the general fact that the verifier reads context.

**Mitigation: an independent confirmation split.** This split (`confirm`) was then created:
- **Templates:** new families 4–5, written on 2026-11-29. They mix plain cue-bearing phrasing ("No complaints of …", "Discontinue …", "Hold … until …") with indirect phrasing ("has not been a problem", "in remission", "Initial concern for … resolved after a negative workup").
- **Vocabulary:** the test vocabulary (disjoint from dev), with a new random seed (2026) and 120 notes.
- **Frozen protocol:** recorded in `experiments_2026/configs/frozen_confirm.json`, with SHA-256 hashes of every source file and the configs, **before** any confirmation run.
- **Run once:** the confirmation split is run once with the frozen design. Its results were not used to change any code, prompt, threshold or model choice.

**Remaining limitation.** The confirmation templates were written after test results had been seen, by the same author, so they are independent of tuning but not of authorship. Templates written by people outside the project would be a stronger test.

## Shortcut check
Injected errors move attributes toward an affirmative reading (ruled out shown as confirmed, family shown as patient, stopped shown as continued), so some extracted attribute values are always "supported" (`synthetic_results/test_shortcut_balance.json`).
- A note-blind "flag every affirmative assertion" rule reaches forward flag F1 0.612 on test.
- The blind verifier never sees the asserted attributes and cannot use this shortcut.
- The rule baseline compares asserted attributes with attributes read from the note; it does not use attribute priors either.
