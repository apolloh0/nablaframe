# Phase 8 spec: the self-learning ledger

Status: draft, proposed with C12 and D63 to D69, none of them ruled yet. Every bar marked *set by feasibility* waits for a feasibility round that comes before any delta (D37). Charter: [../charter.md](../charter.md). Rulings: [../decisions.md](../decisions.md).

## Purpose

Phases 1 to 7 read, move and replace what training produced, and every gate held still while the training run was replayed. Phase 8 lets a model change itself and keeps a record of it. This is the charter's last v1 scope row: test-time training and expert iteration on verifiable tasks, under a ledger with anchor results, lens diff, regression gate and revert. Promotion stays human. It also checks the last box on the done-for-v1 list: one self-update logged, evaluated and reverted.

- **The ledger:** an append-only log of self-updates, one run's at a time. Each entry holds its request, its base and updated state hashes, the batch hashes of everything it trained on, and the code identity of what computed it (D18, D47). Every update gets three things:
  - its **anchor results** measured before and after
  - its **lens diff:** what changed, at the output, in which component, and in which named features
  - a **regression gate** label: admissible or not
- **Revert:** a new entry restores the base state, checked bit for bit. The ledger never promotes. A promoted state is a D-entry in apolloh0's hand.
- **Leave-a-batch-out replay** (D35) is a training-time counterfactual: retrain without one batch and see what that batch taught. It is the ledger's question asked of the original run. The notebook's open question goes first: what taught two-hop its composing route between steps 5,000 and 6,000 (finding 11, H6).

The charter's non-goal stands: this is not open-ended self-improvement. Every update is one declared request, runs a fixed number of steps, and is reverted unless a person promotes it.

Expect nulls. Two-hop already answers 74.3% at step 5,000, and its composing route may need far more than a self-update supplies. Test-time training on a 27-token window writes facts into the weights, which small transformers are known to resist composing (D32). The composing route may be taught by no single batch, or by no single group of 100. Each null is a result, and the spec says where each one is shown.

Human gate H8 asks three questions:

- Is the ledger exact? Every self-update must be reproducible from its request, and its revert must restore the base bit for bit. The regression gate must refuse a planted harmful update and admit a no-op. The lens diff must localize a planted change and show nothing for a no-op.
- What did the first self-updates do? This covers expert iteration on modular addition and two-hop, and test-time training on two-hop. Each must be logged, evaluated against its anchors, given its lens diff, and reverted, with nulls shown as results.
- Does leave-a-batch-out replay find a planted batch's lesson and nothing in an ordinary batch? And what did it find, or fail to find, about two-hop's steps 5,000 to 6,000?

## Rulings

Proposed with this spec. Committing them is the ruling. Their numbers follow D62 and may change when apolloh0 commits them. apolloh0 chose the scope below on 2026-12-10.

**C12: Tracr-compiled models and the architecture dial leave v1.**

- In Scope for v1, the Models row becomes "GPT-2-style, 1–30M parameters".
- The Data row drops "Tracr-compiled models".
- Phase 8, the self-learning ledger, is v1's last phase.
- Both stay named as later work. Tracr waits for a LayerNorm-free, ReLU setting of the dial (D31).
- Earlier entries and specs keep their wording.
- Reason:
  - Neither is on the done-for-v1 list.
  - Each dial setting reruns every phase's gates.
  - Tracr adds a dependency v1 doesn't need. It builds on Haiku, and its current status hasn't been checked.
  - Modular addition already gave crystallize-this its closed-form ground truth (D54, D61).

**D63: the ledger.**

- **The ledger:** each run's is an append-only folder at `runs/phase8/ledger/<run>/`, holding one JSON file per entry and an `index.json`, as gesture records are kept (D47).
- **Entries:** frozen dataclasses with a JSON form. Each one's identity is the SHA-256 of its canonical JSON.
  - **`update`:**
    - the request
    - the base checkpoint's step and state hash
    - the updated state's hash, the state itself saved beside it with `save_params`
    - the batch hashes of every batch it trained on, in order
    - the code identity of the modules that computed it
  - **`evaluation`:**
    - the update it evaluates
    - the anchors, before and after (D65)
    - the lens diff (D66)
    - the regression gate's label: `admissible` or `not admissible`, with the anchors that failed
  - **`revert`:** the update it reverts and the restored state's hash. That hash must equal the base's, and the anchors measured on the restored state must equal the base's anchors bit for bit.
- **The ledger's labels, never a verdict (D47):** it holds no pass or fail, and no `promote` entry exists. A promoted state is a D-entry.
- **Supersession:** an entry is never edited. A correction is a new entry that names the one it supersedes, as the trace store's corrections are.
- **The base and updates:** the base is always one of the run's own checkpoints. An update never builds on another update in Phase 8.

**D64: expert iteration and test-time training.**

- **Verifiable:** a task's answer is computed from the window by the task's own construction, never by a model.
  - Modular addition's is `(a + b) mod p` at `=`.
  - Two-hop's is `c` at `⇒`: the object of the fact whose subject is the object of `a`'s fact.
  - Induction stays an anchor only, since it answers 100.0% at its final checkpoint (G4.1). The reference run has no verifier (D44).
- **The bases**, chosen where the model still has room to improve:
  - Modular addition at step 1,300. Its fourier write holds there while held-out accuracy is below 0.9 (D61, G7.4). Feasibility may move the step within 1,100 to 1,600, and the step it picks is fixed in the spec before any delta.
  - Two-hop at step 5,000, where it answers 74.3% through its earlier route and holds no `b` at `⇒` (notebook finding 11).
- **The practice set, kept disjoint from everything measured:**
  - Modular addition's 8,938 held-out pairs are split once by `default_rng(80).permutation`. The first 4,469 are the practice set and the other 4,469 the evaluation set, each kept in ascending order. G7.1's probe and G7.4's held-out reads stay as they were, and every Phase 8 anchor reads the evaluation set only.
  - Two-hop draws practice windows from `task.batch_for_step(80, round, size)`, a seed no gate has used. Its anchors read Phase 5's held-out windows (`zoo_windows`, seed 7).
- **Expert iteration:** `R` rounds. Each round runs four steps:
  1. Samples `n` practice items.
  2. Samples the answer token once per item from the model's distribution at the answer position, at temperature 1.
  3. Keeps the items whose sample the verifier accepts.
  4. Trains `s` steps on the kept items. The loss is cross-entropy at the answer position only, so nothing else in the window is fitted.
  - **The optimizer:** a fresh AdamW, with the run's weight decay on matrices, constant learning rate `lr`, no warmup, and batch `B` drawn from the kept items by `default_rng([81, round, step])`. Zoo checkpoints hold parameters only (`save_params`), so the run's own optimizer state isn't available without a replay. The request declares the fresh optimizer.
  - **Recorded per round:** the share kept, which is the model's sampled accuracy on practice items, and the evaluation set's accuracy.
  - **Settings:** `R`, `n`, `s`, `B` and `lr` are *set by feasibility*.
- **Test-time training**, on two-hop only, since a modular-addition window holds 3 tokens and nothing to train on:
  - For each evaluation window, take `t` steps of next-token loss on its positions 0 to 24, everything before the answer, from the base, with a fresh AdamW at `lr_t`.
  - Then read the answer at 25 and discard the trained state.
  - The ledger holds one `update` entry per request, whose updated state is the base, since every window's state is reset by construction. Its evaluation records the evaluation set's accuracy and KL with test-time training against without.
  - `t` and `lr_t` are *set by feasibility*.
  - It is read at the base, step 5,000, and recorded at the final checkpoint too.
- **Every update is reverted** in Phase 8. The done-list's self-update is modular addition's expert iteration, logged, evaluated and reverted by G8.4.

**D65: anchor results and the regression gate.**

- **A run's anchors** are its judged results that can be measured at one state, on the evaluation set:
  - **Modular addition:**
    - G7.1's held-out accuracy at 2, with position 0 as a control
    - the fewest frequencies holding 0.75 of the embedding's non-constant energy
    - the logits' R² against those frequencies' cosines
    - G7.4's crystallization KL for the block write, as a table and in the fourier form, each refitted at the state as D56 refits across training
  - **Two-hop:**
    - G4.1's accuracy, with broken chains as a control
    - G4.3's aligned patch swap rate at `⇒` after blocks 1 and 2
    - G7.4's block-3 write crystallization KL
  - **Induction:** G4.1's mechanism accuracy and its controls. It only matters if an update ever touches the induction run; Phase 8's don't.
- **Drift:** the KL from the base's prediction to the updated state's at every position of the anchor windows, averaged. It is recorded and gated.
- **Names and edges are recorded, not gated:**
  - G6.2's judged names and G6.3's hop are read through the base run's final dictionaries, as generalize-this reads checkpoints (D52): F1 and follows, before and after.
  - Rerunning them as gates costs hours per state.
- **The regression gate:** an update is `admissible` when both hold:
  - every anchor that met its bar at the base still meets it after the update
  - the drift is at most a bar *set by feasibility*
  - An anchor that didn't hold at the base, such as two-hop's patch swap at step 5,000, is recorded as gained or not, and never fails the gate.
- **The label is the ledger's.** Promotion is apolloh0's (D63).

**D66: the lens diff.** It is three readings, each with a meter, and lens rows beside them.

- **(a) The output diff,** on the anchor windows at the answer position:
  - the drift
  - the share of windows whose top token changed
  - of those, the share that changed from wrong to right and from right to wrong, by the verifier
- **(b) The component diff:**
  - For each component `swap` can move (D26): the embeddings, and each block's attention, MLP and whole block. Take the component from the updated state into the base, then read the swapped model's KL to the updated state's prediction.
  - The component's share is `1 − KL(updated ∥ swapped) / KL(updated ∥ base)`.
  - Recorded beside them: every component's share, and the sum of the shares of the attention and MLP components, which needn't be 1.
  - The meter is the largest share.
  - Undefined when `KL(updated ∥ base)` is 0. The record then says the update moved nothing.
- **(c) The feature diff:**
  - For each judged name on the run, F1 and follows at the base and at the updated state, through the base run's final dictionaries (D52).
  - Names gained or lost at the meter's floor, F1 0.5 (D49).
  - On modular addition, G7.2's recorded names, which don't hold the sum. The record says so.
- **Lens rows, recorded only:**
  - The logit lens's ranks of the task's variables at each block, before and after.
  - The J-lens is left out, since its fit costs about 160 s per layer and state (D17).
  - D39 is why the lens rows can't stand alone: on two-hop, both lenses rank `b` opposite to where patching finds it.

**D67: an update's states can be swapped with their base.** A ledger update's updated state counts as a checkpoint of its base run for `swap` (D26), named by its state hash. D26 swaps between checkpoints of the same run. An updated state descends from one of them and shares its config and tokenizer, so the component diff needs nothing else.

**D68: leave-a-batch-out replay.**

- **Leaving out step `k`:** the optimizer doesn't step at `k`.
  - The parameters and the optimizer state, its update count included, stay as they were after step `k − 1`.
  - Every later step trains on its own batch at its own learning rate, both indexed by the step as in the run.
  - A group of steps is left out the same way, each step skipped.
- **The trainer:** `run_until` gains a keyword `skip=frozenset()`.
  - With the default, the loop is unchanged, and every run trains bit for bit as before (D29).
  - A step in `skip` is passed over without drawing its batch.
- **The replay's state:** zoo checkpoints hold parameters only. So the replay retrains from step 0 to the window's first step with the run's own optimizer.
  - Its parameters' hash must equal the stored checkpoint's before any step is left out.
  - Leaving out nothing must reproduce the window's last checkpoint bit for bit. This is D25's identity for replay.
- **Planted test,** on modular addition, the cheapest run:
  - A planted run trains the specimen's config with step `k₀`'s batch replaced by 512 pairs from the evaluation set, which training never sees.
  - Leaving out `k₀` and training to `k₀ + m`, the loss on those 512 pairs must rise against the planted run's by at least a bar.
  - Leaving out an ordinary step near `k₀` must move the same loss by at most a bar.
  - `k₀`, `m` and both bars are *set by feasibility*.
- **Two-hop's steps 5,000 to 6,000, recorded:**
  - **Measures at step 6,000:**
    - the probe for `b` after block 2 at `⇒`: 0.366 at step 5,000 and 0.981 at step 6,000 (finding 11)
    - G4.3's patch swap after block 2: 1.2% and 78.5%
    - accuracy: 74.3% and 96.7%
  - **Groups first:**
    - the ten groups of 100 consecutive steps, 5,000 to 5,099 through 5,900 to 5,999, each left out and trained to 6,000
    - A group moves a measure when its change is at least a bar *set by feasibility*.
    - Only a group that moves one is split into ten groups of 10, and only a group of 10 that moves one into single steps.
  - **A group that moves a measure** is also trained on to 7,000, to tell a delayed route from a prevented one.
  - **Cost on the Mac:** about 44 ms a step (G4.1: 874 s for 20,000). That is about 4 minutes for the ten groups and the replay from 0. Leaving out every step singly would take about 500,000 steps, about 6 h, and isn't run unless the groups lead there.
  - **The null is a result:** if no group moves a measure, the record says the route wasn't taught by any group of 100, and the study stops there.

**D69: D61's two viewer corrections land in this phase.** G8.7 rebuilds the views and the badges, so these land with it:

- **Modular addition's printed address** names its own interventions folder, so the compare panel no longer falls back to Phase 3's.
- **The crystallize-this badge** reads "the crystallization's label" where it read "the crystallization's verdict".

## What each run declares

| Run | Base | Verifier | Practice | Anchors | Update |
| --- | --- | --- | --- | --- | --- |
| Modular addition | step 1,300 | `(a + b) mod p` at 2 | 4,469 held-out pairs, seed 80 | G7.1's accuracy, frequencies, R²; G7.4's write as table and fourier; drift | expert iteration; the done-list's update |
| Two-hop | step 5,000 | `c` at 25 | `batch_for_step(80, round, size)` | G4.1's accuracy and broken chains; G4.3's swap after blocks 1 and 2; G7.4's block-3 write; drift | expert iteration; test-time training (also at the final checkpoint) |
| Induction | none | none | none | G4.1's mechanism accuracy and controls | none in Phase 8 |
| Modular addition, planted | the specimen's config, step `k₀`'s batch planted | none | none | none | leave-a-batch-out, judged |
| Two-hop, replay | step 5,000, replayed from 0 | none | none | none | leave-a-batch-out over 5,000 to 6,000, recorded |

## Discrimination tests

No feasibility round has run for Phase 8, so no measured value follows these bars yet. The round runs in the cloud workspace. It runs expert iteration from both bases, test-time training on two-hop, the planted batch, and the ten groups on a two-hop stand-in. Its numbers then fix every bar below, and its findings go to the notebook, tagged feasibility.

**The ledger (judged, G8.1):**

| Test | Bar |
| --- | --- |
| An update's request run twice | identical updated state hash; byte-identical entries |
| A revert | the restored state's hash equals the base's; the anchors on it equal the base's bit for bit |
| Request hashes over 64 requests | distinct and stable |
| A correction | a new entry naming the one it supersedes; no file rewritten |

**The regression gate (judged, G8.2):**

| Update | Bar |
| --- | --- |
| A no-op: zero steps | `admissible`; every anchor equal to the base's bit for bit; drift 0 |
| Planted harm on modular addition: expert iteration's settings trained on `(a + b + 1) mod p` as the answer | `not admissible`; held-out accuracy and the table write's KL among the failed anchors |
| Planted harm on two-hop: trained on `b` as the answer | `not admissible`; accuracy among the failed anchors |
| The drift bar | *set by feasibility*, between the no-op's 0 and the planted harms' drift |

**The lens diff (judged, G8.3):**

| Update | Bar |
| --- | --- |
| A no-op | every reading 0 bit for bit; the component diff says the update moved nothing |
| A planted change: the base with one component taken from the run's final checkpoint (two-hop's block-3 MLP; modular addition's block-0 MLP) | that component's share is the largest, at least a bar; every other single component's at most a bar; both *set by feasibility* |
| A random change: the same component moved by a Gaussian delta of the planted change's norm, seed 82 | recorded |

**Leave-a-batch-out (judged and recorded, G8.6):**

| Test | Bar |
| --- | --- |
| The replay from 0 | its parameters' hash equals the stored checkpoint's at the window's first step |
| Leaving out nothing | the window's last checkpoint reproduced bit for bit |
| The planted batch left out | the planted pairs' loss rises by at least a bar *set by feasibility* |
| An ordinary step left out | the planted pairs' loss moves by at most a bar *set by feasibility* |
| Two-hop's ten groups | recorded, with their descent |

**The self-updates (recorded, G8.4 and G8.5).** Each gives a ledger with its update, its evaluation and its revert. Nothing about what an update achieved is judged. The record shows:

- the anchors before and after
- the gate's label
- the lens diff
- the per-round shares kept

## Records, the viewer and badges

- **Ledgers built by G8.4 to G8.6,** at `runs/phase8/ledger/<run>/`, every entry with its states beside it.
- **The viewer gains a ledger panel**, a pure decode of the ledger's files (D13, D27).
  - **The meter first:** for each update, the gate's label, the drift and the largest component share.
  - **The anchors:** before and after, each with its bar.
  - **The lens diff:** the output diff, the component shares as one row per component, the feature diff, and the lens rows marked recorded.
  - **The revert:** with its hash check.
  - **On the timeline:** the base's step marked, with the update's evaluation-set accuracy beside the run's curve.
- **Leave-a-batch-out's records** show each group's measures beside the unaltered run's, and the descent where there is one.
- **Badges:**
  - The ledger, the lens diff and leave-a-batch-out each get a badge of their results from G8.1 to G8.6's reports (D38).
  - The Phase 8 badges file carries every phase's badges, as G7.5's did, with D69's correction to the crystallize-this badge.

## Gates

Each gate runs on the Mac, prints progress while it works, and writes one schema-2 report under `reports/phase8/`.

| Gate | Measures | Pass | On failure |
| --- | --- | --- | --- |
| G8.1 The ledger | updates run twice; reverts; request hashes; a correction | every bar met | Diagnose the ledger |
| G8.2 The regression gate | the no-op and the two planted harms | every bar met | Diagnose the anchors or the gate |
| G8.3 The lens diff | the no-op, the planted changes, the random change | every bar met; the random change recorded | Diagnose the diff |
| G8.4 Expert iteration | both runs from their bases, each evaluated and reverted | the ledger's bars met; the outcome recorded, not judged | Diagnose the update |
| G8.5 Test-time training | two-hop at step 5,000 and at the final checkpoint | the ledger's bars met; the outcome recorded, not judged | Diagnose the update |
| G8.6 Leave-a-batch-out | the replay's identities; the planted batch; two-hop's groups and their descent | identities bit for bit; the planted bars met; the study recorded | Diagnose the replay |
| G8.7 Records, views and badges | every ledger and replay record built twice; the ledger panel; badges from the reports; D69's corrections | byte-identical, no external URL, every subject has a badge, and the records shown are the ones G8.4 to G8.6 measured | Diagnose the build |

## Work packages

| # | Package | Files | Depends on |
| --- | --- | --- | --- |
| 1 | The ledger's entries, store and supersession (D63) | `ledger/records.py` (new package `ledger/`) | None |
| 2 | `run_until`'s `skip` and the replay (D68) | `train/loop.py` (the keyword only), `ledger/replay.py` | None |
| 3 | Verifiers, practice and evaluation sets, anchors and the regression gate (D64, D65) | `ledger/anchors.py` | 1 |
| 4 | Expert iteration and test-time training (D64) | `ledger/update.py` | 1, 3 |
| 5 | The lens diff, and swapping an update's components (D66, D67) | `ledger/diff.py`, `interventions/apply.py` (the swap source only) | 1, 3 |
| 6 | The command line | `ledger/cli.py` | 1 to 5 |
| 7 | The Phase 8 gates G8.1 to G8.6 and their report rules | `gates/phase8/`, `reports.py` | 1 to 6 |
| 8 | The ledger panel, the badges, D69's corrections, and G8.7 | `views/`, `viewer/`, `gates/phase8/` | 7 |

## Tests

Written with the stubs, delta by delta:

- **Delta 1 (D63, D68):** `test_entries_round_trip_and_hash`, `test_ledger_is_append_only`, `test_corrections_supersede`, `test_revert_restores_the_base`, `test_skip_default_leaves_training_unchanged`, `test_skip_passes_over_its_steps`, `test_replay_from_zero_matches_the_checkpoint`
- **Delta 2 (D64, D65):** `test_verifiers`, `test_practice_and_evaluation_are_disjoint`, `test_expert_iteration_keeps_only_verified_samples`, `test_expert_iteration_is_seeded`, `test_test_time_training_resets_every_window`, `test_anchors_per_run`, `test_regression_gate_labels`, `test_anchor_not_held_at_base_never_fails`
- **Delta 3 (D66, D67):** `test_output_diff`, `test_component_shares`, `test_no_op_diff_is_empty`, `test_swap_from_an_update`, `test_feature_diff_reads_base_dictionaries`
- **Delta 4 (the command line and the gates):** `test_the_command_line`, `test_the_command_line_refuses`, `test_settings_and_bars_are_fixed`, `test_planted_harms`, `test_planted_component`, `test_planted_batch`, `test_group_descent`, `test_phase8_gate_ids`, `test_phase8_status_rules`
- **Delta 5 (panel and badges):** `test_ledger_payloads`, `test_ledger_badges_cite_the_reports`, `test_ledger_badges_refuse_bad_reports`, `test_d69_corrections`, `test_g87_status_rules`

## Out of scope

- **Open-ended self-improvement or autonomous loops** (the charter's non-goal). An update is one request, of a fixed number of steps.
- **Automatic promotion:** the ledger never promotes, and promotion is a D-entry.
- **Updates built on updates:** every base is one of the run's own checkpoints.
- **The reference run:** it has no verifier (D44).
- **The J-lens in the lens diff:** its fit costs about 160 s per layer and state (D17).
- **Gated names and edges:** G6.2 and G6.3 are recorded through the base's dictionaries, not rerun.
- **Influence estimates:** leave-a-batch-out is exact replay, not an estimate of it (the charter's principle). Every single step of 5,000 to 6,000 is left out only if the groups lead there.
- **Dictionaries per checkpoint or per update** (D44).
- **Explaining two-hop's earlier route:** leave-a-batch-out asks what taught the composing route. What the earlier route computes stays a study of its own (notebook, H6).
- **Two-hop over memorized facts** (D32), **Tracr** and the architecture dial (C12).

## Settled while drafting

apolloh0 chose each of these on 2026-12-10:

- **Tasks:** modular addition and two-hop, from checkpoints with room to improve. Induction is an anchor only, and the reference run is out.
- **Both kinds of update, expert iteration first.** Test-time training is on two-hop only, and expected to be null.
- **A fresh optimizer** for expert iteration, declared in the request.
- **Anchors:** the runs' judged results that can be measured at one state, plus drift. Names and edges are recorded.
- **The lens diff:** output, components and features, each with a meter. Lens rows are recorded beside them, and an update's states can be swapped with its base (D67).
- **Leave-a-batch-out in this phase:** the planted test first, then two-hop's 5,000 to 6,000 by groups of 100. "Leaving out" skips the update.
- **Tracr and the dial leave v1** (C12).
- **Bars wait for feasibility:** this spec is written first, with every bar marked, and the feasibility round fills them in before any delta.
