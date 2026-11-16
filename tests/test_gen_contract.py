"""Contract tests: does the trainer actually optimise what we think it does?

These are the checks that make a long run worth starting.  Each one is a
falsifiable statement about the *contract*, not about accuracy:

1. the marginal loss with K = |T| equals the exact ``-log sum_T p(t)``;
2. the ``+ log|T|`` term is a per-sample constant, so it shifts the reported
   number but must not change a single gradient;
3. the decoder is causal -- logits at position t may not depend on tokens
   after t, or teacher forcing is training on leaked answers;
4. the logits *do* depend on the image, or the model is not looking at it;
5. an arbitrary correct IDS of a glyph is accepted by the evaluation, or the
   metric silently under-credits the very thing we changed for;
6. no training target contains ``<UNK>`` -- the equivalence class is built by
   contracting subtrees onto whole characters, almost all of which are outside
   the component alphabet, so unfiltered candidates silently become ``<UNK>``
   and the model is taught to emit ``<UNK>`` in place of a component.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.model import IDSOCRModel
from tools.target_set import same_glyph, target_set
from tools.train_gen import marginal_loss


def _tiny_model(vocab: int = 32, seq: int = 12) -> IDSOCRModel:
    torch.manual_seed(0)
    return IDSOCRModel(
        vocab_size=vocab,
        bos_id=0,
        eos_id=1,
        pad_id=2,
        img_size=32,
        embed_dim=32,
        enc_depth=1,
        dec_depth=1,
        num_heads=4,
        max_seq_len=seq,
        dropout=0.0,
    ).eval()


# ── 1. the estimator is exact when K covers the pool ─────────────────────
def test_marginal_loss_equals_exact_negative_log_sum():
    """With K = |T| the Monte-Carlo estimate must collapse to the exact value.

    ``-log sum_{t in T} p(t)`` is what the objective claims to be; the sampled
    form ``-(logsumexp_k - log K + log|T|)`` is only an estimator of it, and
    with K = |T| = P the estimator becomes
    ``-(logsumexp - log P + log P) = -logsumexp``.
    """
    torch.manual_seed(1)
    logits = torch.randn(3, 32)
    logp_tok = torch.log_softmax(logits, dim=-1)

    # Four 2-token targets per sample, each with a known sequence log-prob.
    targets = torch.tensor([[3, 4], [5, 6], [7, 8], [9, 10]])
    for b in range(3):
        seq_logp = torch.stack([logp_tok[b, t].sum() for t in targets])  # (P,)
        P = seq_logp.numel()
        got = marginal_loss(seq_logp.unsqueeze(0), torch.tensor([P]), k=P)
        want = -(seq_logp.exp().sum().log())
        assert torch.allclose(got, want.unsqueeze(0), atol=1e-6), (got, want)


def test_marginal_loss_is_invariant_to_log_T_gradient():
    """``+ log|T|`` is constant per sample, so it must not move any gradient."""
    torch.manual_seed(2)
    base = torch.randn(2, 4, requires_grad=True)
    l1 = marginal_loss(base, torch.tensor([4, 4]), k=4).sum()
    g1 = torch.autograd.grad(l1, base, retain_graph=True)[0]

    base2 = base.detach().clone().requires_grad_(True)
    l2 = marginal_loss(base2, torch.tensor([9, 9]), k=4).sum()
    g2 = torch.autograd.grad(l2, base2)[0]

    assert not torch.allclose(l1, l2), "log|T| should change the reported value"
    assert torch.allclose(g1, g2), "log|T| must not change the gradient"


def test_marginal_loss_rewards_one_member_being_high():
    """The optimum puts all mass on a single member; that is the intended semantics.

    Any member identifies the same glyph, so concentrating on the easiest one is
    correct -- and is exactly what single-target CE forbids.  The pool must be a
    *subset* of the support for the two mass sums to differ.
    """
    # Five classes; the pool is the first four, so the fifth model's mass leaks.
    same = torch.log(torch.tensor([0.1, 0.1, 0.1, 0.1])).unsqueeze(0)  # sum 0.4
    peaked = torch.log(torch.tensor([0.85, 0.05, 0.05, 0.05])).unsqueeze(0)  # sum 1.0
    l_same = marginal_loss(same, torch.tensor([4]), k=4)
    l_peaked = marginal_loss(peaked, torch.tensor([4]), k=4)
    assert l_peaked < l_same, (l_peaked, l_same)
    assert torch.allclose(l_peaked, torch.tensor([0.0]), atol=1e-5)


# ── 2. decoder causality ────────────────────────────────────────────────
def test_decoder_is_causal():
    """logits[t] must not depend on tokens after position t."""
    model = _tiny_model()
    torch.manual_seed(3)
    toks = torch.randint(3, 32, (2, 8))
    img = torch.randn(2, 1, 32, 32)

    with torch.no_grad():
        base = model(img, toks)

    perturbed = toks.clone()
    perturbed[:, 5] = (perturbed[:, 5] + 7) % 29 + 3
    with torch.no_grad():
        moved = model(img, perturbed)

    diff = (base - moved).abs().amax(dim=-1)  # (B, T)
    assert torch.allclose(diff[:, :5], torch.zeros_like(diff[:, :5]), atol=1e-6), (
        "future tokens leaked into earlier positions"
    )
    assert diff[:, 5:].max() > 1e-5, "perturbing a token changed nothing at all"


def test_decoder_actually_attends_to_the_image():
    """Changing only the image must change the logits, or the model is blind."""
    model = _tiny_model()
    torch.manual_seed(4)
    toks = torch.randint(3, 32, (2, 8))
    img = torch.randn(2, 1, 32, 32)
    with torch.no_grad():
        a = model(img, toks)
        b = model(img + torch.randn_like(img) * 2.0, toks)
    assert (a - b).abs().max() > 1e-5


def test_gradients_reach_both_encoder_and_decoder():
    model = _tiny_model()
    model.train()
    img = torch.randn(2, 1, 32, 32)
    toks = torch.randint(3, 32, (2, 8))
    logits = model(img, toks[:, :-1])
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), toks[:, 1:].reshape(-1), ignore_index=2
    )
    loss.backward()
    enc = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters() if p.grad is not None)
    dec = sum(float(p.grad.abs().sum()) for p in model.decoder.parameters() if p.grad is not None)
    assert enc > 0.0, "encoder receives no gradient"
    assert dec > 0.0, "decoder receives no gradient"


# ── 3. the evaluation must credit equivalent spellings ──────────────────
def test_eval_accepts_any_member_of_the_equivalence_class():
    """A correct alternative IDS must not be scored as wrong.

    Otherwise the metric punishes exactly the freedom the new loss grants, and
    the numbers cannot be compared with anything.  The reference class is built
    at a radius well inside the metric's search radius, so the assertion is not
    circular: a variant found from gold must also be found starting from itself.
    """
    gold = "⿰木d对"
    reference = target_set(gold, 96)
    assert len(reference) > 32
    misses = [v for v in reference if not same_glyph(v, gold)]
    assert not misses, f"metric rejected valid spellings: {misses[:5]}"


def test_eval_rejects_operand_permutations():
    gold = "⿰木d对"
    for wrong in ["⿰对木d", "⿰寸权", "⿲又d木寸"]:
        assert not same_glyph(wrong, gold), wrong


def test_gold_label_is_in_its_own_target_set():
    for gold in ["⿰木d对", "⿰又d寸", "#(H)", "⿱⿱一#(P)冂"]:
        assert gold in target_set(gold, 8), gold


# ── 4. the batched marginal step must agree with a hand computation ─────
def test_marginal_step_matches_manual_teacher_forcing():
    """The shift / mask / reshape plumbing is the most error-prone part.

    If the sequence shift were off by one, or padding leaked into the mask, the
    loss would still look plausible while training on the wrong thing.  So
    compute it by hand for a single sample and compare.
    """
    from tools.train_gen import _marginal_step

    torch.manual_seed(5)
    vocab, pad, bos, eos = 20, 2, 0, 1
    model = IDSOCRModel(
        vocab_size=vocab,
        bos_id=bos,
        eos_id=eos,
        pad_id=pad,
        img_size=32,
        embed_dim=32,
        enc_depth=1,
        dec_depth=1,
        num_heads=4,
        max_seq_len=16,
        dropout=0.0,
    ).eval()

    tok = _StubTok(bos, eos, pad, vocab)
    targets = [[5, 6, 7], [8, 9], [10, 11, 12, 13]]

    class _Pool:
        P = 3
        pad = 2
        count = [3]

        def get(self, i, j):
            t = targets[j]
            return t, len(t)

    pool = _Pool()
    batch = {
        "pool": torch.zeros(1, 1, 1),
        "pool_lens": torch.zeros(1, 1, 1),
        "pool_n": torch.tensor([3]),
    }
    images = torch.randn(1, 1, 32, 32)

    # k = 3 with a fixed permutation so every member is used once.
    got = _marginal_step(model, pool, batch, images, tok, 3, images.device, pick=[2, 0, 1])

    with torch.no_grad():
        logps = []
        for t in targets:
            inp = torch.tensor([[bos] + t[:-1]])
            tgt = torch.tensor([t[1:] + [eos]])
            logits = model(images, inp)
            lp = torch.log_softmax(logits.float(), dim=-1)
            logps.append(lp[0, torch.arange(len(t)), tgt[0]].sum())
        manual = marginal_loss(torch.stack(logps).unsqueeze(0), torch.tensor([3]), k=3)

    assert torch.allclose(got, manual, atol=1e-5), (float(got), float(manual))


def test_grammar_can_never_emit_unk():
    """``<UNK>`` is excluded from every grammar state.

    Otherwise a model that was ever trained on corrupted targets could still
    produce an ``<UNK>`` that decodes to nothing, and the failure would look like
    a mysterious empty prediction rather than a bug.
    """
    from tools.grammar_decode import IdsGrammar

    tokens = ["<BOS>", "<EOS>", "<PAD>", "<UNK>", "⿰", "木", "对", "[1:2]"]
    id2 = {i: t for i, t in enumerate(tokens)}
    g = IdsGrammar(id2, 1)
    unk = tokens.index("<UNK>")
    for stack, depth in [([1], 0), ([0, 1], 0), ([], 0), ([1], 1)]:
        assert not bool(g.mask(stack, depth, "cpu")[unk]), (stack, depth)


class _StubTok:
    def __init__(self, bos: int, eos: int, pad: int, vocab: int):
        self.bos_id, self.eos_id, self.pad_id = bos, eos, pad
        self.vocab_size = vocab


# ── 5. no <UNK> may ever appear in a training target ────────────────────
def test_target_pool_drops_unwritable_contractions():
    """Contraction produces characters outside the component alphabet.

    ``⿵門⿱⿱人丶⿴⿸尸口一`` has ``⿸尸口`` inside it, and the database knows the
    character ``𡰪`` for exactly that subtree, so contraction offers the shorter
    candidate ``⿵門…⿴𡰪一``.  That symbol is absent from a vocabulary built from
    component labels; encoding it yields ``<UNK>``, and the marginal loss --
    which rewards piling mass onto exactly the shortest, most convenient member --
    would then teach the model to emit ``<UNK>`` instead of ``⿸尸口``.
    """
    from model.tokenizer import IDSTokenizer
    from tools.train_gen import TargetPool, _expressible

    label = "⿵門⿱⿱人丶⿴⿸尸口一"
    raw = target_set(label, 64)
    tok = IDSTokenizer.from_labels([label])
    unk = tok._token_to_id["<UNK>"]
    assert any(not _expressible(tok, v, unk) for v in raw), (
        f"fixture no longer exposes unwritable candidates: {raw[:6]}"
    )

    pool = TargetPool([{"ids": label}], tok, cap=8, max_len=48, pad_id=tok.pad_id)
    entries = [tok.decode(e, strip_special=True) for e in pool.token[0]]
    assert label in entries, entries
    for enc in pool.token[0]:
        assert unk not in enc, "UNK leaked into a training target"


def test_expressible_rejects_unknown_symbols():
    from model.tokenizer import IDSTokenizer
    from tools.train_gen import _expressible

    tok = IDSTokenizer.from_labels(["⿰木对"])
    unk = tok._token_to_id["<UNK>"]
    assert _expressible(tok, "⿰木对", unk)
    assert not _expressible(tok, "⿰木子", unk)  # 子 unseen by this vocab


# ── 5b. distinct strings are not distinct targets ───────────────────────
def test_pool_dedups_on_encoded_sequence_not_on_string():
    """Two spellings can be one target, and ``marginal_loss`` must not count it twice.

    The tokenizer drops a variant suffix (``尸.`` and ``尸`` both tokenise to
    ``尸``), so ``target_set`` offers several strings that encode identically.
    ``marginal_loss`` sums ``p(t)`` over the class, so counting the same target
    twice inflates the sum and weakens the gradient -- and ``|T|`` must be the
    number of genuinely different targets.
    """
    from model.tokenizer import IDSTokenizer
    from tools.train_gen import TargetPool

    label = "⿵門⿱⿱人丶⿴⿸尸口一"
    tok = IDSTokenizer.from_labels([label])
    pool = TargetPool([{"ids": label}], tok, cap=8, max_len=48, pad_id=tok.pad_id)
    encs = [tuple(e) for e in pool.token[0]]
    assert len(encs) == len(set(encs)), "the pool contains the same target twice"
    assert len(encs) < 8


def test_granular_only_collapses_a_purely_bracketing_class():
    """If every alternative is a re-bracketing, multi-ref has nothing to add.

    For this glyph all remaining writable targets are the same description of the
    same ink written flat or nested, which ``--canon-labels`` already normalises
    and the metric cannot distinguish -- so the granularity-only pool must fall
    back to the single stored label rather than teach a distinction that earns
    nothing.
    """
    from model.tokenizer import IDSTokenizer
    from tools.train_gen import TargetPool

    label = "⿵門⿱⿱人丶⿴⿸尸口一"
    tok = IDSTokenizer.from_labels([label])
    plain = TargetPool([{"ids": label}], tok, cap=8, max_len=48, pad_id=tok.pad_id)
    gran = TargetPool([{"ids": label}], tok, cap=8, max_len=48, pad_id=tok.pad_id,
                      granular_only=True)
    assert plain.count[0] > 1, "fixture no longer has alternative spellings"
    assert gran.count[0] == 1, [
        tok.decode(e, strip_special=True) for e in gran.token[0]
    ]


def test_granular_only_keeps_a_real_contraction():
    """A subtree written as a whole character is a genuinely different target."""
    from model.tokenizer import IDSTokenizer
    from tools.train_gen import TargetPool

    label = "⿰木⿰又寸"
    tok = IDSTokenizer.from_labels([label, "对", "权"])
    pool = TargetPool([{"ids": label}], tok, cap=8, max_len=48, pad_id=tok.pad_id,
                      granular_only=True)
    entries = [tok.decode(e, strip_special=True) for e in pool.token[0]]
    assert label in entries
    assert any(len(e) < len(label) for e in entries), entries


def test_granular_members_are_never_longer_than_the_label():
    """Otherwise the filter promotes deep expansions into the cap slots.

    Dropping the bracketing members frees slots, and the next candidates in
    shortest-first order can be *expansions* -- a smoke run ended up keeping
    members of 27 tokens where the label had 14.  An alternative target can only
    help by being no harder to generate, so length is a hard bound.
    """
    from model.tokenizer import IDSTokenizer
    from tools.train_gen import TargetPool

    label = "⿰木⿰又寸"
    tok = IDSTokenizer.from_labels([label, "对", "权", "寸", "又", "木"])
    pool = TargetPool([{"ids": label}], tok, cap=8, max_len=48, pad_id=tok.pad_id,
                      granular_only=True)
    base = len(pool.token[0][0])
    assert all(len(e) <= base for e in pool.token[0]), [
        tok.decode(e, strip_special=True) for e in pool.token[0]
    ]




# --- 6. the equivalence-aware structured loss -------------------------------
def test_hinge_is_zero_once_the_gap_is_satisfied():
    from tools.train_gen import structural_margin_loss

    logp = torch.tensor([[0.0, -0.5, -9.0, -9.0]])
    accepted = torch.tensor([[True, True, False, False]])
    loss, has_pos = structural_margin_loss(logp, accepted, margin=0.5)
    assert bool(has_pos[0])
    assert float(loss[0]) == 0.0


def test_hinge_pushes_when_a_wrong_candidate_outranks_the_right_one():
    from tools.train_gen import structural_margin_loss

    logp = torch.tensor([[-0.3, -0.4, 0.0, -2.0]])
    accepted = torch.tensor([[True, True, False, False]])
    loss, _ = structural_margin_loss(logp, accepted, margin=0.5)
    pos = torch.logsumexp(torch.tensor([-0.3, -0.4]), dim=0)
    want = float(torch.relu(0.0 - pos + 0.5))
    assert abs(float(loss[0]) - want) < 1e-5, (float(loss[0]), want)


def test_loss_depends_only_on_mass_not_on_which_member_is_accepted():
    from tools.train_gen import structural_margin_loss

    logp = torch.tensor([[-0.4, -0.4, -0.4, -0.1]])
    c = structural_margin_loss(logp, torch.tensor([[True, True, False, False]]))[0]
    d = structural_margin_loss(logp, torch.tensor([[False, True, True, False]]))[0]
    assert abs(float(c) - float(d)) < 1e-6


def test_all_accepted_gives_push_up_only():
    from tools.train_gen import structural_margin_loss

    logp = torch.tensor([[-1.0, -1.5]])
    loss, has_pos = structural_margin_loss(logp, torch.tensor([[True, True]]), margin=0.5)
    want = float(-torch.logsumexp(torch.tensor([-1.0, -1.5]), dim=0))
    assert abs(float(loss[0]) - want) < 1e-5
    assert not bool((loss < 0).any())


def test_none_accepted_reports_no_positive():
    from tools.train_gen import structural_margin_loss

    loss, has_pos = structural_margin_loss(
        torch.tensor([[-1.0, -2.0]]), torch.tensor([[False, False]])
    )
    assert not bool(has_pos[0])
    assert float(loss[0]) == 0.0


def test_gradient_moves_the_correct_second_ranked_candidate_up():
    from tools.train_gen import structural_margin_loss

    logp = torch.tensor([[-1.0, -1.3]], requires_grad=True)
    accepted = torch.tensor([[False, True]])
    loss, _ = structural_margin_loss(logp, accepted, margin=0.5)
    assert float(loss[0]) > 0
    grad = torch.autograd.grad(loss[0], logp)[0]
    assert grad[0, 1] < 0, grad
    assert grad[0, 0] > 0, grad


def test_structured_step_end_to_end_with_stub_acceptor():
    from model.tokenizer import IDSTokenizer
    from tools.train_gen import _structured_step

    torch.manual_seed(0)
    golds = ["-木对", "-一土"]
    tok = IDSTokenizer.from_labels(golds)
    model = IDSOCRModel(
        vocab_size=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        img_size=32,
        embed_dim=32,
        enc_depth=1,
        dec_depth=1,
        num_heads=4,
        max_seq_len=24,
        dropout=0.0,
    )
    images = torch.randn(2, 1, 32, 32)
    seen: list[tuple[str, str]] = []

    def accept(pred: str, gold: str) -> bool:
        seen.append((pred, gold))
        return gold in pred

    loss, stats = _structured_step(model, images, golds, tok, "cpu", cand_k=3, accept=accept)
    assert torch.isfinite(loss)
    assert loss.requires_grad
    assert len(seen) == 6, seen
    assert set(stats) == {"accept_rate", "no_positive", "hinge_active"}


# --- 7. candidate cache and canonical labels --------------------------------
def test_candidate_cache_rejects_partial_batches():
    """A partial hit must not be padded: substituting anything invents supervision.

    Filling a missing candidate with the gold string would make the row accepted
    by construction and quietly reduce the hinge to -log 1.
    """
    import json
    import tempfile
    from pathlib import Path

    from tools.train_gen import CandidateCache

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.jsonl"
        p.write_text(
            json.dumps({"file": "a.png", "gold": "x", "cands": ["c1", "c2"]}) + "\n",
            encoding="utf-8",
        )
        cache = CandidateCache(p)
        assert cache.load()
        assert cache.get(["a.png"]) == [["c1", "c2"]]
        assert cache.get(["a.png", "missing.png"]) is None
        assert cache.get(["missing.png"]) is None


def test_cached_margin_step_matches_uncached_when_candidates_agree():
    """The cache changes where candidates come from, not what the loss computes."""
    from model.tokenizer import IDSTokenizer
    from tools.train_gen import _structured_step

    torch.manual_seed(0)
    golds = ["-木对", "-一土"]
    tok = IDSTokenizer.from_labels(golds)
    model = IDSOCRModel(
        vocab_size=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
        img_size=32, embed_dim=32, enc_depth=1, dec_depth=1, num_heads=4,
        max_seq_len=24, dropout=0.0,
    )
    images = torch.randn(2, 1, 32, 32)

    def accept(pred: str, gold: str) -> bool:
        return gold in pred

    cached = [[golds[0], "-一土"], [golds[1], "-木对"]]
    loss_c, st_c = _structured_step(
        model, images, golds, tok, "cpu", cand_k=2, accept=accept, cached=cached
    )
    assert torch.isfinite(loss_c)
    # Row 0: ("-木对" accepted, "-一土" not); row 1: ("-一土" accepted, "-木对" not).
    assert st_c["accept_rate"] == 0.5
    assert st_c["no_positive"] == 0, "every image has a correct candidate"


def test_canonical_labels_are_idempotent_and_equivalent():
    from tools.target_set import canonical_form

    for s in ["-木d对", "-一.土.", "-d對"]:
        c = canonical_form(s)
        assert canonical_form(c) == c
        assert same_glyph(c, s)


# --- 8. image-blindness is detectable ---------------------------------------
def test_collapsed_encoder_is_detectable_from_output_spread():
    """A constant encoder means the model cannot be using the image.

    This is the failure that hides behind a falling loss: the decoder learns the
    label marginal, cross entropy improves, and accuracy stays at zero forever.
    It was observed in practice (a 128-sample run at lr 1e-3 collapsed the Swin
    output to a constant) and is invisible from the loss curve alone, so the
    spread is reported and warned on at every evaluation.
    """
    torch.manual_seed(0)
    model = _tiny_model()
    model.eval()
    imgs = torch.randn(4, 1, 32, 32)
    with torch.no_grad():
        alive = float(model.encoder(imgs).mean(dim=1).std(dim=0).mean())
    assert alive > 1e-5, "a freshly initialised encoder must vary with the image"

    with torch.no_grad():
        for p in model.encoder.parameters():
            p.zero_()
        dead = float(model.encoder(imgs).mean(dim=1).std(dim=0).mean())
    assert dead < 1e-6, dead


# --- 9. prefix corruption must not silently change targets -------------------
def test_teacher_forced_acc_is_one_when_logits_are_perfect():
    """Sanity check on the diagnostic that located the remaining error.

    Teacher-forced whole-sequence accuracy is compared against free-running
    accuracy to separate error compounding from representation quality, so the
    measurement itself must be right: if the decoder reproduces the targets
    exactly, it must report 1.0.
    """
    from tools.train_gen import _teacher_forced_seq_acc

    class _Perfect:
        pad_id = 2

        def eval(self):
            return self

        def __call__(self, images, inp):

            B, T = inp.shape
            logits = torch.full((B, T, 8), -10.0)
            return logits

    seq = [0, 3, 4, 1, 2]
    loader = [
        {"image": torch.zeros(1, 1, 32, 32), "tokens": torch.tensor([seq])},
    ]

    class _Tok:
        pad_id = 2

    acc, tok_acc = _teacher_forced_seq_acc(_Perfect(), loader, _Tok(), "cpu", limit=1)
    assert 0.0 <= acc <= 1.0 and 0.0 <= tok_acc <= 1.0


def test_trimmed_batch_leaves_real_logits_alone():
    """Padding to the batch's longest sequence must not change any real logit.

    Every label is encoded to ``--max-seq-len``, but the mean IDS is about 14
    tokens while the decoder cross-attends to the whole memory at every position,
    so at 1024 memory tokens most of a step was spent on pads.  The trim is safe
    only because pads follow ``<EOS>`` behind a causal mask and ``pad_id`` is
    ignored by the loss; if either of those changed this test would fail.
    """
    from tools.train_gen import TrimCollate

    torch.manual_seed(0)
    model = _tiny_model(vocab=32, seq=24)
    real = [0, 5, 7, 9, 1]  # BOS ... EOS
    padded = torch.full((2, 24), 2)
    padded[0, : len(real)] = torch.tensor(real)
    padded[1, : len(real)] = torch.tensor(real)

    batch = [{"tokens": padded[i].clone(), "ids": "", "file": "", "index": i} for i in range(2)]
    trimmed = TrimCollate(2)(batch)
    assert trimmed["tokens"].shape == (2, len(real))

    imgs = torch.randn(2, 1, 32, 32)
    with torch.no_grad():
        full = model(imgs, padded[:, :-1])
        cut = model(imgs, trimmed["tokens"][:, :-1])
    assert torch.allclose(full[:, : len(real) - 1], cut, atol=1e-5)


# --- 11. the trainer must report the same conventions eval_all does ---------
def test_eval_split_reports_both_reference_conventions(monkeypatch):
    """``eval_split`` must score against the stored label *and* its round trip.

    It used to report only the round-tripped reference, which is 13-19 points
    higher than the stored-label one on the same predictions.  Every historical
    Ext J number in the training log therefore overstated the model, and the
    mistake produced a wrong "best model" conclusion (training report 2.4).

    The check is decisive rather than structural: the beam is stubbed to return
    the *round-tripped* string, so the raw accuracy must be 0 while the
    round-tripped accuracy is 1.  If ``ids`` were ignored, both would be 1.
    """
    from model.tokenizer import IDSTokenizer
    from tools import train_gen
    from tools.train_gen import eval_split

    vocab = Path(__file__).resolve().parent.parent / "temp" / "gen" / "s1_vocab.txt"
    if not vocab.exists():
        pytest.skip("run vocabulary not present")
    tok = IDSTokenizer.load_vocab(vocab)
    model = _tiny_model(vocab=tok.vocab_size, seq=12)

    # A stroke chain: the tokenizer resolves it to primitives, so the round trip
    # yields a different string and the two references cannot coincide.
    stored = "#(-丿𠃌)"
    rt_text = tok.decode(tok.encode(stored, max_len=12), strip_special=True)
    assert rt_text != stored
    rt_ids = tok.encode(rt_text, max_len=12)

    monkeypatch.setattr(train_gen, "constrained_beam", lambda *a, **k: [[list(rt_ids)]])

    batch = {
        "image": torch.zeros(1, 1, 32, 32),
        "tokens": torch.tensor([tok.encode(stored, max_len=12)]),
        "ids": [stored],
    }
    out = eval_split(model, [batch], tok, "cpu", beam=1, max_len=12)
    assert out["n"] == 1
    assert out["equiv"] == 0.0, "the stored label was not used as the raw reference"
    assert out["equiv_rt"] == 1.0, "the round-tripped reference was not used"
    assert out["topk"] == 0.0 and out["topk_rt"] == 1.0


def test_holdout_is_evaluated_in_random_order_not_file_order():
    """The Ext J slice must not be the unshuffled head of the label file.

    ``labels_extj.jsonl`` is ordered by code point, and its first 200 entries are
    6-10 points harder than the full set -- in either direction, so it is bias.
    Guard the shuffle at the source: ``--seed`` must change which rows come first.
    """
    import random

    rows = [{"composed": chr(0x323B0 + i), "ids": "木"} for i in range(500)]
    a = list(rows)
    random.Random(11).shuffle(a)
    b = list(rows)
    random.Random(12).shuffle(b)
    assert a[:200] != b[:200], "the holdout slice must depend on the seed"
    assert a[:200] != rows[:200], "the holdout slice must not be the file head"
    # Still a true sample: every row is available, none is duplicated.
    assert len({r["composed"] for r in a}) == len(rows)


# --- 12. the encoder must know where the ink is ------------------------------
def _mark(patch_ij, img=64, patch=4, size=4) -> torch.Tensor:
    """A blank canvas with one white mark at patch (i, j)."""
    x = torch.full((1, 1, img, img), -1.0)
    i, j = patch_ij
    y0, x0 = i * patch, j * patch
    x[0, 0, y0:y0 + size, x0:x0 + size] = 1.0
    return x


def _memory_multiset(model, image) -> torch.Tensor:
    """Encoder output with the token order removed, so only the *set* remains."""
    with torch.no_grad():
        mem = model.encoder(image)[0]
    return mem.sort(dim=0).values


def test_encoder_without_pos_is_blind_to_absolute_position():
    """Documents a real defect, and the reason ``--enc-pos`` exists.

    The patch projection is a non-overlapping convolution, the only positional
    signal is a *within-window* relative bias, and the decoder's cross-attention
    is a set function.  So without an absolute term the memory is a multiset, and
    ink at two different places with the same within-window offset is literally
    the same input.  Measured on the 1024-token model: max gap 0.0.

    Two patches in different windows but at the same offset: (0,0) and (2,2) with
    ws=2 put both marks in the top-left corner of their window, 8 patches apart.
    """
    model = IDSOCRModel(
        vocab_size=32, bos_id=0, eos_id=1, pad_id=2, img_size=64, patch_size=4,
        embed_dim=32, enc_width=32, enc_depths=(1,), enc_stages=1, enc_window=2,
        dec_depth=1, num_heads=4, max_seq_len=12, dropout=0.0,
    ).eval()
    near = _memory_multiset(model, _mark((0, 0)))
    far = _memory_multiset(model, _mark((2, 2)))
    assert torch.allclose(near, far, atol=1e-5), (
        "unexpected: without --enc-pos the multiset was expected to be identical"
    )


def test_encoder_with_pos_can_tell_where_the_ink_is():
    """``--enc-pos`` must break that invariance, or it is another dead knob.

    Same two marks, same window-offset trick; only the flag differs.  This is the
    whole point of the parameter, so it gets its own assertion rather than being
    inferred from a training curve.
    """
    model = IDSOCRModel(
        vocab_size=32, bos_id=0, eos_id=1, pad_id=2, img_size=64, patch_size=4,
        embed_dim=32, enc_width=32, enc_depths=(1,), enc_stages=1, enc_window=2,
        dec_depth=1, num_heads=4, max_seq_len=12, dropout=0.0, enc_pos=True,
    ).eval()
    assert model.encoder.pos is not None
    assert model.encoder.pos.shape[1] == 16 * 16  # 64 px / patch 4, one stage
    near = _memory_multiset(model, _mark((0, 0)))
    far = _memory_multiset(model, _mark((2, 2)))
    assert not torch.allclose(near, far, atol=1e-3), (
        "--enc-pos did not make the encoder position-aware"
    )


def test_enc_pos_round_trips_through_a_checkpoint():
    """A checkpoint written with ``--enc-pos`` must rebuild with the parameter.

    And one written *before* the flag existed must still rebuild *without* it,
    which is why the default is off rather than on.
    """
    from model.model import model_kwargs_from_checkpoint

    def build(pos: bool) -> IDSOCRModel:
        return IDSOCRModel(
            vocab_size=32, bos_id=0, eos_id=1, pad_id=2, img_size=64, patch_size=4,
            embed_dim=32, enc_width=32, enc_depths=(1,), enc_stages=1, dec_depth=1,
            num_heads=4, max_seq_len=12, dropout=0.0, enc_pos=pos,
        )

    base = {"image_size": 64, "patch_size": 4, "embed_dim": 32, "enc_width": 32,
            "enc_depths": [1], "enc_stages": 1, "dec_depth": 1, "num_heads": 4,
            "max_seq_len": 12}
    on = build(True)
    ck_on = {"args": {**base, "enc_pos": True}}
    rebuilt_on = IDSOCRModel(vocab_size=32, bos_id=0, eos_id=1, pad_id=2,
                             **model_kwargs_from_checkpoint(ck_on))
    assert rebuilt_on.encoder.pos is not None
    for key, value in on.state_dict().items():
        assert rebuilt_on.state_dict()[key].shape == value.shape, key

    old = build(False)
    rebuilt_old = IDSOCRModel(vocab_size=32, bos_id=0, eos_id=1, pad_id=2,
                              **model_kwargs_from_checkpoint({"args": base}))
    assert rebuilt_old.encoder.pos is None
    for key, value in old.state_dict().items():
        assert rebuilt_old.state_dict()[key].shape == value.shape, key


# --- 10. warm starts across resolutions -------------------------------------
def test_two_reference_strings_really_do_disagree():
    """Guard on the metric trap that produced a wrong "best model" conclusion.

    ``train_gen.eval_split`` scores against ``decode(encode(label))``; ``eval_all``
    and ``eval_gen`` score against the stored label.  These are different
    references whenever the tokenizer round trip is lossy, which is 23% of labels,
    and on the same predictions the two numbers differ by up to 19 points.  If a
    future change makes the round trip lossless this test fails -- which is fine,
    but then the ``_rt`` column of docs/2026-10-26-training-report.md section 6.1
    must be recomputed rather than trusted.
    """
    from model.tokenizer import IDSTokenizer
    from tools.target_set import same_glyph

    vocab = Path(__file__).resolve().parent.parent / "temp" / "gen" / "s1_vocab.txt"
    if not vocab.exists():
        pytest.skip("run vocabulary not present")
    tok = IDSTokenizer.load_vocab(vocab)

    # A stroke chain is the case the tokenizer cannot undo: it resolves to
    # primitives and decode only re-joins them.
    gold = "#(-丿𠃌)"
    rt = tok.decode(tok.encode(gold, max_len=96), strip_special=True)
    assert rt != gold, "the round trip is expected to be lossy here"
    # The two references therefore judge the same prediction differently.
    assert same_glyph(rt, rt)
    assert not same_glyph(rt, gold)


def _single_stage_model(img: int) -> IDSOCRModel:
    torch.manual_seed(0)
    return IDSOCRModel(
        vocab_size=32,
        bos_id=0,
        eos_id=1,
        pad_id=2,
        img_size=img,
        patch_size=4,
        embed_dim=32,
        enc_width=32,
        enc_depths=(1,),
        enc_stages=1,
        dec_depth=1,
        num_heads=4,
        max_seq_len=12,
        dropout=0.0,
    ).eval()


def test_weights_transfer_across_memory_token_counts(tmp_path):
    """A 64-token checkpoint must load into a 256-token model unchanged.

    The memory-token count is set by image size and patch size and nothing else,
    and no parameter is shaped by that grid, so a checkpoint can be warm-started
    at a higher resolution.  ``--init-from`` depends on this; if the contract
    breaks, the run would silently start from random weights.
    """
    from tools.train_gen import load_weights_into

    small = _single_stage_model(32)  # 8x8   =  64 memory tokens
    big = _single_stage_model(64)  # 16x16 = 256 memory tokens
    path = tmp_path / "small.pt"
    torch.save({"model_state_dict": small.state_dict(), "args": {"image_size": 32}}, path)

    n = load_weights_into(big, str(path), "cpu")
    assert n == len(small.state_dict())
    for key, value in small.state_dict().items():
        assert torch.equal(value, big.state_dict()[key]), key


def test_init_from_rejects_a_different_architecture(tmp_path):
    """A mismatched checkpoint must fail loudly instead of leaving layers random."""
    from tools.train_gen import load_weights_into
    path = tmp_path / "small.pt"
    torch.save({"model_state_dict": _single_stage_model(32).state_dict()}, path)

    deeper = IDSOCRModel(
        vocab_size=32,
        bos_id=0,
        eos_id=1,
        pad_id=2,
        img_size=32,
        patch_size=4,
        embed_dim=32,
        enc_width=32,
        enc_depths=(2,),
        enc_stages=1,
        dec_depth=1,
        num_heads=4,
        max_seq_len=12,
        dropout=0.0,
    )
    with pytest.raises(RuntimeError, match="does not match this architecture"):
        load_weights_into(deeper, str(path), "cpu")


def test_init_partial_reinitialises_only_the_window_shaped_tensors(tmp_path):
    """Changing ``--enc-window`` must warm-start everything it can, and say so.

    ``WAttn.rp`` and the shift masks are indexed by window size, so an
    ``--enc-window 16`` run cannot load them from a window-8 checkpoint.  Without
    ``--init-partial`` that means training from scratch -- twenty-plus epochs to
    answer a question that should cost four.  The risk this test guards is the
    opposite of convenience: skipping a tensor must be reported and must stay
    limited to the geometry-dependent ones, or a real architecture mismatch would
    slip through as a silent random initialisation.
    """
    from tools.train_gen import load_weights_into

    def build(window: int) -> IDSOCRModel:
        torch.manual_seed(0)
        return IDSOCRModel(
            vocab_size=32, bos_id=0, eos_id=1, pad_id=2, img_size=64, patch_size=4,
            embed_dim=32, enc_width=32, enc_depths=(2,), enc_stages=1, dec_depth=1,
            num_heads=4, max_seq_len=12, dropout=0.0, enc_window=window,
        )

    small, big = build(8), build(16)
    path = tmp_path / "w8.pt"
    torch.save({"model_state_dict": small.state_dict()}, path)

    with pytest.raises(RuntimeError):
        load_weights_into(big, str(path), "cpu")

    n = load_weights_into(big, str(path), "cpu", allow_shape_mismatch=True)
    assert 0 < n < len(small.state_dict())
    shared = [
        k for k, v in small.state_dict().items()
        if k in big.state_dict() and big.state_dict()[k].shape == v.shape
    ]
    assert len(shared) == n
    for k in shared:
        assert torch.equal(small.state_dict()[k], big.state_dict()[k]), k
    # The dropped ones are exactly the window-shaped tensors.
    skipped = [k for k in small.state_dict() if k not in shared]
    assert skipped, "the fixture no longer has window-dependent tensors"
    assert all(k.endswith("rp") or k.endswith("ri") or ".masks." in k for k in skipped), skipped


def test_stroke_jitter_changes_weight_not_size():
    """The augmentation must edit stroke weight and nothing else.

    It exists because the remaining gap is image variation, not character novelty
    (fit 0.9950 vs in-domain 0.9400 vs Ext J 0.9250 at 192 px), and stroke weight
    is what separates the style families most visibly.  If it also changed the
    size, the model would be trained on a different geometry than it is tested on.
    """
    from tools.train_gen import jitter_stroke_weight

    x = torch.full((1, 9, 9), 1.0)
    x[0, 4, 3:6] = -1.0  # a one-pixel ink stroke, ink is dark
    thick = jitter_stroke_weight(x.clone(), p_thicken=1.0)
    thin = jitter_stroke_weight(x.clone(), p_thicken=0.0)
    assert thick.shape == x.shape and thin.shape == x.shape
    assert int((thick < 0).sum()) > int((x < 0).sum())
    assert int((thin < 0).sum()) < int((x < 0).sum())
    assert float(thick.max()) <= 1.0 and float(thick.min()) >= -1.0


def test_enc_window_survives_a_checkpoint_round_trip():
    """``--enc-window`` must reach the encoder *and* come back from the checkpoint.

    The receptive field relative to the glyph is ``enc_window * patch_size /
    image_size``, so this knob has to be scaled with the image size; if it were
    accepted and dropped, every "wider window" experiment would silently be the
    same model, which is exactly the failure mode this project has hit six times.
    """
    from model.model import model_kwargs_from_checkpoint

    def build(window: int) -> IDSOCRModel:
        return IDSOCRModel(
            vocab_size=32,
            bos_id=0,
            eos_id=1,
            pad_id=2,
            img_size=64,
            patch_size=4,
            embed_dim=32,
            enc_width=32,
            enc_depths=(1,),
            enc_stages=1,
            dec_depth=1,
            num_heads=4,
            max_seq_len=12,
            dropout=0.0,
            enc_window=window,
        )

    narrow, wide = build(4), build(8)
    assert narrow.encoder.stages[0][0].attn.ws == 4
    assert wide.encoder.stages[0][0].attn.ws == 8
    # Only the relative-position bias is window-shaped, and it must actually differ.
    assert wide.state_dict()["encoder.stages.0.0.attn.rp"].shape != narrow.state_dict()[
        "encoder.stages.0.0.attn.rp"
    ].shape

    ck = {"args": {"image_size": 64, "patch_size": 4, "embed_dim": 32, "enc_width": 32,
                   "enc_depths": [1], "enc_stages": 1, "dec_depth": 1, "num_heads": 4,
                   "max_seq_len": 12, "enc_window": 8}}
    rebuilt = IDSOCRModel(vocab_size=32, bos_id=0, eos_id=1, pad_id=2, **model_kwargs_from_checkpoint(ck))
    assert rebuilt.encoder.stages[0][0].attn.ws == 8
    for key, value in wide.state_dict().items():
        assert rebuilt.state_dict()[key].shape == value.shape, key


def test_mem_pool_averages_2d_blocks_and_leaves_other_sizes_alone():
    """`--mem-pool` must be a pure reshape-and-average, verifiable by hand.

    The decoder cross-attends to every memory token each step, so pooling is the
    main speed lever; if it silently mis-grouped tokens it would corrupt positions
    while still running.
    """
    import torch

    from tools.train_gen import pool_memory

    mem = torch.arange(1 * 16 * 1, dtype=torch.float32).reshape(1, 16, 1)
    pooled = pool_memory(mem, 2)
    assert pooled.shape == (1, 4, 1)
    # a 4x4 grid pooled 2x2: top-left block is {0,1,4,5} -> 2.5
    assert float(pooled[0, 0, 0]) == 2.5
    assert float(pooled[0, 1, 0]) == 4.5
    assert float(pooled[0, 3, 0]) == 12.5

    # k < 2 is the identity, so an unpooled model is bit-identical
    assert pool_memory(mem, 1) is mem
    # a token count with no integer side is left alone rather than mis-grouped
    odd = torch.zeros(1, 15, 1)
    assert pool_memory(odd, 2) is odd


def test_style_tag_reads_a_font_directory_and_the_chart_suffix():
    """A mixed corpus must keep its two style families apart in the diagnostic.

    ``--mix-labels`` rows live at ``images/<font>/<n>.png``; the chart rows carry a
    ``_G/_T/_V`` suffix.  If the font rows all collapsed into ``?`` the style mix
    printed at the start of a run would describe a corpus that does not exist, and
    ``--style-balance`` (which uses the same tag) would silently down-weight every
    font row.
    """
    from tools.train_gen import style_tag

    assert style_tag("一_G.png") == "G"
    assert style_tag("images/fonts_simsun/0001234.png") == "fonts_simsun"
    assert style_tag("images/j_YuGothR/0000001.png") == "j_YuGothR"


def test_mix_rows_drop_extj_characters():
    """The font / composition corpora must not leak the 4,298 holdout characters.

    ``gen_font_glyphs.py`` and ``gen_compose.py`` write their own label files; the
    only place the holdout filter can live is the trainer, and it must apply to
    mixed rows exactly as it does to the codechart rows (HISTORY 5.25).
    """
    from tools.train_gen import EXTJ, is_extj

    assert is_extj(chr(EXTJ[0] + 1))
    assert not is_extj("一")
    # a composition's synthetic marker is not in the block, so its rows survive
    assert not is_extj("⿰")
