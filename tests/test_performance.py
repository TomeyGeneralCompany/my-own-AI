"""Correctness, checkpoint-compatibility, and speed-path tests."""
from argparse import Namespace
import json
import torch
import pytest

from ancestor.checkpoints import save_checkpoint
from ancestor.cloud_training import LessonCache, make_lesson, run, source_records
from ancestor.corpus import Corpus
from ancestor.diagnostics import examine
from ancestor.governance import Constitution
from ancestor.model import AncestorModel, ModelConfig
from ancestor.tokenizer import ByteBPE
from ancestor.training import TrainConfig, Trainer


def _naive_encode(tok: ByteBPE, text: str) -> list[int]:
    seq = list(text.encode("utf-8"))
    for new_id, pair in enumerate(tok.merges, start=256):
        seq = tok._replace(seq, pair, new_id)
    return seq


def _naive_train(texts: list[str], target_base_vocab_size: int, min_pair_frequency: int = 2) -> ByteBPE:
    from collections import Counter
    sequences = [list(t.encode("utf-8")) for t in texts]
    merges = []
    while 256 + len(merges) < target_base_vocab_size:
        counts = Counter()
        for seq in sequences:
            counts.update(zip(seq, seq[1:]))
        eligible = [(pair, n) for pair, n in counts.items() if n >= min_pair_frequency]
        if not eligible:
            break
        pair = min(eligible, key=lambda entry: (-entry[1], entry[0]))[0]
        new_id = 256 + len(merges)
        sequences = [ByteBPE._replace(seq, pair, new_id) for seq in sequences]
        merges.append(pair)
    return ByteBPE(merges)


def test_fast_bpe_train_and_encode_match_naive_exactly():
    texts = [
        "aaaaabbbbbccccc Identity is a unity of self and other. § 42 — κόσμος",
        "aaaaabbbbbccccc Specialization increases mutual dependence. 'œ' α≤β",
        "aaaaabbbbbccccc Identity is a unity of self and other. § 42 — κόσμος",
    ]
    fast = ByteBPE.train(texts, target_base_vocab_size=310)
    naive = _naive_train(texts, target_base_vocab_size=310)
    assert fast.merges == naive.merges
    assert fast.digest() == naive.digest()
    for sample in texts + ["aaaaaa", "a", "", "<|AXIOM|> repeated aaaaaa test"]:
        assert fast.encode(sample) == _naive_encode(fast, sample)
        assert fast.decode(fast.encode(sample)) == sample


def test_decode_errors_replace_handles_invalid_utf8_bytes():
    tok = ByteBPE([])
    bad = [0x61, 0xFF, 0xFE, 0x62]
    with pytest.raises(UnicodeDecodeError):
        tok.decode(bad)
    decoded = tok.decode(bad, errors="replace")
    assert decoded.startswith("a") and decoded.endswith("b") and "\ufffd" in decoded


def test_kv_cache_matches_full_forward_logits():
    torch.manual_seed(7)
    model = AncestorModel(ModelConfig(vocab_size=266, context_length=32,
                                      width=24, layers=2, heads=4, ffn_width=48)).eval()
    ids = torch.tensor([[10, 20, 30, 40, 50, 60, 70]], dtype=torch.long)
    with torch.inference_mode():
        full_logits = model(ids)
        prefill_logits, kv = model.forward_with_cache(ids[:, :4], past_kv=None)
        assert torch.allclose(prefill_logits, full_logits[:, :4], atol=1e-5)
        for pos in range(4, ids.size(1)):
            step_logits, kv = model.forward_with_cache(ids[:, pos:pos + 1], past_kv=kv, last_only=True)
            assert torch.allclose(step_logits[:, -1], full_logits[:, pos], atol=1e-5)


def test_lesson_cache_matches_make_lesson_exactly(tmp_path):
    source = tmp_path / "book.txt"
    source.write_text(
        "1. First passage establishes the premise in plain English.\n"
        "2. Second passage develops the consequence with terminology — κόσμος.\n"
        "3. " + ("Long repeated clause for segmentation testing. " * 25),
        encoding="utf-8",
    )
    corpus = Corpus(tmp_path / "corpus")
    corpus.ingest_text(source, "BOOK", "Owner work")
    records = source_records(corpus)
    tok = ByteBPE.train([r.exact_text for r in records], target_base_vocab_size=290)
    const = Constitution(("Identity is a unity of self and other.",))
    cache = LessonCache(tok, const, 256)
    for i, rec in enumerate(records):
        prev = records[i - 1] if i > 0 else None
        for cycle in (0, 1, 2):
            slow_batch, slow_count, slow_idx = make_lesson(tok, const, rec, prev, 256, cycle)
            fast_batch, fast_count, fast_idx = cache.make_lesson(rec, prev, cycle)
            assert (fast_count, fast_idx) == (slow_count, slow_idx)
            for t_fast, t_slow in zip(fast_batch, slow_batch):
                assert torch.equal(t_fast, t_slow)


def test_batched_cloud_training_resumes_legacy_checkpoint_and_captures_midrun_best(tmp_path, monkeypatch):
    import ancestor.cloud_training as cloud
    source = tmp_path / "book.txt"
    source.write_text(
        "\n".join(f"{i}. Passage number {i} establishes premise {i} cleanly." for i in range(1, 13)),
        encoding="utf-8",
    )
    data = tmp_path / "corpus"
    Corpus(data).ingest_text(source, "BOOK", "Owner work")
    tok = tmp_path / "tokens.json"
    ByteBPE([]).save(tok)
    governance = tmp_path / "axioms.json"
    Constitution(("Identity is a unity of self and other.",)).save_initial(governance)
    heldout = tmp_path / "heldout.txt"
    heldout.write_text("Independent English validation passage.", encoding="utf-8")
    out = tmp_path / "out"

    # Run 1: legacy single-lesson checkpoint (microbatch=1, accumulation=1).
    base_args = dict(
        data=str(data), tokenizer=str(tok), governance=str(governance),
        heldout=str(heldout), output=str(out), block=1024,
        width=24, layers=1, heads=4, ffn=48, max_minutes=1, seed=5,
    )
    first = run(Namespace(**base_args, updates=2, resume=None))
    assert first["completed_updates"] == 2

    # Run 2: resume legacy checkpoint into batched + mid-run eval mode;
    # simulate a mid-run improvement at update 6 followed by regression at update 10.
    scores = {
        2: 3.0,   # resume latest/best
        6: 1.5,   # mid-run best!
        10: 4.0,  # end-of-run regression
    }
    monkeypatch.setattr(
        cloud,
        "heldout_validation",
        lambda trainer, *rest: scores.get(trainer.completed_updates, 2.5),
    )
    second = run(Namespace(
        **base_args,
        updates=8,
        resume=str(out / "latest.pt"),
        batch_size=2,
        accumulation=2,
        eval_every=4,
        device="cpu",
        precision="fp32",
        threads=1,
    ))
    assert second["completed_updates"] == 10
    assert second["best_improved_this_run"] is True
    assert second["midrun_best_captured"] is True
    assert second["best_heldout_loss"] == 1.5
    assert second["heldout_loss"] == 4.0
    best_meta = json.loads((out / "best.json").read_text(encoding="utf-8"))
    assert best_meta["completed_updates"] == 6


def test_diagnostics_never_crashes_on_invalid_utf8_generation(tmp_path):
    tok = ByteBPE([])
    const = Constitution(("Identity is a unity of self and other.",))
    model = AncestorModel(ModelConfig(vocab_size=tok.vocab_size, context_length=256,
                                      width=24, layers=1, heads=4, ffn_width=48))
    # Force model output bias via embedding weights so argmax picks invalid UTF-8 byte 0xFF.
    with torch.no_grad():
        model.token.weight.zero_()
        model.token.weight[0xFF].fill_(5.0)
        model.norm.bias.fill_(1.0)
    trainer = Trainer(model, TrainConfig(block_size=256))
    cp = save_checkpoint(
        tmp_path, trainer,
        tokenizer_hash=tok.digest(), constitution=const,
        corpus_manifest_hash="h", stage="S", objective_id="O",
    )
    result = examine(cp, tok, const, device="cpu")
    assert len(result["rows"]) == 10
    assert all(isinstance(row["answer"], str) for row in result["rows"])
