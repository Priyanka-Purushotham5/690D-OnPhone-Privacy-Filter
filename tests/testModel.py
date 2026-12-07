import torch

from pf.data.formLabels import tasks, LabelFormScreen
from pf.model.features import LayoutRows, ScreenEncodings, Targets, TypeAndMask
from pf.model.student import ItemEncoder, ScreenLayer, Student, CountParams
from pf.tokenize import EncodePair, EncodeSingle, LoadTokenizer
from pf.train.train import TrainConfig, Predict, Train


def TestTokenizeRules(tinyVocab):
    tok = LoadTokenizer(tinyVocab)
    e = EncodePair(tok, "EditText | Jordan Avery", "Full name | x | y")
    assert len(e.inputIds) == 64 and e.inputIds[0] == tok.cls_token_id
    n = sum(e.attentionMask)
    assert e.inputIds[n - 1] == tok.sep_token_id
    firstSep = e.inputIds.index(tok.sep_token_id)
    assert all(t == 0 for t in e.tokenTypeIds[:firstSep + 1])
    assert all(t == 1 for t in e.tokenTypeIds[firstSep + 1:n])
    s = EncodeSingle(tok, "task: update my shipping address", 32)
    assert sum(s.tokenTypeIds) == 0 and sum(s.attentionMask) <= 32


def TestFeatures(formScreen, tinyVocab):
    tok = LoadTokenizer(tinyVocab)
    s = LabelFormScreen(formScreen, list(tasks)[0])
    encs, idxs = ScreenEncodings(s, tok)
    assert len(encs) == len(idxs) + 2
    t, m = TypeAndMask(len(idxs))
    assert t[0] == 0 and t[1] == 1 and t[2] == 2 and m.sum() == len(idxs) + 2
    ts, tn, v = Targets(s, idxs)
    assert torch.allclose(ts[2:2 + len(idxs)].sum(-1), torch.ones(len(idxs)))
    assert LayoutRows(s, idxs).shape == (130, 5)


def TestParamCount():
    m = Student(ItemEncoder.Random(), ScreenLayer())
    n = CountParams(m)
    assert 20e6 < n < 30e6, n


def TestTrainingSmoke(formScreen, tinyVocab):
    tok = LoadTokenizer(tinyVocab)
    screens = [LabelFormScreen(formScreen, t) for t in tasks]
    cfg = TrainConfig(epochs=2, batchScreens=4, lrHead=1e-3, fp16=False)
    model = Train(screens, screens, tok, cfg, itemEncoder=ItemEncoder.Random(), device="cpu")
    preds = Predict(model, screens[:1], tok, "cpu")
    red, probs = preds[screens[0].screenId]
    pw = next(it.idx for it in formScreen.items if it.isPassword)
    assert pw in red and len(probs) == len(formScreen.items)
    cfg2 = TrainConfig(epochs=1, batchScreens=4, useTask=False, fp16=False)
    Train(screens[:2], [], tok, cfg2, itemEncoder=ItemEncoder.Random(), device="cpu")
    cfg3 = TrainConfig(epochs=1, batchScreens=4, useContext=False, fp16=False)
    Train(screens[:2], [], tok, cfg3, itemEncoder=ItemEncoder.Random(), device="cpu")


def TestTokenizerLoadsWholeVocab(tinyVocab):
    tok = LoadTokenizer(tinyVocab)
    words = [w for w in open(tinyVocab, encoding="utf-8").read().split("\n") if w]
    assert len(tok.get_vocab()) == len(set(words))
    real = [w for w in words if w.isalpha() and not w.startswith("[")]
    ids = tok.convert_tokens_to_ids(tok.tokenize(real[0]))
    assert ids and tok.unk_token_id not in ids


def TestFoldThresholdsMatchesTauRule():
    import torch
    from pf.model.student import ItemEncoder, ScreenLayer, Student
    from pf.train.train import FoldThresholds
    torch.manual_seed(0)
    m = Student(ItemEncoder.Random(), ScreenLayer()).eval()
    from pf.schema import schema
    positions, hiddenSize = schema["screen_positions"], schema["hidden_size"]
    vecs, lay = torch.randn(2, positions, hiddenSize), torch.rand(2, positions, 5)
    types, mask = torch.zeros(2, positions, dtype=torch.int32), torch.ones(2, positions, dtype=torch.int32)
    with torch.no_grad():
        sl, nl = m(vecs, lay, types, mask)
    ps, pn = 1 - torch.softmax(sl, -1)[..., 0], torch.sigmoid(nl).squeeze(-1)
    ts, tn = float(ps.median()), float(pn.median())
    before = (ps >= ts) & (pn < tn)
    FoldThresholds(m, ts, tn)
    with torch.no_grad():
        sl, nl = m(vecs, lay, types, mask)
    ps2, pn2 = 1 - torch.softmax(sl, -1)[..., 0], torch.sigmoid(nl).squeeze(-1)
    after = (ps2 >= 0.5) & (pn2 < 0.5)
    assert (before == after).float().mean() > 0.995


def TestSynthFormsLabels():
    from pf.data.synthForms import MakeFormScreen
    for seed in range(40):
        s = MakeFormScreen(seed)
        assert s.items and len(s.labels) == len(s.items)
        for it, l in zip(s.items, s.labels):
            if it.isPassword:
                assert l.sensitive
            if it.role in ("ImageButton", "ImageView"):
                assert not l.sensitive and not l.needed
