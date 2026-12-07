import random

from pf.data.formLabels import tasks, LabelFormScreen
from pf.data.serialize import ItemSegments, SerializeForTeacher, ShortRole
from pf.data.split import AssignSplit
from pf.data.synthPii import InjectPii, Phone, SlotType
from pf.schema import Screen, ReadJsonl, WriteJsonl


def TestCaptureParsing(formScreen):
    texts = [it.VisibleText() for it in formScreen.items]
    assert "Jordan Avery" in texts and "+1 202-555-0148" in texts
    assert formScreen.screenTitle == "Privacy Filter · Form Lab"
    pw = [it for it in formScreen.items if it.resourceId == "password"]
    assert pw and pw[0].isPassword
    assert texts.count("Test task") == 1


def TestSerializationIsStable(formScreen):
    s = SerializeForTeacher(formScreen)
    assert s.splitlines()[1].startswith("[APP] com.android.chrome [SCREEN]")
    phoneIdx = next(it.idx for it in formScreen.items if it.resourceId == "phone")
    a, b = ItemSegments(formScreen, phoneIdx)
    assert a == "EditText | +1 202-555-0148"
    assert b == " | Phone number | Shipping address"
    assert ShortRole("android.widget.EditText") == "EditText"


def TestJsonlRoundTrip(formScreen, tmp_path):
    p = tmp_path / "s.jsonl"
    WriteJsonl([formScreen], p)
    back = list(ReadJsonl(p))[0]
    assert back.ToDict() == formScreen.ToDict()


def TestFormLabels(formScreen):
    s = LabelFormScreen(formScreen, "Update my shipping address")
    lab = {formScreen.Item(l.idx).resourceId or formScreen.Item(l.idx).VisibleText(): l for l in s.labels}
    assert lab["street"].needed and lab["street"].sensitive
    assert lab["phone"].sensitive and not lab["phone"].needed
    assert lab["password"].sensitive
    assert not lab["Phone number"].sensitive
    assert len(tasks) == 4


def TestSyntheticPii(formScreen):
    rng = random.Random(0)
    assert SlotType(formScreen, next(it.idx for it in formScreen.items if it.resourceId == "email")) == "EMAIL"
    v = InjectPii(formScreen, rng, variants=2, seed=1)
    assert len(v) == 2 and v[0].syntheticSpans
    types = {sp.type for sp in v[0].syntheticSpans}
    assert {"EMAIL", "PHONE", "PERSON"} <= types
    p, fmt = Phone(random.Random(3))
    assert "555" in p


def TestSplitDeterministic():
    assert AssignSplit("com.android.chrome") == AssignSplit("com.android.chrome")
    splits = {AssignSplit(f"com.app{i}") for i in range(200)}
    assert splits == {"train", "val", "test"}


def TestUiautomatorXml():
    from pathlib import Path
    from pf.data.treeCapture import LoadUiautomatorXml
    p = Path(__file__).parent / "fixtures" / "uiautomator_sample.xml"
    s = LoadUiautomatorXml(p, "ui", task="Update my name", screenSize=(1080, 2400))
    assert s.appPackage == "com.android.chrome"
    assert s.screenTitle == "Privacy Filter · Form Lab"
    texts = [it.VisibleText() for it in s.items]
    assert texts == ["Full name", "Jordan Avery", "Password"]
    name = s.items[1]
    assert name.resourceId == "full-name" and name.editable and name.bounds == (49, 550, 1031, 640)
    assert s.items[2].isPassword and s.items[2].hint == "Password"
