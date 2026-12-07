from types import SimpleNamespace as NS

from pf.data.androidControl import ForestToScreen


def Node(uid, cls, text="", children=(), b=(0, 0, 100, 50), **kw):
    return NS(unique_id=uid, class_name=cls, text=text, content_description=kw.get("desc", ""),
              hint_text="", child_ids=list(children), is_visible_to_user=kw.get("vis", True),
              bounds_in_screen=NS(left=b[0], top=b[1], right=b[2], bottom=b[3]),
              package_name="com.example.bank", view_id_resource_name=kw.get("rid", ""),
              depth=kw.get("depth", 0), is_editable=False, is_clickable=False,
              is_password=kw.get("pw", False))


def TestForestToScreen():
    nodes = [Node(1, "android.widget.FrameLayout", children=[2, 5]),
             Node(2, "android.widget.LinearLayout", "Checking", children=[3, 4]),
             Node(3, "android.widget.TextView", "Balance", depth=2),
             Node(4, "android.widget.TextView", "$1,200.00", depth=2, rid="com.example.bank:id/balance"),
             Node(5, "android.widget.EditText", "secret", pw=True),
             Node(6, "android.widget.TextView", "hidden", vis=False)]
    forest = NS(windows=[NS(window_type=1, layer=1, title="Accounts", tree=NS(nodes=nodes))])
    s = ForestToScreen(forest, "x", "check balance")
    texts = [it.text for it in s.items]
    assert texts == ["Checking", "Balance", "$1,200.00", "secret"]
    assert s.items[2].parentIdx == 0 and s.items[2].resourceId == "balance"
    assert s.items[3].isPassword and s.screenTitle == "Accounts"
    assert s.appPackage == "com.example.bank"
