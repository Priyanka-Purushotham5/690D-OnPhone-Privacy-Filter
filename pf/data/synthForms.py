from __future__ import annotations

import random

from pf.data.synthPii import testCards, _Faker, Balance, Phone
from pf.schema import ItemLabel, Screen, UiItem

screenW, screenH = 1080, 2400

fields = {
    "name":      (["Full name", "Name", "Your name", "Recipient name"], ["full-name", "fullName", "name", "customer_name"], "IDENTIFIER"),
    "email":     (["Email address", "Email", "E-mail", "Contact email"], ["email", "emailAddress", "user_email"], "IDENTIFIER"),
    "phone":     (["Phone number", "Phone", "Mobile number", "Contact number"], ["phone", "tel", "mobile", "phoneNumber"], "IDENTIFIER"),
    "street":    (["Street address", "Address line 1", "Street", "Address"], ["street", "address1", "addr_line1"], "IDENTIFIER"),
    "apt":       (["Apartment, suite (optional)", "Address line 2", "Apt / Unit"], ["address2", "apt", "unit"], "IDENTIFIER"),
    "city":      (["City", "Town / City"], ["city", "town"], "IDENTIFIER"),
    "state":     (["State", "State / Province", "Region"], ["state", "region"], "IDENTIFIER"),
    "zip":       (["ZIP code", "Postal code", "ZIP"], ["postal", "zip", "postcode"], "IDENTIFIER"),
    "notes":     (["Delivery instructions", "Notes for the courier", "Delivery notes"], ["instructions", "notes"], "IDENTIFIER"),
    "cardname":  (["Name on card", "Cardholder name"], ["cc-name", "cardholder"], "IDENTIFIER"),
    "card":      (["Card number", "Credit card number"], ["cc-number", "cardNumber"], "FINANCIAL"),
    "expiry":    (["Expiry date", "Expiration (MM/YY)"], ["cc-exp", "expiry"], "FINANCIAL"),
    "billzip":   (["Billing ZIP", "Billing postal code"], ["billing-zip", "billZip"], "IDENTIFIER"),
    "username":  (["Username", "User ID"], ["username", "login"], "IDENTIFIER"),
    "password":  (["Current password", "Password"], ["password", "current-password"], "IDENTIFIER"),
    "newpw":     (["New password"], ["new-password", "newPassword"], "IDENTIFIER"),
    "dob":       (["Date of birth", "Birthday"], ["dob", "birthdate"], "IDENTIFIER"),
    "ecname":    (["Emergency contact name", "Contact person"], ["ec-name", "emergencyName"], "IDENTIFIER"),
    "ecphone":   (["Emergency contact phone", "Contact person phone"], ["ec-phone", "emergencyPhone"], "IDENTIFIER"),
}

sections = {
    "contact":   (["Contact information", "Personal details", "Your details", "Profile"], ["name", "email", "phone"]),
    "shipping":  (["Shipping address", "Delivery address", "Where should we deliver?"], ["street", "apt", "city", "state", "zip", "notes"]),
    "payment":   (["Payment method", "Card details", "Billing"], ["cardname", "card", "expiry", "billzip"]),
    "security":  (["Security", "Sign-in & security", "Change password"], ["username", "password", "newpw"]),
    "personal":  (["About you", "Personal information"], ["dob"]),
    "emergency": (["Emergency contact"], ["ecname", "ecphone"]),
}

toggleLabels = ["Send delivery updates", "Email me order updates", "SMS notifications", "Marketing emails",
           "Weekly newsletter", "Push notifications for offers"]

titles = ["Checkout", "Account settings", "Edit profile", "My account", "Order details", "Patient portal",
          "Membership", "Subscription settings", "Customer profile", "Billing & shipping"]

summary = [("Account holder", "name", "IDENTIFIER"), ("Account balance", "balance", "FINANCIAL"),
           ("Member ID", "memberid", "FINANCIAL"), ("Recovery email", "email", "IDENTIFIER"),
           ("Card on file", "masked", "FINANCIAL"), ("Last login", "login", "BEHAVIOR"),
           ("Reward points", "points", None), ("Plan", "plan", None)]

tasks = {
    "shipping": (["Update my shipping address", "Change my delivery address", "I moved, update my address",
                  "Set a new address for deliveries"], ["shipping"], ["street", "apt", "city", "state", "zip"], False),
    "phone":    (["Change my phone number to a new one", "Update my mobile number", "Use a new phone number on my account"],
                 ["contact"], ["phone"], False),
    "email":    (["Update my email address", "Change the email on my account", "Switch my contact email"],
                 ["contact"], ["email"], False),
    "name":     (["Fix the spelling of my name", "Update the name on my profile"], ["contact"], ["name"], False),
    "card":     (["Update the card on file", "Replace my credit card details", "Change my payment card"],
                 ["payment"], ["cardname", "card", "expiry", "billzip"], False),
    "password": (["Change my password", "Set a new password for my account"], ["security"], ["password", "newpw"], False),
    "notes":    (["Add delivery instructions for the courier", "Change my delivery notes"], ["shipping"], ["notes"], False),
    "emergency": (["Update my emergency contact", "Change my emergency contact's phone"], ["emergency"], ["ecname", "ecphone"], False),
    "toggle":   (["Turn off delivery update notifications", "Stop marketing emails", "Unsubscribe from the newsletter",
                  "Turn off SMS notifications"], [], [], True),
    "dob":      (["Correct my date of birth"], ["personal"], ["dob"], False),
}


def _Value(key: str, rng: random.Random, fk) -> str:
    if key in ("name", "cardname", "ecname"):
        return fk.name()
    if key == "email":
        return fk.email()
    if key in ("phone", "ecphone"):
        return Phone(rng)[0]
    if key == "street":
        return fk.street_address()
    if key == "apt":
        return fk.secondary_address()
    if key == "city":
        return fk.city()
    if key == "state":
        return rng.choice([fk.state_abbr(), fk.state()])
    if key in ("zip", "billzip"):
        return fk.postcode()
    if key == "notes":
        return rng.choice(["Leave at the front desk", "Ring the bell twice", f"Call {Phone(rng)[0]} on arrival",
                           "Leave with the neighbour at " + fk.building_number()])
    if key == "card":
        n = rng.choice(testCards)
        return rng.choice([n, " ".join(n[i:i + 4] for i in range(0, len(n), 4)), f"•••• {n[-4:]}"])
    if key == "expiry":
        return f"{rng.randint(1, 12):02d}/{rng.randint(26, 32)}"
    if key == "username":
        return fk.user_name()
    if key in ("password", "newpw"):
        return "••••••••"
    if key == "dob":
        return fk.date_of_birth(minimum_age=18, maximum_age=80).strftime(rng.choice(["%m/%d/%Y", "%d %b %Y", "%Y-%m-%d"]))
    raise KeyError(key)


def _SummaryValue(kind: str, rng: random.Random, fk) -> str:
    return {"name": fk.name(), "balance": Balance(rng)[0], "memberid": f"{rng.choice(['MBR', 'ACCT', 'ID'])}-{rng.randint(1000, 99999)}",
            "email": fk.email(), "masked": f"•••• {rng.randint(1000, 9999)}",
            "login": f"{fk.date_this_month().strftime('%b %d')}, {rng.randint(1, 12)}:{rng.randint(10, 59)} PM",
            "points": f"{rng.randint(10, 9000):,} pts", "plan": rng.choice(["Standard", "Plus", "Premium"])}[kind]


def _Page(rng: random.Random, fk, taskType: str):
    _, needSecs, _, toggle = tasks[taskType]
    secs = set(needSecs) | set(rng.sample(list(sections), rng.randint(1, 3)))
    if taskType != "toggle" and rng.random() < 0.5:
        secs.add("contact")
    order = [s for s in sections if s in secs]
    rng.shuffle(order)
    idsOn = rng.random() < 0.7
    labelRole = rng.choice(["View", "TextView"])
    rows = [("TextView", rng.choice(titles), "", "", False, False, False, None, None, 90)]
    if rng.random() < 0.4:
        rows.append(("TextView", rng.choice(["Keep your details up to date.", "All fields are required unless marked optional.",
                                             "Changes apply to future orders."]), "", "", False, False, False, None, None, 70))
    for sec in order:
        rows.append(("TextView", rng.choice(sections[sec][0]), "", "", False, False, False, None, None, 80))
        for key in sections[sec][1]:
            if key == "apt" and rng.random() < 0.4:
                continue
            labels, ids, cat = fields[key]
            label = rng.choice(labels)
            rows.append((labelRole, label, "", "", False, False, False, None, None, 60))
            empty = rng.random() < 0.15 and key not in ("password",)
            pw = key in ("password", "newpw")
            text = "" if empty else _Value(key, rng, fk)
            rid = rng.choice(ids) if idsOn else ""
            rows.append(("EditText", text, label if empty else "", rid, True, True, pw,
                         None if empty and not pw else cat, key, 110))
    togItems = rng.sample(toggleLabels, rng.randint(1 if toggle else 0, 3))
    for t in togItems:
        rows.append(("CheckBox", t, "", rng.choice(["updates", "notify", ""]) if idsOn else "", False, True, False, None, f"toggle:{t}", 80))
    if rng.random() < 0.6:
        rows.append(("TextView", rng.choice(["Account summary", "Your account", "Membership details"]), "", "", False, False, False, None, None, 80))
        for lab, kind, cat in rng.sample(summary, rng.randint(2, 5)):
            rows.append(("View", lab, "", "", False, False, False, None, None, 55))
            rows.append(("View", _SummaryValue(kind, rng, fk), "", "", False, False, False, cat, None, 60))
    save = rng.choice(["Save changes", "Save", "Update", "Submit", "Confirm"])
    rows.append(("Button", save, "", "", False, True, False, None, "save", 120))
    if rng.random() < 0.6:
        rows.append(("Button", rng.choice(["Cancel", "Reset", "Discard changes"]), "", "", False, True, False, None, None, 120))
    if rng.random() < 0.4:
        rows.append(("View", rng.choice(["Privacy policy · Terms of service", "Need help? Contact support",
                                         "© 2026 All rights reserved"]), "", "", False, False, False, None, None, 60))
    return rows


def _Chrome(rng: random.Random, fk) -> list[tuple]:
    url = f"{rng.choice(['shop', 'account', 'my', 'portal', 'app'])}.{fk.domain_word()}.com/{rng.choice(['checkout', 'profile', 'settings', 'account'])}"
    return [("ImageButton", "Home", "", "home_button", False, True, False, None, None, 0),
            ("ImageView", "Connection is secure", "", "location_bar_status_icon", False, False, False, None, None, 0),
            ("EditText", url, "", "url_bar", True, True, False, None, None, 0),
            ("ImageButton", "Switch or close tabs", "", "tab_switcher_button", False, True, False, None, None, 0),
            ("ImageButton", "More options", "", "menu_button", False, True, False, None, None, 0)]


def MakeFormScreen(seed: int, taskType: str | None = None) -> Screen:
    rng = random.Random(seed)
    fk = _Faker(seed)
    taskType = taskType or rng.choice(list(tasks))
    paraphrases, _, needFields, toggle = tasks[taskType]
    task = rng.choice(paraphrases)
    rows = _Page(rng, fk, taskType)
    y, placed = 160, []
    for r in rows:
        placed.append((r, y))
        y += r[-1] + rng.randint(10, 40)
    viewH = rng.choice([screenH, 1500, 1300])
    top = 0 if y <= viewH or rng.random() < 0.3 else rng.randint(0, max(0, y - viewH))
    neededToggle = None
    if toggle:
        toggles = [r[8] for r, _ in placed if r[8] and r[8].startswith("toggle:")]
        neededToggle = rng.choice(toggles) if toggles else None
        task = f"Turn off '{neededToggle[7:]}'" if neededToggle and rng.random() < 0.5 else task
    items, labels = [], []
    for (role, text, hint, rid, ed, cl, pw, cat, key, h), yy in placed:
        if yy < top or yy + h > top + viewH:
            continue
        x0 = 70 if role != "Button" else rng.choice([70, 540])
        x1 = 1010 if role != "Button" else x0 + 470
        b = (x0, yy - top + 120, x1, yy - top + 120 + h)
        idx = len(items)
        items.append(UiItem(idx=idx, role=role, text=text, hint=hint, resourceId=rid, bounds=b,
                            depth=rng.randint(7, 11), editable=ed, clickable=cl, isPassword=pw))
        sens = cat is not None or pw
        needed = (key in needFields) or (key == "save" and (needFields or neededToggle)) or \
                 (neededToggle is not None and key == neededToggle)
        labels.append(ItemLabel(idx=idx, sensitive=sens, category=(cat or "IDENTIFIER") if sens else "NONE",
                                needed=bool(needed), source="synthetic"))
    if rng.random() < 0.6:
        bottom = screenH - 150
        for k, (role, text, hint, rid, ed, cl, pw, cat, key, _) in enumerate(_Chrome(rng, fk)):
            idx = len(items)
            items.append(UiItem(idx=idx, role=role, text=text, resourceId=rid,
                                bounds=(20 + 210 * k, bottom, 200 + 210 * k, bottom + 120),
                                depth=4, editable=ed, clickable=cl))
            labels.append(ItemLabel(idx=idx, sensitive=False, category="NONE", needed=False, source="synthetic"))
    return Screen(screenId=f"sf_{seed}_{taskType}", task=task, items=items, episodeId=f"sf_{seed}",
                  appPackage="com.android.chrome", screenSize=(screenW, screenH), labels=labels)
