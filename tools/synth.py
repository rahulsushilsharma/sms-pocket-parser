#!/usr/bin/env python3
"""Template-generated synthetic SMS for the kinds real data lacks: CARD_PAYMENT, TRANSFER, and hard-negative DROPs
(promos, OTPs, reminders, declines, mandates: all carry an amount, none is a money movement).

    python3 tools/synth.py [--n 3000] [--out out/synth.jsonl]
    sh gradlew -q :engine:run --args="--in $PWD/out/synth_in.jsonl --show json" | grep '^{' > out/synth_engine.jsonl
    python3 tools/synth.py --check out/synth_engine.jsonl     # engine agreement per template
    python3 tools/build_sets.py --extra out/finee.jsonl out/synth.jsonl

Labels are the generator's ground truth (engine conventions: CARD_PAYMENT/TRANSFER have no merchant; a card bill
"received"/"credited" is CREDIT). The engine is only a cross-check: templates it misses are what the fallback is for.
All names, numbers and refs are fabricated.
"""
import argparse
import collections
import json
import os
import random

BANKS = {"HDFC": "HDFC Bank", "ICICI": "ICICI Bank", "SBI": "SBI", "AXIS": "Axis Bank", "KOTAK": "Kotak Bank",
         "IDFC": "IDFC FIRST Bank", "YES": "YES Bank", "PNB": "PNB", "BOB": "Bank of Baroda",
         "INDUSIND": "IndusInd Bank", "CITI": "Citi", "RBL": "RBL Bank"}
MERCHANTS = ["Amazon", "Swiggy", "Zomato", "Flipkart", "Myntra", "BigBasket", "Uber", "Ola", "IRCTC", "BookMyShow",
             "Nykaa", "Croma", "Blinkit", "Zepto", "Ajio", "MakeMyTrip"]
# payees for "Sent ... To X" / "Spent ... At X": shops, people, card aggregators. Invented names only.
PAYEES = ["SHREE GANESH TRADERS", "MAHALAXMI KIRANA STORE", "Mr Arvind Kulkarni", "Mrs Sunita Joshi", "OM SAI MEDICAL",
          "PAYPAL *STEAMGAMES", "PAYPAL *SPOTIFYIN", "PAYPAL", "Netflix", "YouTube Premium", "LinkedIn", "Apple Media",
          "BALAJI FUEL POINT", "New Krishna Sweets", "RAJ PAN CORNER", "Mr Imran Shaikh", "GOOGLE *PLAY", "Jio Prepaid"]
PLACES = ["MG ROAD", "ANDHERI EAST", "SECTOR 18 NOIDA", "KORAMANGALA", "T NAGAR", "SALT LAKE", "CIVIL LINES",
          "BANJARA HILLS", "KOTHRUD", "VIJAY NAGAR"]

# (kind, direction, accountType, cardType, text). {A}=amount {L}=last4 {L2}=other a/c {D}=date {X}=balance/limit
# {R}=ref {B}=bank display name {BU}=bank code {P}=place {M}=merchant {S}=small amount {BIG}=big amount
TEMPLATES = [
    ("CARD_PAYMENT", "CREDIT", "CARD", "CREDIT", "DEAR {BU}BANK CARDMEMBER, PAYMENT OF Rs. {A} RECEIVED TOWARDS YOUR CREDIT CARD ENDING WITH {L} ON {D}.YOUR AVAILABLE LIMIT IS RS. {X}"),
    ("CARD_PAYMENT", "CREDIT", "CARD", "CREDIT", "{B} Cardmember, Payment of Rs {A} was credited to your card ending {L} on {D}."),
    ("CARD_PAYMENT", "CREDIT", "CARD", "CREDIT", "Thank you for the payment of INR {A} towards your {B} Credit Card XX{L} received on {D}."),
    ("CARD_PAYMENT", "CREDIT", "CARD", "CREDIT", "Payment of Rs.{A} has been received on your {B} Credit Card ending {L}. Thank you."),
    ("CARD_PAYMENT", "CREDIT", "CARD", "CREDIT", "We have received payment of Rs.{A} for your {B} Credit Card XX{L} on {D}. Available limit: Rs.{X}"),
    ("CARD_PAYMENT", "CREDIT", "CARD", "CREDIT", "{B}: Payment of INR {A} received for Card XX{L} on {D}. Thank you for banking with us."),
    ("CARD_PAYMENT", "CREDIT", "CARD", "CREDIT", "Dear Customer, your payment of Rs.{A} towards {B} Credit Card XX{L} has been credited on {D}. Avl Limit Rs.{X}"),
    ("CARD_PAYMENT", "DEBIT", "BANK", None, "Rs.{A} debited from A/c XX{L} towards {B} Credit Card bill payment on {D}. Ref {R}"),
    ("CARD_PAYMENT", "DEBIT", "BANK", None, "{B}: INR {A} debited from A/c XX{L} on {D} for credit card bill payment. Ref no {R}"),
    ("TRANSFER", "DEBIT", "CARD", "DEBIT", "Withdrawn Rs.{A} From {B} Card x{L} At {BU} {P} On {D} Bal Rs.{X} Not You? Call 18002586161"),
    ("TRANSFER", "DEBIT", "BANK", None, "Rs.{A} withdrawn from your A/c XX{L} at ATM {P} on {D}. Avl Bal Rs.{X} -{B}"),
    ("TRANSFER", "DEBIT", "CARD", "DEBIT", "Dear Customer, Rs.{A} has been withdrawn from your {B} Debit Card XX{L} at {P} ATM on {D}."),
    ("TRANSFER", "DEBIT", "BANK", None, "Cash withdrawal of INR {A} from A/c XX{L} at {P} on {D}. Bal: INR {X}. -{B}"),
    ("TRANSFER", "DEBIT", "BANK", None, "UPI ATM Withdrawal:Rs.{A}.\nFrom:{B} A/c {L}\nAt:{P} ATM CASH ATM\nUPI RRN:{R} on {D}\nNot you? Call 18002586161"),
    ("SPEND", "DEBIT", "CARD", "DEBIT", "AutoPay (E-mandate) Success!\nFor {M}\nTxn Amt:INR{A}\nDt:{D}\nVia:{B} DC {L}\nSI Hub ID: Hx{L2}\nTnC"),
    ("TRANSFER", "DEBIT", "BANK", None, "Rs.{A} debited from A/c XX{L} for self transfer to A/c XX{L2} on {D}. Ref {R} -{B}"),
    ("TRANSFER", "DEBIT", "BANK", None, "{B}: INR {A} transferred from your A/c XX{L} to your own A/c XX{L2} on {D}. Ref no {R}"),
    ("TRANSFER", "CREDIT", "BANK", None, "Rs {A} credited to A/c XX{L} by self transfer from A/c XX{L2} on {D}. Ref {R} -{B}"),
    ("SPEND", "DEBIT", "BANK", None, "Sent Rs.{A} From {B} A/C *{L} To {N} On {D} Ref {R} Not You? Call 18002586161/SMS BLOCK UPI to 7308080808"),
    ("SPEND", "DEBIT", "BANK", None, "Amt Sent Rs.{A} From {B} A/C x{L} To {N} On {D} Ref {R} Not You? Call 18002586161/SMS BLOCK UPI to 7308080808"),
    ("SPEND", "DEBIT", "CARD", "CREDIT", "Spent Rs.{A} From {B} Card x{L} At {N} On {D}:{H} Not You? Call 18002586161/SMS BLOCK CC {L} to 7308080808"),
    ("SPEND", "DEBIT", "CARD", "CREDIT", "Spent Rs.{A} On {B} Card {L} At {N} On {D}:{H}.Not You? To Block+Reissue Call 18002586161/SMS BLOCK CC {L} to 7308080808"),
    ("SPEND", "DEBIT", "BANK", None, "UPI Mandate: Sent Rs.{A} from {B} A/c {L} To {N} {D} Ref {R} Not You? Call 18002586161/SMS BLOCK UPI to 7308080808"),
    # Reversals and refunds credited back. Generic wordings, none copied from a gold-test format.
    ("REFUND", "CREDIT", "BANK", None, "{B}: UPI txn of Rs.{A} to {M} has been reversed to your A/c XX{L} on {D}. UPI Ref {R}"),
    ("REFUND", "CREDIT", "BANK", None, "Amount of Rs.{A} for your failed transaction has been credited back to A/c XX{L} on {D}. Ref no {R} -{B}"),
    ("REFUND", "CREDIT", "CARD", "DEBIT", "Reversal: Rs.{A} for your txn at {M} has been credited back to {B} Debit Card XX{L} on {D}."),
    ("REFUND", "CREDIT", "CARD", "CREDIT", "{B} Credit Card XX{L}: Txn of INR {A} at {M} reversed on {D}. Amount credited to your card."),
    ("REFUND", "CREDIT", "BANK", None, "Your a/c XX{L} is credited with INR {A} on {D} towards reversal of UPI transaction. UPI Ref no {R} - {B}"),
    ("REFUND", "CREDIT", "CARD", "DEBIT", "TXN REVERSED: INR {A} credited to {B} Debit Card ending {L}. Merchant: {M}. Date: {D}"),
    ("REFUND", "CREDIT", "BANK", None, "Rs {A} reversed to your {B} A/c XX{L} on {D} against failed IMPS Ref {R}."),
    ("REFUND", "CREDIT", "CARD", "CREDIT", "Refund of Rs.{A} from {M} credited to your {B} Credit Card XX{L} on {D}."),
    # Look-alikes: "reverse"/"reversal" with an amount but no money moved yet.
    ("DROP", None, None, None, "Reverse pickup for your {M} return worth Rs.{A} is scheduled on {D}. Keep the item ready. AWB {R}"),
    ("DROP", None, None, None, "Your reversal request for Rs.{A} on {B} Card XX{L} is under process and will be credited in 5-7 working days."),
    ("DROP", None, None, None, "Dispute raised for Rs.{A} txn at {M} on {B} Card XX{L}. If found valid, the amount will be reversed within 10 days."),
    ("DROP", None, None, None, "Dear Customer, Your Rs.{BIG} loan can be credited to your bank account on {D}. Check eligibility now - http://go3.in/LN{L}/x{R}"),
    ("DROP", None, None, None, "Aapka {M} pack {L}XXX{L2} par samapt hone vala hai! Abhi Recharge karein Rs.{A} mein. Offer: http://i.ar/r{L}"),
    ("DROP", None, None, None, "Your prepaid pack on {L}XXX{L2} expires on {D}. Recharge with Rs.{S} plan for unlimited calls. Ignore if done."),
    ("DROP", None, None, None, "Rs.{BIG} credited to your wallet? Not yet! Complete KYC to unlock instant loan of Rs.{BIG}: https://bit.ly/k{R}"),
    ("DROP", None, None, None, "Get refund of Rs.{A} on your electricity bill! Pay via {M} UPI before {D}. T&C apply."),
    ("DROP", None, None, None, "Your salary of Rs.{BIG} could earn more! Open {B} savings account with 7% interest. Visit https://t.ly/s{L}"),
    ("DROP", None, None, None, "Dear User, Rs.{S} bonus has been added to your {M} game wallet. Play now and win up to Rs.{BIG}!"),
    ("DROP", None, None, None, "{B}: Get an instant personal loan up to Rs.{BIG} at 10.49% p.a. Apply now: https://bit.ly/xyz{R}"),
    ("DROP", None, None, None, "Pre-approved {B} Credit Card with a limit of Rs.{BIG}! No documents needed. Apply: https://t.ly/c{L}"),
    ("DROP", None, None, None, "{R} is the OTP for txn of Rs.{A} at {M} on your {B} Card XX{L}. Valid for 5 mins. Do not share."),
    ("DROP", None, None, None, "Your {B} Credit Card XX{L} bill of Rs.{A} is due on {D}. Minimum due Rs.{S}. Pay now to avoid charges."),
    ("DROP", None, None, None, "Txn of Rs.{A} on {B} Card XX{L} at {M} has been declined due to insufficient balance."),
    ("DROP", None, None, None, "Your UPI payment of Rs.{A} to {M} has failed. Amount if debited will be refunded in 3-5 days. -{B}"),
    ("DROP", None, None, None, "Rs.{A} will be debited from A/c XX{L} on {D} towards {M} autopay mandate. -{B}"),
    ("DROP", None, None, None, "{M} has requested Rs.{A} from you via UPI. Approve in your UPI app only if you know them. -{B}"),
    ("DROP", None, None, None, "Flat Rs.{S} off on orders above Rs.{A} at {M}! Use code SAVE{L}. T&C apply."),
    ("DROP", None, None, None, "{B} Credit Card XX{L} statement: Total Amt Due Rs.{A}, Min Amt Due Rs.{S}, payable by {D}."),
    ("DROP", None, None, None, "Congrats! Credit limit on your {B} Card XX{L} has been increased to Rs.{BIG}. Happy shopping!"),
    ("DROP", None, None, None, "Win cash prizes up to Rs.{BIG}! Pay with {M} and get a scratch card on every txn above Rs.{S}."),
    ("DROP", None, None, None, "Your {B} Fixed Deposit of Rs.{BIG} matures on {D}. Renew online to keep earning 7.1% p.a."),
    ("DROP", None, None, None, "Get Rs.{S} cashback on your first {M} UPI payment of Rs.{A} or more. Offer valid till {D}."),
    ("DROP", None, None, None, "Dear Customer, EMI of Rs.{A} for Loan A/c XX{L} will be auto-debited on {D}. Keep sufficient balance. -{B}"),
    ("DROP", None, None, None, "Shop for Rs.{A} on your {B} Credit Card and get a voucher worth Rs.{S}. Valid till {D}."),
]


def amount(rnd, lo, hi):
    v = round(rnd.uniform(lo, hi), rnd.choice([0, 2]))
    s = f"{v:,.2f}" if rnd.random() < 0.4 else f"{v:.2f}"
    return (s[:-3] if s.endswith(".00") and rnd.random() < 0.5 else s), f"{v:.2f}"


def make(rnd, t):
    kind, direction, acct, card, text = t
    code = rnd.choice(list(BANKS))
    a_txt, a_val = amount(rnd, 100, 99999)
    v = {"A": a_txt, "L": f"{rnd.randint(0, 9999):04d}", "L2": f"{rnd.randint(0, 9999):04d}",
         "D": rnd.choice(["{:02d}-{:02d}-2026", "{:02d}/{:02d}/2026", "{:02d}-{:02d}-26"]).format(rnd.randint(1, 28), rnd.randint(1, 12)),
         "X": amount(rnd, 1000, 500000)[0], "R": str(rnd.randint(10**11, 10**12 - 1)), "B": BANKS[code], "BU": code,
         "P": rnd.choice(PLACES), "M": rnd.choice(MERCHANTS), "S": str(rnd.choice([50, 100, 150, 200, 250, 500])),
         "BIG": f"{rnd.choice([1, 2, 3, 5, 10, 25]) * 100000:,}", "N": rnd.choice(PAYEES),
         "H": f"{rnd.randint(0, 23):02d}:{rnd.randint(0, 59):02d}:{rnd.randint(0, 59):02d}"}
    body = text.format(**v)
    if kind == "DROP":
        label = {"kind": "DROP"}
    else:
        # Engine convention: only SPEND/INCOME carry a merchant.
        merchant = None if kind not in ("SPEND", "INCOME") else v["N"] if "{N}" in text else v["M"].lower() if "{M}" in text else None
        label = {"kind": kind, "amount": a_val, "direction": direction, "bank": code, "last4": v["L"] if "{L}" in text else None,
                 "accountType": acct, "cardType": card, "merchant": merchant, "balance": None,
                 "ref": v["R"] if "{R}" in text else None}
    return body, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", default="out/synth.jsonl")
    ap.add_argument("--check", help="engine --show json output on out/synth_in.jsonl")
    a = ap.parse_args()

    if a.check:
        truth = {r["body"]: (r["label"], r["tpl"]) for r in map(json.loads, open(a.out, encoding="utf-8"))}
        agree, total, field_bad = collections.Counter(), collections.Counter(), collections.Counter()
        for l in open(a.check, encoding="utf-8"):
            j = json.loads(l)
            lab, tpl = truth[j["body"]]
            total[tpl] += 1
            if j["kind"] == lab["kind"]:
                agree[tpl] += 1
                for f in ["amount", "direction", "bank", "last4"] if lab["kind"] != "DROP" else []:
                    ok = (j.get(f) is not None and float(j[f]) == float(lab[f])) if f == "amount" else j.get(f) == lab[f]
                    field_bad[f] += not ok
        for i, t in enumerate(TEMPLATES):
            print(f"{i:2} {t[0]:12} engine agrees {agree[i]:3}/{total[i]:3}  {t[4][:70]}")
        print("field mismatches where engine kind agrees:", dict(field_bad))
        return

    rnd = random.Random(11)
    weights = {"CARD_PAYMENT": 0.15, "TRANSFER": 0.15, "SPEND": 0.2, "REFUND": 0.08, "DROP": 0.5}
    by_kind = collections.defaultdict(list)
    for i, t in enumerate(TEMPLATES):
        by_kind[t[0]].append(i)
    rows = {}
    while len(rows) < a.n:
        k = rnd.choices(list(weights), list(weights.values()))[0]
        i = rnd.choice(by_kind[k])
        body, label = make(rnd, TEMPLATES[i])
        rows[body] = {"body": body, "label": label, "tpl": i}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f, open(a.out.replace(".jsonl", "_in.jsonl"), "w", encoding="utf-8") as g:
        for n, r in enumerate(rows.values()):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            g.write(json.dumps({"id": n, "sender": "VM-BANKAL", "body": r["body"], "timestamp": 0}) + "\n")
    print(len(rows), collections.Counter(r["label"]["kind"] for r in rows.values()))


if __name__ == "__main__":
    main()
