"""Generate the Book 2 Northstar Retail dataset, once, from one fixed seed.

Run:  python make_northstar_data.py  (writes CSV files and truth.json next to this script)

Every table draws from its own child generator, spawned from one SeedSequence, so the tables
are independent and each one is reproducible on its own. The true values used to generate the
data are written to truth.json, so every chapter can compare an estimate with the truth.
"""
import csv
import json
from pathlib import Path

import numpy as np

SEED = 20261201
HERE = Path(__file__).resolve().parent
ss = np.random.SeedSequence(SEED)
g_cust, g_ord, g_ab, g_chat, g_week, g_rec = (np.random.default_rng(s) for s in ss.spawn(6))

TRUTH = {"seed": SEED}


def write(name, header, rows):
    with open(HERE / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- customers (Ch 9, 15)
N_CUST = 5000
REGIONS = ["North", "South", "East", "West"]
SEGMENTS = ["new", "regular", "loyal"]
seg_p = [0.4, 0.4, 0.2]
visit_rate = {"new": 2.0, "regular": 4.0, "loyal": 8.0}
churn = dict(intercept=-0.5, visits=-0.35, new=0.8, loyal=-0.6, complaint=1.2)
complaint_p = 0.15
cust_rows = []
seg_of = []
for cid in range(1, N_CUST + 1):
    region = REGIONS[g_cust.choice(4, p=[0.30, 0.25, 0.25, 0.20])]
    seg = SEGMENTS[g_cust.choice(3, p=seg_p)]
    visits = int(g_cust.poisson(visit_rate[seg]))
    complaint = int(g_cust.random() < complaint_p)
    z = (churn["intercept"] + churn["visits"] * visits + churn["new"] * (seg == "new")
         + churn["loyal"] * (seg == "loyal") + churn["complaint"] * complaint)
    p = 1 / (1 + np.exp(-z))
    churned = int(g_cust.random() < p)
    seg_of.append(seg)
    cust_rows.append([cid, region, seg, visits, complaint, churned])
write("customers.csv", ["customer_id", "region", "segment", "visits_per_month", "complaint", "churned"], cust_rows)
TRUTH["customers"] = dict(n=N_CUST, region_p=[0.30, 0.25, 0.25, 0.20], segment_p=dict(zip(SEGMENTS, seg_p)),
                          visit_rate=visit_rate, complaint_p=complaint_p,
                          churn_logit=churn, note="logit P(churn) = intercept + visits*v + new*[new] + loyal*[loyal] + complaint*c")

# ---------------------------------------------------------------- orders (Ch 1, 2, 3, 4, 5, 13)
# Hourly arrival rates (orders per hour) for online and store, by hour of day 8..21.
hours = list(range(8, 22))
online_rate = dict(zip(hours, [2, 3, 4, 4, 5, 6, 5, 4, 4, 5, 7, 9, 12, 8]))   # 19:00-20:00 rate 9, 20:00-21:00 rate 12
store_rate = dict(zip(hours, [3, 5, 7, 8, 9, 10, 9, 8, 8, 9, 7, 5, 3, 1]))
basket = dict(shape=2.0, scale=24.0)          # gamma: mean 48, sd 33.9 dollars
items_extra_rate = 3.0                        # items = 1 + Poisson(3)
p_milk, p_coffee_milk, p_coffee_nomilk = 0.40, 0.50, 0.25
fraud = dict(base_rate=0.01, score_mean_fraud=2.0, score_mean_legit=0.0, score_sd=1.0, flag_threshold=1.5)
ord_rows = []
oid = 0
for day in range(1, 365):                     # 364 days = 52 weeks
    week = (day - 1) // 7 + 1
    weekday = (day - 1) % 7 + 1
    for h in hours:
        for channel, rate in (("online", online_rate[h]), ("store", store_rate[h])):
            for _ in range(int(g_ord.poisson(rate))):
                oid += 1
                cid = int(g_ord.integers(1, N_CUST + 1))
                items = 1 + int(g_ord.poisson(items_extra_rate))
                value = round(float(g_ord.gamma(basket["shape"], basket["scale"])), 2)
                milk = int(g_ord.random() < p_milk)
                coffee = int(g_ord.random() < (p_coffee_milk if milk else p_coffee_nomilk))
                is_fraud = int(g_ord.random() < fraud["base_rate"])
                score = round(float(g_ord.normal(fraud["score_mean_fraud"] if is_fraud else fraud["score_mean_legit"], fraud["score_sd"])), 3)
                flagged = int(score > fraud["flag_threshold"])
                ord_rows.append([oid, cid, day, week, weekday, h, channel, items, f"{value:.2f}", milk, coffee, score, flagged, is_fraud])
write("orders.csv", ["order_id", "customer_id", "day", "week", "weekday", "hour", "channel", "items", "basket_value",
                     "has_milk", "has_coffee", "fraud_score", "flagged", "is_fraud"], ord_rows)
TRUTH["orders"] = dict(days=364, hours=hours, online_rate=online_rate, store_rate=store_rate, basket_gamma=basket,
                       basket_mean=basket["shape"] * basket["scale"], basket_sd=float(np.sqrt(basket["shape"]) * basket["scale"]),
                       items="1 + Poisson(3)", p_milk=p_milk, p_coffee_given_milk=p_coffee_milk,
                       p_coffee_given_no_milk=p_coffee_nomilk,
                       p_coffee=p_milk * p_coffee_milk + (1 - p_milk) * p_coffee_nomilk, fraud=fraud)

# ---------------------------------------------------------------- A/B test log (Ch 6, 7, 10)
ab = dict(n_visitors=8000, days=14, p_A=0.100, p_B=0.115, basket_gamma=basket)
ab_rows = []
for vid in range(1, ab["n_visitors"] + 1):
    day = int(g_ab.integers(1, ab["days"] + 1))
    variant = "A" if g_ab.random() < 0.5 else "B"
    conv = int(g_ab.random() < (ab["p_A"] if variant == "A" else ab["p_B"]))
    value = f'{float(g_ab.gamma(basket["shape"], basket["scale"])):.2f}' if conv else ""
    ab_rows.append([vid, day, variant, conv, value])
ab_rows.sort(key=lambda r: (r[1], r[0]))      # visitors arrive day by day
write("ab_test.csv", ["visitor_id", "day", "variant", "converted", "basket_value"], ab_rows)
TRUTH["ab_test"] = ab

# ---------------------------------------------------------------- chatbot ratings (Ch 14)
chat = dict(n_questions=300, p_good_current=0.72, p_good_new=0.80, rater_flip=0.10, p_tie_if_equal=0.20)
chat_rows, pref_rows = [], []
for q in range(1, chat["n_questions"] + 1):
    good = {}
    for bot, p in (("current", chat["p_good_current"]), ("new", chat["p_good_new"])):
        g = int(g_chat.random() < p)
        good[bot] = g
        r1 = g if g_chat.random() >= chat["rater_flip"] else 1 - g
        r2 = g if g_chat.random() >= chat["rater_flip"] else 1 - g
        chat_rows.append([q, bot, r1, r2, g])
    # A judge compares the two answers: the better one wins; equal quality -> tie (20%) or a coin flip.
    if good["new"] != good["current"]:
        pref = "new" if good["new"] > good["current"] else "current"
    elif g_chat.random() < chat["p_tie_if_equal"]:
        pref = "tie"
    else:
        pref = "new" if g_chat.random() < 0.5 else "current"
    pref_rows.append([q, pref])
write("chatbot_ratings.csv", ["question_id", "bot", "rater1_good", "rater2_good", "true_good"], chat_rows)
write("chatbot_preferences.csv", ["question_id", "preferred"], pref_rows)
pn, pc = chat["p_good_new"], chat["p_good_current"]
p_diff_new, p_diff_cur = pn * (1 - pc), pc * (1 - pn)
p_eq = 1 - p_diff_new - p_diff_cur
chat["p_new_wins"] = p_diff_new + p_eq * (1 - chat["p_tie_if_equal"]) / 2
chat["p_current_wins"] = p_diff_cur + p_eq * (1 - chat["p_tie_if_equal"]) / 2
chat["p_tie"] = p_eq * chat["p_tie_if_equal"]
chat["win_rate_excl_ties"] = chat["p_new_wins"] / (chat["p_new_wins"] + chat["p_current_wins"])
TRUTH["chatbot"] = chat

# ---------------------------------------------------------------- weekly sales (Ch 8, 11, 15)
# Weeks 1-12 are Book 1's twelve weeks, unchanged. Weeks 13-52 follow the same true rule.
book1 = [(1, 10, 0, 1), (2, 10, 1, -1), (3, 9, 0, 0), (4, 11, 0, 2), (5, 10, 1, -2), (6, 9, 1, 1),
         (7, 12, 0, -1), (8, 10, 0, 0), (9, 11, 1, 1), (10, 9, 0, -1), (11, 10, 1, 0), (12, 12, 0, 1)]
rule = dict(intercept=60, price=-3, promo=5, noise_sd_weeks_13_52=1.5, price_range=[8, 13], p_promo=0.35)
wk_rows = [[w, p, pr, 60 - 3 * p + 5 * pr + e, e] for (w, p, pr, e) in book1]
for w in range(13, 53):
    p = int(g_week.integers(8, 14))
    pr = int(g_week.random() < rule["p_promo"])
    e = int(np.rint(g_week.normal(0, rule["noise_sd_weeks_13_52"])))
    wk_rows.append([w, p, pr, 60 - 3 * p + 5 * pr + e, e])
write("weekly_sales.csv", ["week", "price_index", "promo", "demand", "synthetic_noise"], wk_rows)
TRUTH["weekly_sales"] = rule

# ---------------------------------------------------------------- recommender evaluation (Ch 12, 15)
rec = dict(n_sessions=1000, weeks=[40, 52], mean_current=62.0, true_gain=1.2, session_sd=12.0, diff_sd=6.0)
rec_rows = []
for s in range(1, rec["n_sessions"] + 1):
    week = int(g_rec.integers(rec["weeks"][0], rec["weeks"][1] + 1))
    base = g_rec.normal(rec["mean_current"], rec["session_sd"])
    cur = base + g_rec.normal(0, rec["diff_sd"] / np.sqrt(2))
    new = base + rec["true_gain"] + g_rec.normal(0, rec["diff_sd"] / np.sqrt(2))
    rec_rows.append([s, week, f"{float(np.clip(cur, 0, 100)):.1f}", f"{float(np.clip(new, 0, 100)):.1f}"])
rec_rows.sort(key=lambda r: (r[1], r[0]))
write("recommender_eval.csv", ["session_id", "week", "score_current", "score_new"], rec_rows)
TRUTH["recommender"] = rec

(HERE / "truth.json").write_text(json.dumps(TRUTH, indent=2) + "\n")
print(f"customers {len(cust_rows)}, orders {len(ord_rows)}, ab_test {len(ab_rows)}, "
      f"chatbot ratings {len(chat_rows)}, preferences {len(pref_rows)}, weekly_sales {len(wk_rows)}, recommender {len(rec_rows)}")
