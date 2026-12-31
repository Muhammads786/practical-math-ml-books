"""Make the Northstar Retail data for Book 5, Applied Machine Learning.

Every table is synthetic: no real customer is in it. The script is seeded,
so running it again writes the same files. Run: python make_data.py

  customers.csv      12,000 customers on 30 June 2026, and whether each one
                     left in the next 90 days (churned)
  orders.csv         their orders in the 12 months to 30 June 2026
  returns.csv        30,000 return claims, about 1.5% of them fraudulent
  store_sales.csv    daily units sold in 12 stores, July 2024 to June 2026
  customers_new.csv  4,000 customers on 30 September 2026, for Chapter 18
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

SNAP = date(2026, 6, 30)
STATES = ["NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT"]
STATE_P = [0.31, 0.26, 0.20, 0.10, 0.07, 0.02, 0.025, 0.015]
CATS = ["apparel", "home", "beauty", "electronics", "kids", "outdoor", "pantry", "gifts"]


def sig(x):
    return 1 / (1 + np.exp(-x))


def customers(rng, n, snap, drift=False):
    """One row per customer, with the hidden churn propensity used later."""
    hh_n = int(n * 3.5)
    hh = rng.integers(0, hh_n, n)
    hh_effect = rng.normal(0, 0.45, hh_n)[hh]
    state = rng.choice(STATES, n, p=STATE_P)
    metro_p = np.where(np.isin(state, ["NSW", "VIC", "ACT"]), 0.78,
                       np.where(state == "NT", 0.45, 0.66))
    region = np.where(rng.random(n) < metro_p, "metro", "regional")
    tenure = np.clip(rng.gamma(1.6, 18, n), 1, 89).round().astype(int)
    signup = [snap - timedelta(days=int(t * 30.4 + rng.integers(0, 30))) for t in tenure]
    age = np.clip(rng.normal(41, 13, n), 18, 82).round()
    chan_p = [0.30, 0.22, 0.14, 0.24, 0.10] if not drift else [0.24, 0.20, 0.10, 0.18, 0.28]
    channel = rng.choice(["search", "social", "referral", "store", "partner"], n, p=chan_p)
    plan = rng.choice(["Free", "Plus", "Premium"], n, p=[0.55, 0.32, 0.13])
    app = (rng.random(n) < sig(1.2 - 0.03 * (age - 40) + 0.4 * (plan != "Free"))).astype(int)
    engage = rng.normal(0, 1, n) + 0.35 * app + 0.3 * (plan == "Premium") + 0.25 * (plan == "Plus")
    orders = rng.poisson(np.exp(1.75 + 0.45 * engage + 0.004 * tenure)) + (plan != "Free")
    basket = np.exp(rng.normal(4.05, 0.42, n) + 0.12 * (region == "metro") + 0.006 * (age - 40))
    spend = np.round(orders * basket * np.exp(rng.normal(0, 0.15, n)), 2)
    recency = np.where(orders > 0,
                       np.minimum(365, rng.exponential(365 / (orders + 1.5), n) * (1 + 0.6 * (engage < -0.8))),
                       365).round().astype(int)
    trend = rng.normal(0, 1, n) - 0.35 * (recency > 60)            # spend in the last 90 days vs before
    disc = np.clip(rng.beta(2, 6, n) + 0.12 * (channel == "partner") + 0.08 * (channel == "social"), 0, 0.95)
    late = np.clip(rng.beta(1.4, 11, n) + 0.06 * (region == "regional") + 0.05 * (state == "NT"), 0, 1)
    tickets = rng.poisson(0.35 + 2.2 * late + 0.1 * orders / 6)
    returns_12m = rng.poisson(0.08 * orders + 0.4 * (rng.random(n) < 0.08))
    pay_p = [0.52, 0.22, 0.16, 0.10] if not drift else [0.44, 0.20, 0.28, 0.08]
    pay = rng.choice(["card", "paypal", "afterpay", "bank"], n, p=pay_p)
    visits = np.round(np.exp(1.2 + 0.5 * engage + 0.4 * app + rng.normal(0, 0.3, n)), 1)
    email = (rng.random(n) < 0.62).astype(int)

    # the hidden truth: churn in the next 90 days
    z = (-2.3
         + 2.6 * sig((recency - 75) / 14)                        # gone quiet: a threshold, not a line
         - 1.3 * trend * (trend < 0)                               # spend falling, not rising
         + 1.1 * np.exp(-tenure / 4.5)                             # new customers leave
         + 0.30 * (tenure > 60)
         + 1.7 * (tickets >= 2) * (late > 0.14)                    # problems AND late deliveries
         + 0.85 * np.maximum(disc - 0.32, 0) * 3
         - 0.45 * app - 0.35 * (plan == "Premium") - 0.15 * (plan == "Plus")
         + 0.25 * (pay == "afterpay") - 0.18 * email
         - 0.18 * np.log1p(orders)
         + hh_effect)
    if drift:
        z = z + 0.45 * (channel == "partner") + 0.25          # partner customers now leave faster
    churned = (rng.random(n) < sig(z)).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"C{i + 1:05d}" for i in range(n)] if not drift else [f"N{i + 1:05d}" for i in range(n)],
        "household_id": [f"H{h + 1:05d}" for h in hh],
        "signup_date": [d.isoformat() for d in signup],
        "state": state, "region": region, "age": age, "channel": channel, "plan": plan,
        "app_user": app, "email_opt_in": email, "payment_method": pay,
        "tenure_months": tenure, "orders_12m": orders, "spend_12m": spend,
        "days_since_last_order": recency, "returns_12m": returns_12m,
        "discount_share": disc.round(3), "late_delivery_share": late.round(3),
        "support_tickets_90d": tickets, "site_visits_30d": visits,
    })
    # survey score: only some customers answer, and unhappy ones answer more often
    nps = np.clip(np.round(8.2 - 1.6 * tickets - 4 * late + rng.normal(0, 1.4, n)), 0, 10)
    df["survey_score"] = np.where(rng.random(n) < 0.30 + 0.12 * (tickets >= 2), nps, np.nan)
    df.loc[rng.random(n) < 0.045, "age"] = np.nan
    # two leaks: facts recorded after the snapshot, because a customer was leaving
    df["account_status"] = np.where(churned & (rng.random(n) < 0.42), "closing", "active")
    df["winback_email_opened"] = np.where(churned & (rng.random(n) < 0.55), 1, 0)
    df["churned"] = churned
    return df, trend


def make_orders(rng, cust, trend):
    rows = []
    for i, r in cust.iterrows():
        k = int(r.orders_12m)
        if k == 0:
            continue
        last = SNAP - timedelta(days=int(r.days_since_last_order))
        # earlier orders spread over the year; falling-trend customers order less lately
        w = np.exp(-trend[i] * np.linspace(-1, 1, 366) * 2.6)
        days = np.sort(rng.choice(np.arange(int(r.days_since_last_order), 366), size=k - 1,
                                  p=w[int(r.days_since_last_order):366] / w[int(r.days_since_last_order):366].sum())
                       ) if k > 1 else np.array([], int)
        dates = [last] + [SNAP - timedelta(days=int(d)) for d in days]
        amt = rng.dirichlet(np.ones(k)) * r.spend_12m
        fav = rng.choice(CATS, 2, replace=False)
        for d, a in zip(dates, amt):
            cat = fav[0] if rng.random() < 0.5 else (fav[1] if rng.random() < 0.5 else rng.choice(CATS))
            rows.append((r.customer_id, d.isoformat(), round(float(a), 2), cat,
                         "app" if (r.app_user and rng.random() < 0.6) else rng.choice(["web", "store"], p=[0.7, 0.3]),
                         int(rng.random() < r.late_delivery_share)))
    o = pd.DataFrame(rows, columns=["customer_id", "order_date", "amount", "category", "channel", "late"])
    o = o.sort_values(["order_date", "customer_id"], kind="stable").reset_index(drop=True)
    o.insert(0, "order_id", [f"O{i + 1:06d}" for i in range(len(o))])
    return o


def make_returns(rng, n=30_000):
    reason = rng.choice(["damaged", "wrong item", "not as described", "changed mind", "not received"],
                        n, p=[0.22, 0.13, 0.20, 0.38, 0.07])
    amount = np.round(np.exp(rng.normal(4.0, 0.8, n)), 2)
    acct = np.clip(rng.gamma(1.5, 420, n), 3, 3000).round()
    prior = rng.poisson(0.9, n)
    addr = rng.poisson(0.15, n)
    photo = (rng.random(n) < np.where(np.isin(reason, ["damaged", "wrong item"]), 0.8, 0.25)).astype(int)
    hour = rng.integers(0, 24, n)
    cat = rng.choice(CATS, n)
    z = (-4.95 + 2.0 * (reason == "not received") + 0.55 * np.log(amount / 50)
         + 1.3 * (acct < 60) + 0.9 * np.minimum(addr, 4) - 0.9 * photo
         + 0.6 * (cat == "electronics") + 0.35 * ((hour < 5)) + 0.18 * np.minimum(prior, 5))
    fraud = (rng.random(n) < sig(z)).astype(int)
    addr = addr + rng.poisson(1.6 * fraud)                      # fraud rings reuse addresses
    days = np.clip(np.round(rng.gamma(2, 6, n) - 4 * fraud * (reason == "not received")), 0, 60)
    d0 = date(2025, 7, 1)
    claim = [(d0 + timedelta(days=int(x))).isoformat() for x in rng.integers(0, 365, n)]
    df = pd.DataFrame({"claim_id": [f"R{i + 1:05d}" for i in range(n)], "claim_date": claim,
                       "reason": reason, "category": cat, "amount": amount,
                       "account_age_days": acct, "prior_returns_12m": prior,
                       "claims_same_address_90d": addr, "photo_provided": photo,
                       "days_after_delivery": days, "claim_hour": hour,
                       "refund_method": rng.choice(["original", "store credit", "gift card"], n,
                                                   p=[0.7, 0.2, 0.1]),
                       "is_fraud": fraud})
    g = df.refund_method.to_numpy()
    df.loc[(fraud == 1) & (rng.random(n) < 0.35), "refund_method"] = "gift card"
    return df.sort_values("claim_date", kind="stable").reset_index(drop=True)


def make_sales(rng):
    days = pd.date_range("2024-07-01", "2026-06-30", freq="D")
    t = np.arange(len(days))
    doy = days.day_of_year.to_numpy()
    dow = days.day_of_week.to_numpy()
    week = np.array([0.92, 0.88, 0.90, 0.96, 1.10, 1.28, 1.16])[dow]
    xmas = 1 + 0.9 * np.exp(-((doy - 355) % 365) ** 2 / (2 * 9 ** 2) * (((doy - 355) % 365) < 30)) * (((doy - 355) % 365) < 30) \
        + 0.9 * np.exp(-((355 - doy) % 365) ** 2 / (2 * 12 ** 2)) * (((355 - doy) % 365) < 40)
    eofy = 1 + 0.35 * ((days.month == 6) & (days.day >= 15))
    winter = 1 + 0.08 * np.cos(2 * np.pi * (doy - 200) / 365)
    pub = np.isin(days.strftime("%m-%d"), ["01-01", "01-26", "04-25", "12-25", "12-26"]) | \
        np.isin(days.strftime("%Y-%m-%d"), ["2025-04-18", "2025-04-21", "2026-04-03", "2026-04-06",
                                            "2024-10-07", "2025-10-06", "2025-06-09", "2026-06-08"])
    school = ((days.month == 7) & (days.day <= 14)) | ((days.month == 9) & (days.day >= 22)) | \
        ((days.month == 10) & (days.day <= 6)) | (days.month == 1) | ((days.month == 12) & (days.day >= 19)) | \
        ((days.month == 4) & (days.day <= 20))
    rows = []
    for s in range(12):
        base = rng.uniform(55, 190)
        growth = rng.uniform(-0.0002, 0.0007)
        tz = rng.normal(0, 4, len(days)).cumsum() * 0.002
        promo = (rng.random(len(days)) < 0.09)
        promo = promo | np.roll(promo, 1)
        temp = np.round(22 + 7 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 3.2, len(days)) + (s % 4), 1)
        mu = base * week * xmas * eofy * winter * np.exp(growth * t + tz) * (1 + 0.32 * promo) \
            * np.where(pub & ~np.isin(days.strftime("%m-%d"), ["12-26"]), 0.55, 1.0) \
            * (1 + 0.12 * school) * (1 + 0.006 * np.maximum(temp - 30, 0) * 5)
        units = rng.negative_binomial(18, 18 / (18 + mu))
        if s == 7:   # a refit closes store 8 for three weeks
            units[(days >= "2025-08-04") & (days <= "2025-08-24")] = 0
        for j in range(len(days)):
            rows.append((days[j].date().isoformat(), f"S{s + 1:02d}", int(units[j]), int(promo[j]),
                         int(pub[j]), int(school[j]), float(temp[j])))
    return pd.DataFrame(rows, columns=["date", "store_id", "units", "promo", "public_holiday",
                                       "school_holiday", "max_temp_c"])


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    cust, trend = customers(rng, 12_000, SNAP)
    orders = make_orders(rng, cust, trend)
    cust.to_csv("customers.csv", index=False)
    orders.to_csv("orders.csv", index=False)
    make_returns(rng).to_csv("returns.csv", index=False)
    make_sales(rng).to_csv("store_sales.csv", index=False)
    new, _ = customers(np.random.default_rng(2027), 4_000, date(2026, 9, 30), drift=True)
    new.to_csv("customers_new.csv", index=False)
    print("customers", len(cust), "churn rate", round(cust.churned.mean(), 3))
    print("orders", len(orders))
