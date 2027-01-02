"""Helpers for Book 5, Chapter 19: capstone: the retention programme
decision. The labs import this module. The helpers of Chapters 0 to 18
come first, unchanged; Chapter 19's helpers come last."""

from pathlib import Path

import hashlib

import numpy as np
import pandas as pd

DATA = Path("data")
URL = ("https://raw.githubusercontent.com/Muhammads786/"
       "practical-math-ml-books/main/applied-machine-learning/data/")
SEED = 2026

# The retention offer: what one contact costs and what it can save
OFFER_COST = 15      # dollars per customer contacted: voucher and handling
SAVE_RATE = 0.35     # share of would-be leavers the offer keeps
VALUE = 150          # dollars of margin a kept customer brings in a year


# The 11 numeric columns of customers.csv that need no preparation
NUMERIC = ["tenure_months", "orders_12m", "spend_12m",
           "days_since_last_order", "returns_12m", "discount_share",
           "late_delivery_share", "support_tickets_90d", "site_visits_30d",
           "app_user", "email_opt_in"]


def load(name):
    """Load one Northstar table as a DataFrame."""
    f = DATA / f"{name}.csv"
    return pd.read_csv(f if f.exists() else URL + f"{name}.csv")


def development(df=None):
    """The 9,600 customers every chapter before the capstone works with.
    The other 2,400, the vault, are set aside here, before anyone looks at
    an outcome, and opened once in Chapter 19 (Chapter 1 explains why).
    The same customers as vault_split(df)[0], in the same order."""
    from sklearn.model_selection import train_test_split
    df = load("customers") if df is None else df
    dev, _ = train_test_split(df, test_size=0.2, random_state=SEED,
                              stratify=df["churned"])
    return dev


def split(df, test_size=0.25):
    """Customers to learn from and customers to test on, chosen at random
    with the same churn rate in each (Chapter 1 explains the choices)."""
    from sklearn.model_selection import train_test_split
    return train_test_split(df, test_size=test_size, random_state=SEED,
                            stratify=df["churned"])


def break_even():
    """The churn probability above which an offer pays for itself."""
    return OFFER_COST / (SAVE_RATE * VALUE)


def profit(y, contact):
    """Dollars the offer makes on these customers: each contacted leaver
    is worth SAVE_RATE * VALUE on average, and each contact costs
    OFFER_COST. y is 1 for a customer who left; contact is True or False."""
    y = np.asarray(y, float)
    contact = np.asarray(contact, bool)
    return float(np.sum(contact * (SAVE_RATE * VALUE * y - OFFER_COST)))


def money(x):
    """Dollars with a thousands separator and a sign: -$1,234."""
    return f"{'-' if x < 0 else ''}${abs(x):,.0f}"


# ---- Chapter 1 ----

def vault_split(df):
    """Set aside 2,400 customers (20%) that no chapter looks at until the
    capstone, Chapter 19: the vault. Returns (development, vault)."""
    from sklearn.model_selection import train_test_split
    return train_test_split(df, test_size=0.2, random_state=SEED,
                            stratify=df["churned"])


def dev_split(dev):
    """Split the 9,600 development customers into 7,200 to learn from and
    2,400 for validation: choosing between models and settings."""
    from sklearn.model_selection import train_test_split
    return train_test_split(dev, test_size=0.25, random_state=SEED,
                            stratify=dev["churned"])


def fingerprint(ids):
    """A short code that changes if any id in the set changes: a record of
    exactly which customers a result was computed on."""
    h = hashlib.sha256("\n".join(sorted(map(str, ids))).encode())
    return h.hexdigest()[:12]


# ---- Chapter 2 ----

# The columns a model may use: known on the snapshot date, and not ids
NUMBERS = NUMERIC + ["age", "survey_score"]
CATEGORIES = ["state", "region", "channel", "plan", "payment_method"]


def prepare(numbers=NUMBERS, categories=CATEGORIES):
    """The preparation step: for numbers, fill gaps with the median, add a
    0/1 column marking each gap, and scale; for categories, one 0/1 column
    per value, ignoring values never seen in training."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", num, numbers),
                              ("cat", cat, categories)])


def churn_model(model=None):
    """prepare() followed by a model (logistic regression by default), as
    one pipeline: fit it on training customers only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    model = model or LogisticRegression(max_iter=1000)
    return make_pipeline(prepare(), model)


# ---- Chapter 3 ----

SNAPSHOT = "2026-06-30"


def order_features(orders, snapshot=SNAPSHOT):
    """One row per customer, built only from orders on or before the
    snapshot date: recent spend against the 9 months before, how varied
    and how regular the orders are, and how they were placed."""
    o = orders.copy()
    o["order_date"] = pd.to_datetime(o["order_date"])
    o = o[o["order_date"] <= pd.Timestamp(snapshot)]
    o["age"] = (pd.Timestamp(snapshot) - o["order_date"]).dt.days
    o["recent"] = o["amount"].where(o["age"] < 90, 0)
    o["before"] = o["amount"].where(o["age"] >= 90, 0)
    g = o.sort_values("order_date").groupby("customer_id")
    f = pd.DataFrame({
        "spend_90d": g["recent"].sum(),
        "spend_prior_270d": g["before"].sum(),
        "categories": g["category"].nunique(),
        "app_share": g["channel"].apply(lambda s: (s == "app").mean()),
        "late_orders": g["late"].sum(),
        "mean_gap_days": g["order_date"].apply(
            lambda d: d.diff().dt.days.mean()),
        "last_amount": g["amount"].last(),
    })
    # spend in the last 90 days against the monthly pace of the 9 before
    f["spend_trend"] = (np.log1p(f["spend_90d"])
                        - np.log1p(f["spend_prior_270d"] / 3))
    return f


def with_order_features(customers, orders):
    """The customer table with order_features() joined on; customers with
    no orders get zeros, and a gap in mean_gap_days."""
    f = order_features(orders)
    out = customers.merge(f, left_on="customer_id", right_index=True,
                          how="left")
    zero = ["spend_90d", "spend_prior_270d", "categories", "late_orders",
            "app_share", "last_amount", "spend_trend"]
    out[zero] = out[zero].fillna(0)
    return out


ORDER_FEATURES = ["spend_90d", "spend_prior_270d", "categories",
                  "app_share", "late_orders", "mean_gap_days",
                  "last_amount", "spend_trend"]


def target_mean(keys, y, new_keys, m=10):
    """Encode a category by its outcome rate among training customers,
    shrunk towards the overall rate: (sum + m * rate) / (count + m). Keys
    never seen get the overall rate."""
    y = pd.Series(np.asarray(y, float), index=keys.index)
    rate = y.mean()
    g = y.groupby(keys).agg(["sum", "count"])
    enc = (g["sum"] + m * rate) / (g["count"] + m)
    return new_keys.map(enc).fillna(rate).to_numpy()


def target_mean_cv(keys, y, folds=5, m=10):
    """target_mean() for the training customers themselves, cross-fitted:
    each customer is encoded from the other folds only, so their own
    outcome never enters their own value."""
    out = np.zeros(len(keys))
    part = np.random.default_rng(SEED).permutation(len(keys)) % folds
    y = np.asarray(y, float)
    for k in range(folds):
        fit, use = part != k, part == k
        out[use] = target_mean(keys[fit], y[fit], keys[use], m)
    return out


# ---- Chapter 4 ----

KNOWN = ["quiet_60", "tickets_x_late", "new_customer"]
FEATURES = NUMBERS + ORDER_FEATURES + KNOWN


def churn_table():
    """customers.csv with Chapter 3's order features and the three known
    patterns: the table every later chapter starts from."""
    c = with_order_features(load("customers"), load("orders"))
    c["quiet_60"] = (c["days_since_last_order"] >= 60).astype(int)
    c["tickets_x_late"] = (c["support_tickets_90d"]
                           * c["late_delivery_share"])
    c["new_customer"] = (c["tenure_months"] < 6).astype(int)
    return c


def logistic(C=1.0, l1=False, numbers=FEATURES, categories=CATEGORIES,
             **kw):
    """Chapter 3's best pipeline with the penalty exposed: prepare(), then
    logistic regression with penalty strength 1/C, squared weights (L2)
    by default or absolute weights (L1) with l1=True."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    if l1:
        kw.update(l1_ratio=1, solver="liblinear", random_state=SEED)
    return make_pipeline(prepare(numbers, categories),
                         LogisticRegression(C=C, max_iter=5000, **kw))


# ---- Chapter 5 ----

# The 10 columns that Chapter 4's L1 penalty kept at C = 0.01 (it also
# kept the gap marker of mean_gap_days)
CHOSEN = ["days_since_last_order", "discount_share", "app_user",
          "app_share", "mean_gap_days", "last_amount", "spend_trend",
          "quiet_60", "tickets_x_late", "new_customer"]


def nearest(X_train, x, k):
    """Indices of the k rows of X_train closest to the point x, by
    Euclidean distance, nearest first; and their distances."""
    d = np.sqrt(((X_train - x) ** 2).sum(axis=1))
    idx = np.argsort(d, kind="stable")[:k]
    return idx, d[idx]


# ---- Chapter 6 ----

def gini(y):
    """Gini impurity of a group with outcomes y (0 or 1): the chance that
    two customers drawn at random have different outcomes, 2p(1 - p)."""
    p = np.mean(y)
    return 2 * p * (1 - p)


def best_split(x, y):
    """The threshold t on one column that most reduces Gini impurity when
    customers with x >= t go right and the rest go left. Returns
    (t, impurity before, weighted impurity after)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    n = len(y)
    left = np.cumsum(y)[:-1]                 # leavers among the first i
    i = np.arange(1, n)
    pl, pr = left / i, (y.sum() - left) / (n - i)
    after = (i * 2 * pl * (1 - pl) + (n - i) * 2 * pr * (1 - pr)) / n
    after[x[1:] == x[:-1]] = np.inf          # only split between values
    k = int(np.argmin(after))
    return (x[k] + x[k + 1]) / 2, gini(y), after[k]


# ---- Chapter 7 ----

def tree_inputs(df):
    """The number columns as trees take them: gaps filled with -1, a value
    no real column takes, so a tree can send gaps their own way."""
    return df[FEATURES].fillna(-1)


def bagged(X, y, X_new, n_trees, seed=SEED, **tree_args):
    """Bagging by hand: grow n_trees trees, each on a bootstrap resample
    of (X, y), and average their predicted probabilities for X_new."""
    from sklearn.tree import DecisionTreeClassifier
    rng = np.random.default_rng(seed)
    X, y = np.asarray(X), np.asarray(y)
    total = np.zeros(len(X_new))
    for _ in range(n_trees):
        i = rng.integers(0, len(y), len(y))
        t = DecisionTreeClassifier(random_state=0, **tree_args)
        t.fit(X[i], y[i])
        total += t.predict_proba(np.asarray(X_new))[:, 1]
    return total / n_trees


# ---- Chapter 8 ----

def stop_split(df, size=0.2):
    """Split the training customers once more: most to fit, and a set to
    watch while boosting, to decide when to stop adding trees."""
    from sklearn.model_selection import train_test_split
    return train_test_split(df, test_size=size, random_state=SEED,
                            stratify=df["churned"])


def booster(library, rate=0.05, leaves=15, rounds=2000, patience=50,
            seed=SEED):
    """A gradient-boosting classifier from scikit-learn ("sklearn"),
    XGBoost ("xgboost") or LightGBM ("lightgbm"), all set up alike:
    the same learning rate, trees of about the same size, and the same
    early stopping."""
    if library == "sklearn":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            learning_rate=rate, max_leaf_nodes=leaves, max_iter=rounds,
            early_stopping=True, n_iter_no_change=patience,
            random_state=seed)
    if library == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            learning_rate=rate, max_leaves=leaves, grow_policy="lossguide",
            max_depth=0, n_estimators=rounds,
            early_stopping_rounds=patience, eval_metric="logloss",
            random_state=seed, n_jobs=-1)
    from lightgbm import LGBMClassifier
    return LGBMClassifier(
        learning_rate=rate, num_leaves=leaves, n_estimators=rounds,
        random_state=seed, n_jobs=-1, verbose=-1)


def fit_booster(model, X, y, X_stop, y_stop, patience=50):
    """Fit a booster() model, stopping when the log loss on (X_stop,
    y_stop) has not improved for `patience` rounds. Returns the model
    and the number of trees it kept."""
    name = type(model).__module__.split(".")[0]
    if name == "sklearn":
        # scikit-learn keeps the `patience` extra trees it grew while
        # waiting; refit with only as many trees as the best score had
        model.fit(X, y, X_val=X_stop, y_val=y_stop)
        best = int(np.argmax(model.validation_score_))
        model.set_params(max_iter=max(best, 1), early_stopping=False)
        return model.fit(X, y), max(best, 1)
    if name == "xgboost":
        model.fit(X, y, eval_set=[(X_stop, y_stop)], verbose=False)
        return model, model.best_iteration + 1
    from lightgbm import early_stopping
    model.fit(X, y, eval_X=X_stop, eval_y=y_stop,
              callbacks=[early_stopping(patience, verbose=False)])
    return model, model.best_iteration_


# ---- Chapter 9 ----

def svm(C=1.0, gamma=0.003, kernel="rbf", **kw):
    """prepare() for the 24 number columns and the categories, then a
    support vector machine. With kernel="rbf", gamma sets how far each
    customer's influence reaches; C how much a wrong side costs."""
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import SVC
    return make_pipeline(prepare(FEATURES, CATEGORIES),
                         SVC(C=C, kernel=kernel, gamma=gamma, **kw))


def square_features(x):
    """All products of pairs of entries of x, with sqrt(2) on the cross
    terms and on x itself, plus a 1: the columns whose dot product is
    the kernel (x . z + 1) ** 2."""
    x = np.asarray(x, float)
    i, j = np.triu_indices(len(x), 1)
    return np.concatenate([[1.0], np.sqrt(2) * x, x ** 2,
                           np.sqrt(2) * x[i] * x[j]])


def rbf(x, z, gamma):
    """The radial basis function kernel: exp(-gamma * |x - z| ** 2),
    1 for identical customers and near 0 for distant ones."""
    d = np.asarray(x, float) - np.asarray(z, float)
    return float(np.exp(-gamma * d @ d))


# ---- Chapter 10 ----

def three_models(train, valid):
    """Chapter 4's logistic regression, Chapter 7's forest and Chapter 8's
    boosted trees, fitted on train; returns each one's predicted
    probabilities of leaving for the customers in valid."""
    from sklearn.ensemble import RandomForestClassifier
    fit, stop = stop_split(train)
    rf = RandomForestClassifier(300, min_samples_leaf=10, n_jobs=-1,
                                random_state=SEED)
    rf.fit(tree_inputs(train), train["churned"])
    gb, _ = fit_booster(booster("lightgbm"), fit[FEATURES], fit["churned"],
                        stop[FEATURES], stop["churned"])
    return {"logistic": logistic().fit(train, train["churned"])
            .predict_proba(valid)[:, 1],
            "forest": rf.predict_proba(tree_inputs(valid))[:, 1],
            "boosting": gb.predict_proba(valid[FEATURES])[:, 1]}


def confusion(y, contact):
    """Counts of the four outcomes of a contact decision: true positives
    (contacted leavers), false positives (contacted stayers), false
    negatives (missed leavers) and true negatives (left alone stayers)."""
    y, c = np.asarray(y, bool), np.asarray(contact, bool)
    return {"TP": int(np.sum(c & y)), "FP": int(np.sum(c & ~y)),
            "FN": int(np.sum(~c & y)), "TN": int(np.sum(~c & ~y))}


def top_k(score, k):
    """True for the k customers with the highest scores: a contact list
    when the budget allows only k offers."""
    score = np.asarray(score)
    chosen = np.zeros(len(score), bool)
    chosen[np.argsort(-score, kind="stable")[:k]] = True
    return chosen


# ---- Chapter 11 ----

def reliability(y, p, bins=10):
    """Sort customers by predicted probability, cut them into `bins`
    equal groups, and compare each group's average prediction with the
    share who actually left."""
    order = np.argsort(np.asarray(p), kind="stable")
    y, p = np.asarray(y, float)[order], np.asarray(p, float)[order]
    rows = [(len(g), p[g].mean(), y[g].mean())
            for g in np.array_split(np.arange(len(p)), bins)]
    return pd.DataFrame(rows, columns=["customers", "predicted", "actual"])


def ece(y, p, bins=10):
    """Expected calibration error: the gap between predicted and actual
    rates in each group of reliability(), averaged by group size."""
    r = reliability(y, p, bins)
    return float(np.sum(r["customers"] * (r["predicted"] - r["actual"])
                        .abs()) / r["customers"].sum())


def shift_odds(p, factor):
    """Multiply each probability's odds p / (1 - p) by `factor`: the
    same ranking, with every probability made higher (factor > 1) or
    lower (factor < 1)."""
    odds = factor * np.asarray(p) / (1 - np.asarray(p))
    return odds / (1 + odds)


# ---- Chapter 12 ----

def folds(df, k=5, seed=SEED, groups=None):
    """k cross-validation folds of df, each with about the same churn rate;
    with groups (for example household ids), no group is split between
    a fold's training and validation customers. Returns a list of
    (train rows, validation rows) position arrays."""
    from sklearn.model_selection import (StratifiedGroupKFold,
                                         StratifiedKFold)
    if groups is None:
        cv = StratifiedKFold(k, shuffle=True, random_state=seed)
        return list(cv.split(df, df["churned"]))
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    return list(cv.split(df, df["churned"], groups))


def cv_three(dev, splits):
    """Fit three_models() on each fold's training customers and score its
    validation customers. Returns a DataFrame with one row per fold and
    model: AUC, log loss and profit at the break-even."""
    from sklearn.metrics import log_loss, roc_auc_score
    rows = []
    for f, (tr, va) in enumerate(splits):
        train, valid = dev.iloc[tr], dev.iloc[va]
        y = valid["churned"]
        for name, p in three_models(train, valid).items():
            rows.append((f, name, roc_auc_score(y, p), log_loss(y, p),
                         profit(y, p > break_even())))
    return pd.DataFrame(rows, columns=["fold", "model", "auc", "log_loss",
                                       "profit"])


def tunable_booster(**settings):
    """scikit-learn's boosted trees with early stopping on an internal
    10% of the training customers, ready for a search over settings."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=2000, early_stopping=True, n_iter_no_change=30,
        random_state=SEED, **settings)


# ---- Chapter 13 ----

RETURN_NUMBERS = ["amount", "account_age_days", "prior_returns_12m",
                  "claims_same_address_90d", "photo_provided",
                  "days_after_delivery", "claim_hour"]
RETURN_CATEGORIES = ["reason", "category", "refund_method"]
CHECK_COST = 20      # dollars of investigator time to check one claim


def returns_split(cut="2026-04-01"):
    """returns.csv in time order: claims before `cut` to learn from (nine
    months), claims from `cut` on to test on (the last three months)."""
    r = load("returns")
    return r[r["claim_date"] < cut], r[r["claim_date"] >= cut]


def fraud_model(**kw):
    """prepare() for the return claims' columns, then logistic regression;
    extra keyword arguments go to LogisticRegression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(prepare(RETURN_NUMBERS, RETURN_CATEGORIES),
                         LogisticRegression(max_iter=5000, **kw))


def recovered(claims, checked):
    """Dollars a set of checked claims is worth: the refunds stopped on
    the fraudulent ones, minus CHECK_COST for every claim checked."""
    checked = np.asarray(checked, bool)
    fraud = claims["is_fraud"].to_numpy() == 1
    amount = claims["amount"].to_numpy()
    return float(np.sum(amount[checked & fraud])
                 - CHECK_COST * checked.sum())


# ---- Chapter 14 ----

def explained_booster(train, columns=FEATURES):
    """Chapter 8's XGBoost model on `columns`, stopped early on a watch
    set: the model this chapter explains. Returns (model, trees kept)."""
    fit, stop = stop_split(train)
    return fit_booster(booster("xgboost"), fit[columns], fit["churned"],
                       stop[columns], stop["churned"])


def shap_values(model, trees, X):
    """XGBoost's exact SHAP values: one column per input, plus "base",
    in log-odds. Each row adds up to the model's log-odds for that
    customer."""
    from xgboost import DMatrix
    v = model.get_booster().predict(DMatrix(X), pred_contribs=True,
                                    iteration_range=(0, trees))
    return pd.DataFrame(v, columns=list(X.columns) + ["base"],
                        index=X.index)


def partial_curve(predict, X, column, values):
    """Set `column` to each value in turn for every row of X and predict:
    returns (average prediction at each value, one row of predictions per
    customer: their individual curves)."""
    ice = np.column_stack([predict(X.assign(**{column: v}))
                           for v in values])
    return ice.mean(axis=0), ice


# ---- Chapter 15 ----

SEGMENT_COLUMNS = ["orders_12m", "spend_12m", "days_since_last_order",
                   "discount_share", "app_share", "tenure_months",
                   "returns_12m", "site_visits_30d"]


def behaviour(df, columns=SEGMENT_COLUMNS):
    """The columns that describe how customers shop, ready for distances:
    spend on a log scale (a few big spenders would otherwise dominate),
    then every column scaled to mean 0 and standard deviation 1."""
    from sklearn.preprocessing import StandardScaler
    X = df[columns].astype(float).copy()
    if "spend_12m" in X:
        X["spend_12m"] = np.log1p(X["spend_12m"])
    return StandardScaler().fit_transform(X)


def profile(df, labels, columns=SEGMENT_COLUMNS):
    """Each segment's size, average of each column and churn rate."""
    g = df.assign(segment=labels).groupby("segment")
    t = g[columns + ["churned"]].mean()
    t.insert(0, "customers", g.size())
    return t


# ---- Chapter 16 ----

def pca_residual(Z, k, Z_new=None):
    """Fit k principal components to the scaled rows Z and return each row
    of Z_new (default Z)'s squared reconstruction error: how much of it
    the k components can't describe."""
    from sklearn.decomposition import PCA
    pca = PCA(k).fit(Z)
    Z_new = Z if Z_new is None else Z_new
    back = pca.inverse_transform(pca.transform(Z_new))
    return ((Z_new - back) ** 2).sum(axis=1)


def isolation_scores(X, X_new=None, seed=SEED, trees=300):
    """An isolation forest fitted to X; returns an anomaly score for each
    row of X_new (default X), higher for rows that are easier to isolate,
    that is, more unusual."""
    from sklearn.ensemble import IsolationForest
    f = IsolationForest(n_estimators=trees, random_state=seed).fit(X)
    return -f.score_samples(X if X_new is None else X_new)


# ---- Chapter 17 ----

TEST_START = "2026-04-01"     # the last three months are the test period
LAGS = [7, 14, 21, 28, 364]   # only values known a week ahead
CALENDAR = ["weekday", "day_of_year", "month", "day", "store"]
KNOWN = ["promo", "public_holiday", "school_holiday", "max_temp_c"]


def sales_table():
    """store_sales.csv with forecasting columns: units 7, 14, 21, 28 and
    364 days earlier, their 4-week same-weekday average, a 28-day average
    ending a week before, and calendar columns. Every column is known
    at least 7 days before the day it describes."""
    s = load("store_sales")
    s["date"] = pd.to_datetime(s["date"])
    s = s.sort_values(["store_id", "date"]).reset_index(drop=True)
    g = s.groupby("store_id")["units"]
    for k in LAGS:
        s[f"lag{k}"] = g.shift(k)
    s["same_day_4wk"] = s[["lag7", "lag14", "lag21", "lag28"]].mean(axis=1)
    s["mean_28d"] = g.transform(lambda x: x.shift(7).rolling(28).mean())
    s["weekday"] = s["date"].dt.day_of_week
    s["day_of_year"] = s["date"].dt.day_of_year
    s["month"] = s["date"].dt.month
    s["day"] = s["date"].dt.day
    s["store"] = s["store_id"].str[1:].astype(int)
    return s


FORECAST_FEATURES = ([f"lag{k}" for k in LAGS]
                     + ["same_day_4wk", "mean_28d"] + CALENDAR + KNOWN)


def wape(actual, forecast):
    """Weighted absolute percentage error: total absolute error as a share
    of total actual units."""
    actual = np.asarray(actual, float)
    return float(np.abs(actual - np.asarray(forecast)).sum() / actual.sum())


def demand_model(**kw):
    """LightGBM for counts (Poisson loss), one model for all stores."""
    from lightgbm import LGBMRegressor
    args = dict(objective="poisson", n_estimators=600, learning_rate=0.03,
                num_leaves=31, random_state=SEED, verbose=-1, n_jobs=-1)
    args.update(kw)
    return LGBMRegressor(**args)


# ---- Chapter 18 ----

def customer_model():
    """The churn model on customers.csv's own columns only (Chapter 2's
    pipeline, with Chapter 4's settings): the one that can score the new
    snapshot, which has no order history joined yet."""
    return logistic(numbers=NUMBERS, categories=CATEGORIES)


def psi(before, after, bins=10):
    """Population stability index of a column between two samples: cut at
    the deciles of `before` (or by value, for categories), then add up
    (share after - share before) * log(share after / share before)."""
    before, after = pd.Series(before), pd.Series(after)
    if not pd.api.types.is_numeric_dtype(before):
        a = before.value_counts(normalize=True)
        b = after.value_counts(normalize=True).reindex(a.index).fillna(0)
    else:
        edges = np.unique(np.nanquantile(before, np.linspace(0, 1,
                                                             bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        a = pd.cut(before, edges).value_counts(normalize=True, sort=False)
        b = pd.cut(after, edges).value_counts(normalize=True, sort=False)
    a, b = np.clip(a.to_numpy(), 1e-4, None), np.clip(b.to_numpy(), 1e-4,
                                                       None)
    return float(np.sum((b - a) * np.log(b / a)))


def group_report(y, p, groups, threshold):
    """For each group: customers, share contacted (p above threshold),
    precision and recall of the contacts, average prediction and actual
    churn rate."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p),
                      "g": np.asarray(groups)})
    d["c"] = d["p"] > threshold
    rows = {}
    for g, t in d.groupby("g", sort=True):
        rows[g] = {"customers": len(t), "contacted": t["c"].mean(),
                   "precision": t.loc[t["c"], "y"].mean(),
                   "recall": t.loc[t["y"] == 1, "c"].mean(),
                   "predicted": t["p"].mean(), "actual": t["y"].mean()}
    return pd.DataFrame(rows).T


# ---- Chapter 19 ----

PLAN = {
    "vault": "f726e3f3e6b8",       # Chapter 1's fingerprint of the vault
    "model": "forest",             # Chapter 12's choice; logistic backup
    "threshold": "break-even",     # contact when P(leave) > break_even()
    "compare with": "rule: contact customers quiet 60+ days",
    "success": "more profit than the rule, 95% interval above zero",
}


def paired_bootstrap(y, a, b, draws=2000, seed=SEED):
    """Profit of contact list a minus contact list b on the same bootstrap
    resamples of the customers: an array of `draws` differences."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(a, bool), np.asarray(b, bool)
    out = np.empty(draws)
    for k in range(draws):
        i = rng.integers(0, len(y), len(y))
        out[k] = profit(y[i], a[i]) - profit(y[i], b[i])
    return out
