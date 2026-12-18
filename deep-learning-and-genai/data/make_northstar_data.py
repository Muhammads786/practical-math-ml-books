"""Book 3 data: every Northstar table, generated from fixed seeds (one seed per table).

Run:  python data/make_northstar_data.py
All people, products and baskets are synthetic. Each table has its own seed, so adding a
table later never changes an earlier one.
"""
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent


def write(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- customers (Ch 1-4)
# The retention team's "mixed-signal" customers: spend and visits moved in opposite
# directions this quarter. The outcome (left within three months) follows an XOR of the
# two signs, plus smaller effects and 6% label noise.
rng = np.random.default_rng(301)
n = 3000
spend = rng.normal(0, 1, n)
visit = rng.normal(0, 1, n)
basket = rng.normal(0, 1, n)
promo = rng.uniform(0, 1, n)
tenure = rng.gamma(2.0, 1.5, n)
app = (rng.uniform(size=n) < 0.45).astype(int)
score = -2.6 * np.tanh(2.0 * spend) * np.tanh(2.0 * visit) + 0.6 * (promo - 0.5) - 0.25 * (tenure - 3) / 2 - 0.3 * app - 0.3
p = 1 / (1 + np.exp(-2.2 * score))
left = (rng.uniform(size=n) < p).astype(int)
flip = rng.uniform(size=n) < 0.06
left = np.where(flip, 1 - left, left)
write("customers", ["customer_id", "spend_change", "visit_change", "basket_size", "promo_share",
                    "tenure_years", "app_user", "left"],
      [[i + 1, f"{spend[i]:.3f}", f"{visit[i]:.3f}", f"{basket[i]:.3f}", f"{promo[i]:.3f}",
        f"{tenure[i]:.2f}", app[i], left[i]] for i in range(n)])

# ---------------------------------------------------------------- product catalogue (Ch 5, 6, 8, 12)
# category -> noun -> (synonyms used in descriptions and searches, attributes)
CAT = {
    "dairy": {"milk": (["milk"], ["full cream", "low fat", "lactose free", "oat"]),
              "yoghurt": (["yoghurt", "yogurt"], ["greek", "vanilla", "berry", "natural"]),
              "cheese": (["cheese"], ["cheddar", "mozzarella", "feta", "parmesan"]),
              "butter": (["butter", "spread"], ["salted", "unsalted", "garlic", "plant based"])},
    "bakery": {"bread": (["bread", "loaf"], ["sourdough", "wholemeal", "white", "gluten free"]),
               "rolls": (["rolls", "buns"], ["brioche", "hot dog", "burger", "dinner"]),
               "cake": (["cake"], ["chocolate", "carrot", "lemon", "banana"]),
               "wraps": (["wraps", "tortillas", "flatbread"], ["corn", "wholemeal", "spinach", "plain"])},
    "fruit": {"apples": (["apples"], ["pink lady", "granny smith", "royal gala", "organic"]),
              "bananas": (["bananas"], ["cavendish", "lady finger", "organic", "ripe"]),
              "berries": (["berries"], ["strawberries", "blueberries", "raspberries", "mixed"]),
              "citrus": (["citrus", "oranges"], ["navel", "mandarin", "lemon", "lime"])},
    "vegetables": {"salad": (["salad", "leafy greens", "lettuce"], ["baby spinach", "rocket", "cos", "mixed leaf"]),
                   "potatoes": (["potatoes", "spuds"], ["washed", "baby", "sweet", "brushed"]),
                   "tomatoes": (["tomatoes"], ["cherry", "roma", "truss", "heirloom"]),
                   "onions": (["onions"], ["brown", "red", "spring", "shallot"])},
    "coffee and tea": {"coffee beans": (["coffee", "beans", "espresso"], ["dark roast", "medium roast", "decaf", "single origin"]),
                       "instant coffee": (["instant coffee", "coffee"], ["classic", "decaf", "gold", "strong"]),
                       "tea": (["tea", "tea bags"], ["black", "green", "chamomile", "peppermint"]),
                       "coffee pods": (["coffee pods", "capsules"], ["intense", "lungo", "decaf", "caramel"])},
    "snacks": {"chips": (["chips", "crisps"], ["salted", "salt and vinegar", "sour cream", "barbecue"]),
               "crackers": (["crackers"], ["rice", "water", "wholegrain", "cheese"]),
               "chocolate": (["chocolate"], ["milk", "dark", "white", "hazelnut"]),
               "nuts": (["nuts"], ["almonds", "cashews", "mixed", "peanuts"])},
    "drinks": {"soft drink": (["soft drink", "soda", "fizzy drink"], ["cola", "lemonade", "ginger beer", "sugar free"]),
               "sparkling water": (["sparkling water", "mineral water", "bubbly water"], ["lime", "natural", "berry", "lemon"]),
               "juice": (["juice"], ["orange", "apple", "tropical", "cloudy apple"]),
               "sports drink": (["sports drink", "electrolyte drink"], ["blue", "lemon lime", "berry", "zero sugar"])},
    "frozen": {"ice cream": (["ice cream", "gelato"], ["vanilla", "chocolate", "cookies and cream", "mango"]),
               "frozen vegetables": (["frozen vegetables", "frozen veg"], ["peas", "corn", "mixed", "stir fry"]),
               "pizza": (["pizza"], ["margherita", "pepperoni", "supreme", "vegetarian"]),
               "fish fingers": (["fish fingers", "crumbed fish"], ["classic", "lemon pepper", "gluten free", "kids"])},
    "household": {"dishwashing liquid": (["dishwashing liquid", "detergent", "dish soap"], ["lemon", "sensitive", "lime", "original"]),
                  "laundry": (["laundry liquid", "washing powder", "detergent"], ["front loader", "sensitive", "fresh", "concentrate"]),
                  "paper towel": (["paper towel", "kitchen roll"], ["double length", "white", "recycled", "triple ply"]),
                  "cleaner": (["cleaner", "spray", "degreaser"], ["kitchen", "bathroom", "glass", "multipurpose"])},
    "personal care": {"shampoo": (["shampoo", "hair wash"], ["dry hair", "volume", "anti dandruff", "kids"]),
                      "toothpaste": (["toothpaste"], ["whitening", "sensitive", "kids", "fresh mint"]),
                      "soap": (["soap", "body wash"], ["oatmeal", "lavender", "sensitive", "citrus"]),
                      "sunscreen": (["sunscreen", "sunblock", "spf"], ["spf 50", "kids", "sport", "tinted"])},
    "baby": {"nappies": (["nappies", "diapers"], ["newborn", "crawler", "toddler", "walker"]),
             "baby food": (["baby food", "puree", "pouch"], ["apple", "pumpkin", "pear", "banana"]),
             "wipes": (["wipes", "baby wipes"], ["unscented", "sensitive", "aloe", "water based"]),
             "formula": (["formula", "infant formula"], ["stage 1", "stage 2", "stage 3", "toddler"])},
    "pet": {"dog food": (["dog food"], ["puppy", "adult", "senior", "grain free"]),
            "cat food": (["cat food"], ["kitten", "adult", "senior", "indoor"]),
            "cat litter": (["cat litter", "kitty litter"], ["clumping", "paper", "clay", "crystal"]),
            "pet treats": (["pet treats", "dog treats"], ["dental", "chicken", "beef", "training"])},
}
BRANDS = ["Northstar", "Harbour", "Greenvale", "Sunny Day", "Bluegum", "Little Wattle", "Coastline",
          "Red Earth", "Morning Star", "Silver Fern", "Kookaburra Kitchen", "Southern Cross"]
SIZES = ["small", "regular", "large", "family size", "value pack", "twin pack"]
PRAISE = ["a pantry favourite", "great value", "made in Australia", "customers love it",
          "easy to store", "a weekly staple", "new to Northstar", "an everyday essential"]
rng = np.random.default_rng(302)
products = []
pid = 0
for cat, nouns in CAT.items():
    for noun, (syn, attrs) in nouns.items():
        for attr in attrs:
            k = int(rng.integers(6, 10))
            for b in rng.choice(len(BRANDS), k, replace=False):
                pid += 1
                size = SIZES[int(rng.integers(len(SIZES)))]
                word = syn[int(rng.integers(len(syn)))]
                name = f"{BRANDS[b]} {attr} {noun}"
                desc = (f"{attr.capitalize()} {word} from {BRANDS[b]}, {size}. "
                        f"{PRAISE[int(rng.integers(len(PRAISE)))].capitalize()}.")
                products.append([pid, name, cat, noun, attr, desc])
write("catalogue", ["product_id", "name", "category", "kind", "variety", "description"], products)

# ---------------------------------------------------------------- baskets (Ch 6)
# Each basket follows one or two shopping "missions" plus a little filler. The missions are
# hidden: Chapter 6 has to discover from co-purchases alone which products belong together.
MISSIONS = {
    "breakfast": ["milk", "bread", "butter", "coffee beans", "instant coffee", "tea", "juice", "bananas", "yoghurt"],
    "school lunch": ["wraps", "cheese", "apples", "crackers", "juice", "yoghurt", "rolls"],
    "party": ["chips", "soft drink", "sparkling water", "chocolate", "nuts", "ice cream", "pizza"],
    "baby": ["nappies", "baby food", "wipes", "formula", "bananas"],
    "cleaning": ["dishwashing liquid", "laundry", "paper towel", "cleaner"],
    "pet": ["dog food", "cat food", "cat litter", "pet treats"],
    "fresh dinner": ["salad", "potatoes", "tomatoes", "onions", "bread", "cheese"],
    "quick dinner": ["pizza", "fish fingers", "frozen vegetables", "ice cream", "soft drink"],
    "bathroom": ["shampoo", "toothpaste", "soap", "sunscreen"],
    "sport": ["sports drink", "bananas", "nuts", "sparkling water", "sunscreen"],
    "baking": ["butter", "milk", "cake", "berries", "chocolate", "citrus"],
}
by_kind = {}
for p in products:
    by_kind.setdefault(p[3], []).append(p[0])
rng = np.random.default_rng(303)
names = list(MISSIONS)
mw = np.array([10, 7, 6, 3, 5, 4, 8, 6, 4, 3, 3], float)
mw /= mw.sum()
rows = []
for b in range(1, 20001):
    ms = rng.choice(len(names), 1 + int(rng.uniform() < 0.3), replace=False, p=mw)
    items = set()
    for m in ms:
        kinds = MISSIONS[names[m]]
        for kind in rng.choice(kinds, int(rng.integers(2, min(5, len(kinds)) + 1)), replace=False):
            items.add(int(rng.choice(by_kind[kind])))
    if rng.uniform() < 0.5:
        items.add(int(rng.integers(1, pid + 1)))
    rows += [[b, i] for i in sorted(items)]
write("baskets", ["basket_id", "product_id"], rows)
import json
(OUT / "missions.json").write_text(json.dumps(MISSIONS, indent=1) + "\n")

# ---------------------------------------------------------------- search queries (Ch 8)
# Customers type a need, often with a different word from the one on the label. Each query
# has graded relevance: 2 = right kind and variety, 1 = right kind, other variety.
rng = np.random.default_rng(304)
FRAMES = ["{a} {w}", "{w} {a}", "{a} {w} please", "looking for {a} {w}", "any {a} {w}",
          "need {w}, {a}", "{w} that is {a}", "{a} {w} for the week"]
qrows = []
kinds = [(cat, noun) for cat, nouns in CAT.items() for noun in nouns]
for q in range(1, 601):
    cat, noun = kinds[int(rng.integers(len(kinds)))]
    syn, attrs = CAT[cat][noun]
    attr = attrs[int(rng.integers(len(attrs)))]
    word = syn[int(rng.integers(len(syn)))]
    text = FRAMES[int(rng.integers(len(FRAMES)))].format(a=attr, w=word)
    rel2 = [p[0] for p in products if p[3] == noun and p[4] == attr]
    rel1 = [p[0] for p in products if p[3] == noun and p[4] != attr]
    qrows.append([q, text, " ".join(map(str, rel2)), " ".join(map(str, rel1))])
write("queries", ["query_id", "query", "relevant", "partly_relevant"], qrows)
print(f"customers {n}, products {pid}, basket lines {len(rows)}, queries {len(qrows)}")
