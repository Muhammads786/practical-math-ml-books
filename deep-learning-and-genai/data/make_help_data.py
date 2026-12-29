"""Northstar Retail's help pages and customer questions (fictional), for
Book 3, Sections 3 and 4. Writes helpdesk.csv (one row per sentence of a
help page) and questions.csv (one row per customer question, with the
page and sentence that answer it, or none). Deterministic: no random
numbers are used."""

import csv
from pathlib import Path

# Each page: id, title, sentences. Every sentence states one fact.
PAGES = [
    ("delivery-fees", "Delivery fees", [
        "Home delivery costs $9 for orders under $120.",
        "Delivery is free for orders of $120 or more.",
        "Members of Northstar Plus get free delivery on every order over $50.",
        "The delivery fee is shown at checkout before you pay.",
    ]),
    ("delivery-times", "Delivery windows", [
        "You can choose a one-hour delivery window between 7 am and 9 pm.",
        "Same-day delivery is available for orders placed before 11 am.",
        "Orders placed after 11 am are delivered from the next day.",
        "We send a text message when your driver is 30 minutes away.",
    ]),
    ("missed-delivery", "If you miss your delivery", [
        "If nobody is home, the driver waits for up to 10 minutes.",
        "Chilled and frozen items are never left unattended.",
        "A missed delivery can be rebooked once at no extra cost.",
        "A second missed delivery is charged a $9 redelivery fee.",
    ]),
    ("click-collect", "Click and collect", [
        "Click and collect is free at every Northstar store.",
        "Orders are ready to collect two hours after you place them.",
        "Collection lockers are open from 6 am to 11 pm.",
        "Uncollected orders are cancelled and refunded after 48 hours.",
    ]),
    ("substitutions", "Substitutions", [
        "If an item is out of stock, we may replace it with a similar item.",
        "You can turn substitutions off for each item before checkout.",
        "A substitute never costs you more than the item you ordered.",
        "You can refuse a substitute at the door and you will not be charged for it.",
    ]),
    ("returns", "Returns", [
        "Most items can be returned within 30 days with proof of purchase.",
        "Perishable food can be returned within 7 days if it is faulty.",
        "Opened personal care items cannot be returned unless they are faulty.",
        "Returns can be made at any store or by booking a pickup online.",
    ]),
    ("refunds", "Refunds", [
        "Refunds go back to the original payment method.",
        "Card refunds take 3 to 5 business days to appear.",
        "Refunds to a Northstar gift card are instant.",
        "Delivery fees are refunded only when the whole order is returned.",
    ]),
    ("damaged-items", "Damaged or missing items", [
        "Report damaged or missing items within 48 hours of delivery.",
        "Use the Help button on your order to report a problem.",
        "A photo of the damaged item helps us process your claim.",
        "We refund damaged items in full, including any deposit.",
    ]),
    ("plus-membership", "Northstar Plus membership", [
        "Northstar Plus costs $12 a month or $99 a year.",
        "Members get free delivery on orders over $50.",
        "Members get 5% off Northstar brand products.",
        "You can cancel your membership at any time in your account settings.",
    ]),
    ("plus-trial", "Northstar Plus free trial", [
        "New members get a 30-day free trial of Northstar Plus.",
        "The free trial is available once per household.",
        "Your card is charged when the trial ends unless you cancel.",
        "We email a reminder three days before the trial ends.",
    ]),
    ("rewards-points", "Northstar Rewards points", [
        "You earn 1 point for every $1 you spend.",
        "Every 2,000 points become a $10 voucher.",
        "Points expire 18 months after you earn them.",
        "Points are not earned on gift cards or delivery fees.",
    ]),
    ("rewards-card", "Your Rewards card", [
        "You can add your Rewards card to the Northstar app.",
        "A lost Rewards card can be replaced free of charge in store.",
        "Points stay on your account when a card is replaced.",
        "One Rewards account can have up to four linked cards.",
    ]),
    ("gift-cards", "Gift cards", [
        "Gift cards are available from $20 to $500.",
        "Gift cards are valid for three years from purchase.",
        "Gift cards can be used in store and online.",
        "Lost gift cards cannot be replaced unless they were registered.",
    ]),
    ("payment-methods", "Ways to pay", [
        "We accept Visa, Mastercard and American Express.",
        "You can also pay with PayPal and Northstar gift cards.",
        "Cash is accepted in store but not for online orders.",
        "Your card is charged when your order is packed, not when you place it.",
    ]),
    ("price-match", "Price match promise", [
        "We match a lower advertised price from another Australian supermarket.",
        "The item must be identical in brand, size and variety.",
        "Price match does not apply to clearance or member-only prices.",
        "Ask at the service desk or use the chat to request a price match.",
    ]),
    ("specials", "Weekly specials", [
        "Weekly specials start every Wednesday.",
        "Specials end at midnight the following Tuesday.",
        "The specials catalogue is published online every Monday evening.",
        "Online orders get the special price if they are delivered during the specials week.",
    ]),
    ("allergen-info", "Allergen information", [
        "Allergen information is listed on every product page.",
        "Northstar brand products label the 14 major allergens in bold.",
        "Bakery items may contain traces of nuts and sesame.",
        "Always check the physical label, because recipes can change.",
    ]),
    ("gluten-free", "Gluten-free products", [
        "Gluten-free products carry a green GF symbol on the shelf tag.",
        "Our gluten-free bread is baked in a separate facility.",
        "You can filter search results to show only gluten-free products.",
        "Gluten-free products contain less than 20 parts per million of gluten.",
    ]),
    ("bags", "Shopping bags", [
        "Online orders are packed in paper bags at 15 cents each.",
        "You can choose bagless delivery at checkout.",
        "Reusable bags can be returned to any store for recycling.",
        "Bagless deliveries are handed over in crates that the driver takes back.",
    ]),
    ("bottle-deposit", "Container deposits", [
        "A 10 cent deposit applies to eligible drink containers.",
        "The deposit is shown as a separate line on your receipt.",
        "You can return containers at reverse vending machines in selected stores.",
        "Deposits on damaged drink containers are refunded in full.",
    ]),
    ("store-hours", "Store opening hours", [
        "Most stores are open from 7 am to 10 pm every day.",
        "Stores close at 6 pm on Christmas Eve.",
        "Stores are closed on Christmas Day and Good Friday.",
        "Store hours for your local store are shown in the app.",
    ]),
    ("quiet-hour", "Quiet hour", [
        "Every Tuesday from 10:30 am to 11:30 am is quiet hour.",
        "During quiet hour we dim the lights and turn off music.",
        "Quiet hour is designed for customers who prefer a calmer shop.",
        "Checkouts stay open as usual during quiet hour.",
    ]),
    ("account", "Your account", [
        "You can change your email address in account settings.",
        "Passwords must be at least 10 characters long.",
        "You can save up to five delivery addresses.",
        "Deleting your account removes your order history after 90 days.",
    ]),
    ("privacy", "Privacy", [
        "We never sell your personal information.",
        "You can download a copy of your data from account settings.",
        "Marketing emails can be turned off at any time.",
        "Shopping history is used to personalise offers only if you agree.",
    ]),
    ("app", "The Northstar app", [
        "The Northstar app is available for iPhone and Android.",
        "You can scan barcodes in store to check prices.",
        "The app shows which aisle each product is in.",
        "Shopping lists in the app are shared across your devices.",
    ]),
    ("pet-food", "Pet food", [
        "Pet food over 10 kg is delivered to the door, not left outside.",
        "Prescription pet food is not sold online.",
        "Northstar brand pet food has a satisfaction guarantee.",
        "Unopened pet food can be returned within 30 days.",
    ]),
    ("baby-products", "Baby products", [
        "Infant formula is limited to 4 tins per order.",
        "Baby products are packed separately from cleaning products.",
        "Nappies can be bought in bulk boxes online.",
        "Opened infant formula cannot be returned.",
    ]),
    ("bulk-orders", "Bulk and business orders", [
        "Orders of more than 50 of one item need 48 hours notice.",
        "Business customers can apply for a monthly account.",
        "Bulk orders over $1,000 get free delivery.",
        "Bulk orders can be collected from the store loading dock.",
    ]),
    ("scan-go", "Scan and go", [
        "Scan and go lets you scan items with the app as you shop.",
        "You pay in the app and show the receipt at the exit.",
        "Some trolleys are checked at random at the exit.",
        "Alcohol cannot be bought with scan and go.",
    ]),
    ("feedback", "Feedback and complaints", [
        "You can give feedback through the app or the website.",
        "We reply to complaints within two business days.",
        "Complaints that are not resolved can be escalated to a customer care manager.",
        "Our customer care team is available from 8 am to 8 pm.",
    ]),
]

# Questions: (question, page id, sentence index). Several phrasings per page,
# some sharing words with the page, some not.
ANSWERABLE = [
    ("how much is delivery", "delivery-fees", 0),
    ("is delivery free if i spend a lot", "delivery-fees", 1),
    ("what is the minimum order for free delivery", "delivery-fees", 1),
    ("do plus members pay for delivery", "delivery-fees", 2),
    ("can i get my groceries today", "delivery-times", 1),
    ("what time slots can i pick for delivery", "delivery-times", 0),
    ("will you tell me when the driver is close", "delivery-times", 3),
    ("i ordered at noon when will it arrive", "delivery-times", 2),
    ("what happens if i am not home for the delivery", "missed-delivery", 0),
    ("will the driver leave my frozen food at the door", "missed-delivery", 1),
    ("can i rebook a missed delivery", "missed-delivery", 2),
    ("is there a fee if i miss the delivery twice", "missed-delivery", 3),
    ("does click and collect cost anything", "click-collect", 0),
    ("how soon can i pick up my order", "click-collect", 1),
    ("what are the locker hours", "click-collect", 2),
    ("what if i forget to collect my order", "click-collect", 3),
    ("what if something i ordered is sold out", "substitutions", 0),
    ("can i stop you swapping my items", "substitutions", 1),
    ("will a replacement product cost more", "substitutions", 2),
    ("can i say no to a substitute", "substitutions", 3),
    ("how long do i have to return something", "returns", 0),
    ("can i return mouldy bread", "returns", 1),
    ("can i return shampoo i opened", "returns", 2),
    ("where can i return items", "returns", 3),
    ("where does my refund go", "refunds", 0),
    ("how long does a refund take to show on my card", "refunds", 1),
    ("is a refund to a gift card faster", "refunds", 2),
    ("do i get the delivery fee back", "refunds", 3),
    ("my eggs arrived broken what do i do", "damaged-items", 0),
    ("how do i report a missing item", "damaged-items", 1),
    ("should i send a picture of the damage", "damaged-items", 2),
    ("do i get my money back for damaged items", "damaged-items", 3),
    ("how much does northstar plus cost", "plus-membership", 0),
    ("what discount do plus members get", "plus-membership", 2),
    ("how do i cancel my membership", "plus-membership", 3),
    ("is there a free trial", "plus-trial", 0),
    ("can i have the trial twice", "plus-trial", 1),
    ("will i be charged after the trial", "plus-trial", 2),
    ("do you remind me before the trial ends", "plus-trial", 3),
    ("how many points do i get per dollar", "rewards-points", 0),
    ("how many points for a voucher", "rewards-points", 1),
    ("do my points expire", "rewards-points", 2),
    ("do i earn points on gift cards", "rewards-points", 3),
    ("can i put my rewards card on my phone", "rewards-card", 0),
    ("i lost my rewards card", "rewards-card", 1),
    ("will i lose my points with a new card", "rewards-card", 2),
    ("can my family share one rewards account", "rewards-card", 3),
    ("what values do gift cards come in", "gift-cards", 0),
    ("do gift cards expire", "gift-cards", 1),
    ("can i use a gift card online", "gift-cards", 2),
    ("can you replace a lost gift card", "gift-cards", 3),
    ("do you take amex", "payment-methods", 0),
    ("can i pay with paypal", "payment-methods", 1),
    ("can i pay cash for an online order", "payment-methods", 2),
    ("when is my card charged", "payment-methods", 3),
    ("do you price match", "price-match", 0),
    ("does the price match need the same size", "price-match", 1),
    ("can you match a clearance price", "price-match", 2),
    ("how do i ask for a price match", "price-match", 3),
    ("when do the specials start", "specials", 0),
    ("when do specials finish", "specials", 1),
    ("when is the catalogue published", "specials", 2),
    ("do online orders get the special price", "specials", 3),
    ("where can i find allergen information", "allergen-info", 0),
    ("are allergens highlighted on your own brand", "allergen-info", 1),
    ("could the bakery bread have nuts in it", "allergen-info", 2),
    ("do i still need to read the label", "allergen-info", 3),
    ("how do i spot gluten free products", "gluten-free", 0),
    ("is the gluten free bread made separately", "gluten-free", 1),
    ("can i search for only gluten free items", "gluten-free", 2),
    ("how much gluten is in gluten free food", "gluten-free", 3),
    ("do you charge for bags", "bags", 0),
    ("can i get my order without bags", "bags", 1),
    ("where can i recycle reusable bags", "bags", 2),
    ("what happens to the crates", "bags", 3),
    ("why is there a deposit on my drinks", "bottle-deposit", 0),
    ("where is the container deposit on the receipt", "bottle-deposit", 1),
    ("where can i return cans", "bottle-deposit", 2),
    ("what are your opening hours", "store-hours", 0),
    ("are you open on christmas eve", "store-hours", 1),
    ("are you open on good friday", "store-hours", 2),
    ("when is quiet hour", "quiet-hour", 0),
    ("what changes during quiet hour", "quiet-hour", 1),
    ("are checkouts open in quiet hour", "quiet-hour", 3),
    ("how do i change my email", "account", 0),
    ("how long does my password need to be", "account", 1),
    ("how many addresses can i save", "account", 2),
    ("what happens when i delete my account", "account", 3),
    ("do you sell my data", "privacy", 0),
    ("can i get a copy of my data", "privacy", 1),
    ("how do i stop marketing emails", "privacy", 2),
    ("is there an android app", "app", 0),
    ("can the app scan barcodes", "app", 1),
    ("can the app tell me which aisle", "app", 2),
    ("will my big bag of dog food be left outside", "pet-food", 0),
    ("can i buy prescription cat food online", "pet-food", 1),
    ("can i return unopened dog food", "pet-food", 3),
    ("how many tins of formula can i order", "baby-products", 0),
    ("can i buy nappies in bulk", "baby-products", 2),
    ("can i return opened formula", "baby-products", 3),
    ("how much notice do you need for a big order", "bulk-orders", 0),
    ("can my business get an account", "bulk-orders", 1),
    ("is delivery free for big orders", "bulk-orders", 2),
    ("how does scan and go work", "scan-go", 0),
    ("can i buy wine with scan and go", "scan-go", 3),
    ("how do i give feedback", "feedback", 0),
    ("how quickly do you reply to complaints", "feedback", 1),
    ("what hours is customer care open", "feedback", 3),
]

UNANSWERABLE = [
    "do you sell car tyres",
    "can i book a table in your cafe",
    "do you deliver to new zealand",
    "how much is a rewards credit card interest rate",
    "can i pay with bitcoin",
    "do you have a pharmacy in every store",
    "what is the ceo's name",
    "can i rent a carpet cleaner",
    "do you offer cooking classes",
    "is there parking at every store",
    "do you sell mobile phone plans",
    "can i order a birthday cake with a photo",
    "do you deliver on boxing day",
    "how do i become a supplier",
    "what are your job vacancies",
    "can i return a gift card for cash",
    "do you have halal certified meat",
    "how much is delivery to a remote area",
    "can i change my delivery window after ordering",
    "do you sell fresh flowers",
]


def main(here=Path(__file__).resolve().parent):
    with open(here / "helpdesk.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["page_id", "title", "sentence_no", "sentence"])
        for pid, title, sents in PAGES:
            for i, s in enumerate(sents):
                w.writerow([pid, title, i, s])
    pages = {pid: sents for pid, _, sents in PAGES}
    with open(here / "questions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "question", "page_id", "sentence_no", "answer"])
        for k, (q, pid, i) in enumerate(ANSWERABLE, 1):
            w.writerow([k, q, pid, i, pages[pid][i]])
        for k, q in enumerate(UNANSWERABLE, len(ANSWERABLE) + 1):
            w.writerow([k, q, "", "", ""])


if __name__ == "__main__":
    main()
