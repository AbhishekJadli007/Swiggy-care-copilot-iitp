"""Generate the synthetic Swiggy-style care dataset. Run:  python src/generate_data.py
Writes data/raw/orders.csv, data/raw/tickets.csv, data/raw/policies.md (seed fixed)."""
import os
import numpy as np
import pandas as pd

SEED = 2604
rng = np.random.default_rng(SEED)
OUT = os.path.join("data", "raw")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- customers
N_CUST = 1200
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai",
          "Jaipur", "Lucknow", "Indore", "Coimbatore"]
CITY_P = [0.18, 0.17, 0.15, 0.12, 0.08, 0.07, 0.08, 0.06, 0.05, 0.04]
METRO = set(CITIES[:6])

ctype = rng.choice(3, size=N_CUST, p=[0.35, 0.25, 0.40])
orders90 = np.where(ctype == 0, rng.normal(14, 3, N_CUST),
           np.where(ctype == 1, rng.normal(5, 1.5, N_CUST), rng.normal(2, 1, N_CUST)))
aov = np.where(ctype == 0, rng.normal(280, 40, N_CUST),
      np.where(ctype == 1, rng.normal(750, 90, N_CUST), rng.normal(320, 50, N_CUST)))
tenure = np.where(ctype == 0, rng.normal(700, 200, N_CUST),
         np.where(ctype == 1, rng.normal(500, 150, N_CUST), rng.normal(60, 30, N_CUST)))
cust = pd.DataFrame({
    "customer_id": [f"C{i:04d}" for i in range(1, N_CUST + 1)],
    "city": rng.choice(CITIES, size=N_CUST, p=CITY_P),
    "customer_age": rng.integers(18, 66, N_CUST).astype(float),
    "customer_tenure_days": np.clip(tenure, 3, 1500).round().astype(int),
    "orders_last_90d": np.clip(orders90, 1, None).round().astype(int),
    "avg_order_value_inr": np.clip(aov, 120, None).round(0).astype(int),
})
cust["membership_level"] = np.where(cust.orders_last_90d >= 12, "Gold",
                            np.where(cust.orders_last_90d >= 4, "Silver", "Basic"))
cust.loc[rng.random(N_CUST) < 0.05, "customer_age"] = np.nan   # missing ages

# ------------------------------------------------------------------- orders
N_ORD = 4000
w = (cust.orders_last_90d + 1).to_numpy(float)
idx = rng.choice(N_CUST, size=N_ORD, p=w / w.sum())
o = cust.iloc[idx].reset_index(drop=True).copy()
o.insert(0, "order_id", [f"ORD{i:06d}" for i in range(1, N_ORD + 1)])
start = pd.Timestamp("2026-01-01")
o["order_date"] = (start + pd.to_timedelta(rng.integers(0, 181, N_ORD), unit="D")).strftime("%d-%m-%Y")
o["order_hour"] = rng.choice(np.arange(10, 24), size=N_ORD,
                             p=np.array([2, 4, 6, 4, 3, 3, 3, 4, 6, 9, 10, 8, 5, 3], float) / 70)
o["city_tier"] = np.where(o.city.isin(METRO), "Metro", "Tier-2")
o["cuisine_category"] = rng.choice(["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
                                   size=N_ORD, p=[0.24, 0.16, 0.2, 0.2, 0.08, 0.12])
o["payment_mode"] = rng.choice(["UPI", "Card", "Cash on Delivery", "Wallet"], size=N_ORD, p=[0.55, 0.18, 0.17, 0.10])
o["weather"] = rng.choice(["Clear", "Rain"], size=N_ORD, p=[0.8, 0.2])
o["items_count"] = np.clip(rng.poisson(2.6, N_ORD) + 1, 1, 9)
o["order_value_inr"] = (o.avg_order_value_inr * np.exp(rng.normal(0, 0.25, N_ORD))).round(0).astype(int)
out_rows = rng.choice(N_ORD, size=8, replace=False)
o.loc[out_rows, "order_value_inr"] = rng.integers(4500, 9000, 8)          # injected outliers
o["delivery_distance_km"] = np.clip(rng.gamma(3.0, 1.4, N_ORD), 0.4, 14).round(1)
o["promised_eta_min"] = (20 + 4 * o.delivery_distance_km + rng.normal(0, 3, N_ORD)).round().astype(int)
peak = o.order_hour.between(19, 22).to_numpy()
delay = (rng.normal(4, 7, N_ORD) + 11 * peak + 9 * (o.weather == "Rain").to_numpy()
         + 7 * (o.city_tier == "Tier-2").to_numpy())
delay = delay + (rng.random(N_ORD) < 0.07) * rng.exponential(35, N_ORD)
o["actual_delivery_min"] = (o.promised_eta_min + np.clip(delay, -6, None)).round().astype(int)
rating = np.clip(rng.normal(4.1, 0.5, N_ORD), 2.5, 5.0).round(1)
o["restaurant_rating"] = rating
o.loc[rng.random(N_ORD) < 0.04, "restaurant_rating"] = np.nan                # missing ratings

d = (o.actual_delivery_min - o.promised_eta_min).clip(lower=0).to_numpy()
logit = (-3.45 + 0.065 * d - 0.9 * (rating - 4.1) + 0.35 * (o.items_count >= 5).to_numpy()
         + 0.25 * (o.payment_mode == "Wallet").to_numpy() - 0.015 * np.minimum(o.customer_tenure_days, 400) / 40)
p = 1 / (1 + np.exp(-logit))
o["refund_requested"] = (rng.random(N_ORD) < p).astype(int)

cols = ["order_id", "customer_id", "order_date", "order_hour", "city", "city_tier", "cuisine_category",
        "membership_level", "payment_mode", "weather", "items_count", "order_value_inr",
        "delivery_distance_km", "promised_eta_min", "actual_delivery_min", "restaurant_rating",
        "customer_age", "customer_tenure_days", "orders_last_90d", "avg_order_value_inr", "refund_requested"]
o = o[cols]
dups = o.sample(80, random_state=SEED)                                       # 80 exact duplicate rows
o = pd.concat([o, dups]).sample(frac=1, random_state=SEED).reset_index(drop=True)
o.to_csv(os.path.join(OUT, "orders.csv"), index=False)

# ------------------------------------------------------------------ tickets
CATS = {
 "late_delivery": [
  "my order is very late, it was supposed to arrive {m} minutes ago",
  "food still has not reached me after waiting so long",
  "the delivery partner is taking forever and the tracker is stuck",
  "order delayed by almost an hour, nobody is updating me",
  "I have been waiting since {m} minutes beyond the promised time",
  "delivery time showed 30 minutes but it has already been much longer",
  "rider keeps circling and my order has not arrived yet",
  "why is my dinner so delayed, the eta keeps increasing"],
 "wrong_or_missing_item": [
  "one item is missing from my bag, I ordered {i} but it was not there",
  "you sent the wrong dish, I asked for {i} and received something else",
  "my {i} was not in the package at all",
  "received a different order, half of the items are not mine",
  "the {i} I paid for is missing in the delivery",
  "they packed the wrong item and forgot the extra side",
  "incomplete order delivered, the {i} is absent",
  "got paneer instead of chicken, wrong item delivered"],
 "payment_failure": [
  "money got debited from my account but the order was not confirmed",
  "payment failed twice and the amount was still deducted",
  "upi transaction stuck, the order shows unpaid but my bank charged me",
  "card was charged and the app says payment pending",
  "double payment taken for a single order",
  "transaction declined error but balance reduced",
  "the wallet payment did not go through yet money is gone",
  "paid {a} rupees online and no order was placed"],
 "refund_status": [
  "where is my refund, it has been {d} days since the cancellation",
  "I was promised a refund but nothing has come back to my account",
  "refund still not credited, please check the status",
  "cancelled my order last week and the money has not returned",
  "how many more days will the refund take to reflect",
  "waiting for my money back from a cancelled order",
  "refund shows processed but I have not received it in my bank",
  "please share the refund reference, amount not received"],
 "food_quality": [
  "the food was cold and tasted stale when it arrived",
  "found a hair in my {i}, this is unhygienic",
  "the {i} was spilled everywhere and the packing was leaking",
  "food quality was terrible, soggy and undercooked",
  "the biryani smelled bad and the rice was not fresh",
  "portion size was tiny and the taste was awful",
  "the {i} was burnt and inedible",
  "quality is bad, vegetables were rotten in the curry"],
 "app_or_account": [
  "the app crashes every time I open the cart",
  "cannot log in, the otp never arrives on my phone",
  "I want to change my registered mobile number",
  "the app keeps freezing on the payment page",
  "my account got locked after a password reset attempt",
  "kyc verification is stuck and I cannot continue",
  "the promo code field does not load and the screen goes blank",
  "unable to update my delivery address in the application"],
}
ITEMS = ["raita", "butter naan", "veg biryani", "masala dosa", "gulab jamun", "fried rice", "paneer tikka", "cold coffee"]
NOISE = ["thanks", "please help", "this is urgent", "very disappointed", "need a quick solution", "kindly resolve"]
cat_names = list(CATS)
rows = []
tid = 1
for c in cat_names:
    for _ in range(150):
        t = CATS[c][rng.integers(len(CATS[c]))].format(
            m=int(rng.integers(20, 90)), i=ITEMS[rng.integers(len(ITEMS))],
            a=int(rng.integers(150, 900)), d=int(rng.integers(3, 12)))
        if rng.random() < 0.25:                                              # cross-category distractor clause
            oc = cat_names[rng.integers(len(cat_names))]
            if oc != c:
                t += ", also " + CATS[oc][rng.integers(len(CATS[oc]))].split(",")[0].format(
                    m=30, i="item", a=300, d=5)
        if rng.random() < 0.5:
            t += ", " + NOISE[rng.integers(len(NOISE))]
        r = rng.random()
        if r < 0.10:
            t = t.upper()
        elif r < 0.22:
            t = t.capitalize() + "!!!"
        if rng.random() < 0.10:
            t += " order #ORD%06d" % int(rng.integers(1, N_ORD + 1))
        if rng.random() < 0.05:
            t += " https://help.example.com/t/%d" % int(rng.integers(1000, 9999))
        if rng.random() < 0.05:
            t += " @support #worstservice"
        rows.append((f"T{tid:04d}", f"ORD{int(rng.integers(1, N_ORD + 1)):06d}", t, c))
        tid += 1
tk = pd.DataFrame(rows, columns=["ticket_id", "order_id", "ticket_text", "category"])
tk = tk.sample(frac=1, random_state=SEED).reset_index(drop=True)
tk.to_csv(os.path.join(OUT, "tickets.csv"), index=False)

# ----------------------------------------------------------------- policies
POLICIES = """# Care Policy Handbook

## P01 - Late Delivery Compensation
When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers.

## P04 - Food Quality Complaints
Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review.

## P05 - Failed Payments with Amount Deducted
If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.

## P06 - Cash on Delivery Rules
Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.

## P07 - Order Cancellation
An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

## P08 - Promo Codes and Discounts
Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.

## P09 - Account and Mobile Number Changes
The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.

## P10 - App Problems
For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.

## P11 - Gold Membership Benefits
Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.

## P12 - Escalation
A ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection.
"""
with open(os.path.join(OUT, "policies.md"), "w", encoding="utf-8") as f:
    f.write(POLICIES)
print("orders", o.shape, "tickets", tk.shape)
