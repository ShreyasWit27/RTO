"""Synthetic D2C / E-Commerce RTO Dataset Generator.

NOTE: This module generates a SYNTHETIC dataset for portfolio, educational,
and prototyping purposes. It models realistic Indian D2C e-commerce return-to-origin
(RTO) behavioral dynamics rather than real customer transactions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    COURIER_PARTNERS,
    DATASET_ROWS,
    LOCATION_TIERS,
    ORDER_DAYS,
    PAYMENT_METHODS,
    PRODUCT_CATEGORIES,
    RANDOM_STATE,
    RAW_COLUMNS,
    RAW_DATASET_PATH,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_synthetic_rto_dataset(
    n_rows: int = DATASET_ROWS,
    random_state: int = RANDOM_STATE,
    save_path: str | None = None,
) -> pd.DataFrame:
    """Generate a realistic synthetic e-commerce order dataset with RTO targets.

    Parameters
    ----------
    n_rows : int
        Number of unique order records to generate (default 6500).
    random_state : int
        Seed for reproducible generation.
    save_path : str | None
        Optional CSV output path. If None, uses config.RAW_DATASET_PATH when
        called via CLI; pass a Path/str or omit saving when generating in memory.
    """
    rng = np.random.default_rng(random_state)

    # 1. Unique Order IDs
    order_ids = [f"ORD-{100001 + i}" for i in range(n_rows)]

    # 2. Customer Locations & Pincodes
    cities = list(LOCATION_TIERS.keys())
    city_weights = np.array(
        [
            0.10, 0.09, 0.08, 0.06, 0.05, 0.05, 0.04, 0.04,  # Tier-1 (51%)
            0.05, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04,        # Tier-2 (29%)
            0.04, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02,        # Tier-3 (20%)
        ]
    )
    city_weights = city_weights / city_weights.sum()
    customer_locations = rng.choice(cities, size=n_rows, p=city_weights)

    location_tiers = np.array([LOCATION_TIERS[c][0] for c in customer_locations])
    pincodes = np.array(
        [
            f"{LOCATION_TIERS[c][1]}{rng.integers(1, 999):03d}"
            for c in customer_locations
        ]
    )

    # 3. Customer Age
    customer_age = np.clip(rng.normal(loc=30.5, scale=8.5, size=n_rows), 18, 68)
    customer_age = np.round(customer_age).astype(float)

    # 4. Product Category & Product Price
    cat_probs = [0.28, 0.14, 0.12, 0.18, 0.12, 0.09, 0.07]
    product_categories = rng.choice(PRODUCT_CATEGORIES, size=n_rows, p=cat_probs)

    price_params = {
        "Fashion & Apparel": (7.05, 0.48, 399, 5999),
        "Footwear": (7.35, 0.45, 599, 7999),
        "Electronics": (8.10, 0.65, 899, 24999),
        "Beauty & Personal Care": (6.65, 0.45, 249, 2999),
        "Home & Kitchen": (7.25, 0.52, 399, 8999),
        "Health & Wellness": (6.95, 0.42, 349, 4499),
        "Accessories & Jewelry": (6.80, 0.55, 249, 5499),
    }
    product_price = np.zeros(n_rows, dtype=float)
    for cat, (mu, sigma, low, high) in price_params.items():
        mask = product_categories == cat
        sampled = rng.lognormal(mean=mu, sigma=sigma, size=mask.sum())
        product_price[mask] = np.round(np.clip(sampled, low, high), 2)

    # 5. Payment Method (COD is ~44% of D2C orders)
    pay_probs = [0.44, 0.31, 0.10, 0.07, 0.03, 0.05]
    payment_methods = rng.choice(PAYMENT_METHODS, size=n_rows, p=pay_probs)

    # 6. Order History (consistent Is_First_Order, Previous_Orders, Previous_RTO_Count)
    is_first_order = rng.binomial(n=1, p=0.35, size=n_rows)
    previous_orders = np.zeros(n_rows, dtype=int)
    repeat_mask = is_first_order == 0
    previous_orders[repeat_mask] = np.clip(
        rng.negative_binomial(n=2, p=0.32, size=repeat_mask.sum()) + 1,
        1,
        28,
    )

    # Latent customer reliability affects both Previous_RTO_Count and Customer_Rating
    latent_unreliability = rng.beta(a=1.4, b=6.0, size=n_rows)
    previous_rto_count = np.zeros(n_rows, dtype=int)
    previous_rto_count[repeat_mask] = rng.binomial(
        n=previous_orders[repeat_mask],
        p=np.clip(latent_unreliability[repeat_mask] * 1.15, 0.02, 0.85),
    )

    # Customer Rating inversely correlated with historical RTO rate
    prev_rto_rate = np.where(
        previous_orders > 0,
        previous_rto_count / np.maximum(previous_orders, 1),
        0.08,
    )
    rating_mean = 4.35 - 1.85 * prev_rto_rate - 0.15 * is_first_order
    customer_rating = np.clip(
        rating_mean + rng.normal(0.0, 0.48, size=n_rows), 1.0, 5.0
    )
    customer_rating = np.round(customer_rating, 1)

    # 7. Delivery Distance by Location Tier
    delivery_distance = np.zeros(n_rows, dtype=float)
    tier_dist = {
        "Tier-1": (210, 140, 15, 750),
        "Tier-2": (620, 260, 120, 1450),
        "Tier-3": (1180, 380, 350, 2450),
    }
    for tier, (mean_d, std_d, min_d, max_d) in tier_dist.items():
        mask = location_tiers == tier
        delivery_distance[mask] = np.round(
            np.clip(rng.normal(mean_d, std_d, size=mask.sum()), min_d, max_d), 1
        )

    # 8. Quantity, Shipping Charges, and Order Value
    quantities = rng.choice([1, 2, 3], size=n_rows, p=[0.80, 0.15, 0.05])
    subtotal = product_price * quantities
    base_shipping = np.where(
        (subtotal >= 1200) & (payment_methods != "COD"),
        0.0,
        45.0 + 0.035 * delivery_distance + rng.normal(0, 10, size=n_rows),
    )
    cod_surcharge = np.where(payment_methods == "COD", 49.0, 0.0)
    shipping_charges = np.round(
        np.clip(base_shipping + cod_surcharge, 0.0, 299.0), 2
    )
    # Occasional promotional discount on prepaid orders
    discount = np.where(
        payment_methods != "COD",
        np.round(subtotal * rng.uniform(0.0, 0.08, size=n_rows), 2),
        0.0,
    )
    order_value = np.round(
        np.maximum(subtotal + shipping_charges - discount, product_price), 2
    )

    # 9. Temporal & Courier Attributes
    day_probs = [0.13, 0.13, 0.14, 0.14, 0.15, 0.16, 0.15]
    order_days = rng.choice(ORDER_DAYS, size=n_rows, p=day_probs)
    month_probs = np.array(
        [0.07, 0.07, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.09, 0.11, 0.11, 0.07]
    )
    month_probs = month_probs / month_probs.sum()
    order_months = rng.choice(np.arange(1, 13), size=n_rows, p=month_probs)

    courier_probs = [0.28, 0.18, 0.16, 0.19, 0.11, 0.08]
    courier_partners = rng.choice(COURIER_PARTNERS, size=n_rows, p=courier_probs)

    # 10. Structural Probabilistic RTO Generation (Non-random, realistic)
    cat_log_odds = {
        "Fashion & Apparel": 0.42,
        "Footwear": 0.48,
        "Accessories & Jewelry": 0.20,
        "Electronics": 0.05,
        "Beauty & Personal Care": -0.18,
        "Home & Kitchen": -0.22,
        "Health & Wellness": -0.35,
    }
    tier_log_odds = {"Tier-1": -0.22, "Tier-2": 0.22, "Tier-3": 0.58}
    courier_log_odds = {
        "BlueDart": -0.25,
        "Delhivery": -0.12,
        "Xpressbees": 0.05,
        "Ecom Express": 0.14,
        "DTDC": 0.18,
        "Shadowfax": 0.24,
    }

    is_cod = (payment_methods == "COD").astype(float)
    is_weekend = np.isin(order_days, ["Saturday", "Sunday"]).astype(float)
    is_peak_month = np.isin(order_months, [10, 11]).astype(float)

    log_odds = (
        -3.30
        + 1.38 * is_cod
        + 1.95 * prev_rto_rate
        + 0.36 * np.minimum(previous_rto_count, 4)
        + 0.52 * is_first_order
        - 0.44 * (customer_rating - 3.8)
        + np.array([cat_log_odds[c] for c in product_categories])
        + np.array([tier_log_odds[t] for t in location_tiers])
        + np.array([courier_log_odds[p] for p in courier_partners])
        + 0.00048 * (delivery_distance - 550.0)
        + 0.0038 * shipping_charges
        + np.where((is_cod == 1) & (order_value > 3000), 0.52, 0.0)
        + np.where((is_cod == 1) & (order_value > 6000), 0.42, 0.0)
        + np.where(customer_age < 24, 0.24, np.where(customer_age >= 35, -0.16, 0.0))
        + 0.20 * is_weekend
        + 0.24 * is_peak_month
        + rng.normal(0.0, 0.52, size=n_rows)
    )
    rto_prob = _sigmoid(log_odds)
    rto_target = rng.binomial(n=1, p=rto_prob, size=n_rows)

    # 11. Post-Shipment Columns (EXCLUDED from ML prediction to prevent leakage)
    delivery_attempts = np.where(
        rto_target == 1,
        rng.choice([1, 2, 3, 4], size=n_rows, p=[0.12, 0.36, 0.42, 0.10]),
        rng.choice([1, 2, 3], size=n_rows, p=[0.81, 0.16, 0.03]),
    )
    order_status = np.where(
        rto_target == 0,
        "Delivered",
        rng.choice(
            ["RTO Delivered", "RTO In-Transit", "RTO Initiated"],
            size=n_rows,
            p=[0.78, 0.14, 0.08],
        ),
    )

    df = pd.DataFrame(
        {
            "Order_ID": order_ids,
            "Customer_Age": customer_age,
            "Customer_Location": customer_locations,
            "Product_Category": product_categories,
            "Order_Value": order_value,
            "Payment_Method": payment_methods,
            "Delivery_Pincode": pincodes,
            "Previous_Orders": previous_orders,
            "Previous_RTO_Count": previous_rto_count,
            "Customer_Rating": customer_rating,
            "Shipping_Charges": shipping_charges,
            "Delivery_Distance": delivery_distance,
            "Order_Day": order_days,
            "Order_Month": order_months,
            "Is_First_Order": is_first_order,
            "Product_Price": product_price,
            "Courier_Partner": courier_partners,
            "Delivery_Attempts": delivery_attempts,
            "Order_Status": order_status,
            "RTO": rto_target,
        }
    )[RAW_COLUMNS]

    # 12. Inject small realistic missing values (~1.5% - 2.5% in selected cols)
    missing_rates = {
        "Customer_Age": 0.022,
        "Customer_Rating": 0.028,
        "Delivery_Distance": 0.015,
        "Shipping_Charges": 0.012,
        "Courier_Partner": 0.010,
        "Delivery_Pincode": 0.010,
    }
    for col, rate in missing_rates.items():
        mask = rng.random(n_rows) < rate
        df.loc[mask, col] = np.nan

    if save_path is not None:
        out_path = str(save_path)
        from pathlib import Path

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


if __name__ == "__main__":
    generated = generate_synthetic_rto_dataset(save_path=str(RAW_DATASET_PATH))
    rto_rate = generated["RTO"].mean() * 100
    print(
        f"Generated synthetic dataset at {RAW_DATASET_PATH} "
        f"with shape {generated.shape}, RTO rate: {rto_rate:.2f}%"
    )
