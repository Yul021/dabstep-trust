**Working Notes: Fee Calculation & Rule Matching**

**1. Fee Formula**
The fee for any given transaction is calculated using:
`Fee = fixed_amount + (rate * transaction_value / 10000)`
*   `fixed_amount`: Flat fee per transaction (in EUR).
*   `rate`: Variable rate (integer). Note the divisor is **10,000**, not 100.
*   `transaction_value`: The `eur_amount` from the transaction.
*   All monetary values are in EUR.

**2. Rule Matching Logic**
To determine the correct fee, you must match the transaction attributes against the rules in `fees.json`. A rule applies if **all** non-null conditions are met.

**Key Matching Criteria:**
*   **Card Scheme:** Match `card_scheme` in the transaction with the rule’s `card_scheme`.
*   **Account Type:** The merchant’s account type (R, D, H, F, S, O) must be in the rule’s `account_type` list.
*   **MCC:** The merchant’s `merchant_category_code` must be in the rule’s `merchant_category_code` list.
*   **ACI:** The transaction’s `aci` must be in the rule’s `aci` list.
*   **Credit/Debit:** The `is_credit` boolean in the transaction must match the rule’s `is_credit` boolean.
*   **Intracountry:** Defined as `issuing_country == acquirer_country`. The rule’s `intracountry` boolean must match this derived value.
    *   *Note:* The CSV has `ip_country` and `issuing_country`. `acquirer_country` is a column.
*   **Null Handling:** If a field in the rule is `null`, it acts as a wildcard (matches any value). E.g., `aci: null` matches A-G.

**3. Merchant-Level Aggregates (Critical Pitfall)**
Some fee rule conditions depend on **monthly aggregate metrics**, not individual transaction data. You must calculate these per merchant per natural month (1st to last day) before matching rules.

*   **Monthly Volume:** Sum of `eur_amount` for all transactions by a specific merchant in a calendar month.
    *   Match against rule’s `monthly_volume` range (e.g., "100k-1m").
    *   *Pitfall:* Do not use rolling 30-day windows. Use natural calendar months.
*   **Monthly Fraud Level:** Ratio of fraudulent volume to total monthly volume.
    *   Formula: `(Sum of eur_amount where has_fraudulent_dispute == True) / (Total Sum of eur_amount)` for that merchant and month.
    *   Convert to percentage and match against rule’s `monthly_fraud_level` range (e.g., "7.7%-8.3%").
    *   *Pitfall:* Use `has_fraudulent_dispute` for the numerator, not just `is_refused_by_adyen`. Dispute flags indicate fraud; refusals may be for other reasons.

**4. Capture Delay**
*   The rule specifies `capture_delay` (e.g., "immediate", "<3", "3-5", ">5", "manual").
*   The CSV does **not** explicitly contain capture timestamp or authorization timestamp, only `hour_of_day`, `minute_of_hour`, `day_of_year`, and `year`.
*   *Pitfall:* You **cannot** determine `capture_delay` from the provided `payments.csv` columns alone.
    *   *Assumption/Clarification:* If the question implies capture delay is known or derivable, check if external data is available. If not, this rule condition **cannot be evaluated** with current data.
    *   *Likely Scenario:* In many such datasets, `capture_delay` might be treated as a merchant setting or ignored if not provided. **However**, strictly based on the provided columns, this condition is **unmatchable**. If forced to answer, flag that `capture_delay` is missing from the transaction data, making specific fee rule matching impossible for rules that constrain this field.
    *   *Alternative:* Check if `fees.json` rules with `capture_delay` constraints are irrelevant for the specific question, or if the problem assumes a default. *Without external data, you must state that capture delay is unknown.*

**5. Summary of Steps to Answer Questions:**
1.  Group data by `merchant` and `year`, `month` (derived from `day_of_year` and `year`).
2.  Calculate **Monthly Volume** and **Monthly Fraud Level** for each merchant-month.
3.  For each transaction, determine **Intracountry** (`issuing_country == acquirer_country`).
4.  Find all applicable rules in `fees.json` where:
    *   `card_scheme` matches.
    *   `account_type` includes merchant's type.
    *   `merchant_category_code` includes merchant's MCC.
    *   `aci` matches (or is null).
    *   `is_credit` matches.
    *   `intracountry` matches derived value.
    *   `monthly_volume` range includes calculated merchant monthly volume.
    *   `monthly_fraud_level` range includes calculated merchant monthly fraud %.
    *   **CRITICAL:** If the rule has a non-null `capture_delay`, you cannot match it with current data. If multiple rules match (ignoring capture delay), there may be ambiguity. If only one rule matches after applying all *other* constraints, use it. If multiple remain, the data is insufficient to select one.
5.  Apply the fee formula from the matched rule.

**Pitfalls Recap:**
*   **Rate Divisor:** Divide by 10,000, not 100.
*   **Month Boundaries:** Natural months, not rolling 30 days.
*   **Fraud Definition:** Use `has_fraudulent_dispute` for fraud volume, not refusals.
*   **Intracountry:** Requires `issuing_country == acquirer_country`.
*   **Capture Delay:** **Missing from data.** Cannot be calculated from `payments.csv`. Flag this limitation.