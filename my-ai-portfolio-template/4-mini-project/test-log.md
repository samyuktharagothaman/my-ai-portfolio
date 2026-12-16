# Test log

Tests were not run because the user explicitly requested that neither the app nor
any tests be run. The cases below are prepared for manual execution; statuses are
intentionally recorded as **NOT RUN**, not as pass or fail.

| # | Input / scenario | Expected result | Status |
|---|---|---|---|
| 1 | Bundled `data/inventory.csv` sample | Preview loads; flagged rows show calculated days and whole-unit reorder quantities | NOT RUN |
| 2 | Valid row with stock below lead-time demand | Row is flagged; quantity is `ceil(avg_daily_sales * lead_time_days - stock_on_hand)` | NOT RUN |
| 3 | Valid row with stock exactly equal to lead-time demand | Row is not flagged because the condition is strictly less than lead time | NOT RUN |
| 4 | Positive stock and zero average daily sales | Days of stock is shown as “No sales”; row is not flagged | NOT RUN |
| 5 | Negative stock on one row and valid rows remain | A data-error message identifies the issue; negative-stock row is excluded | NOT RUN |
| 6 | CSV missing `supplier` or another required column | Clear missing-column error; calculations do not proceed | NOT RUN |
| 7 | Empty CSV file | Clear file-read error; no calculations proceed | NOT RUN |
| 8 | CSV with headers and no data rows | Clear empty-inventory error | NOT RUN |
| 9 | Nonnumeric stock, sales, or lead-time value | Invalid row is excluded and the remaining valid data is processed | NOT RUN |
| 10 | Two suppliers both have flagged items | Each email JSON contains only its own supplier and that supplier's exact SKU quantities | NOT RUN |

## Prompt change and re-test

One prompt change was made: the supplier-email prompt now forbids generated SKUs
and quantities; the app inserts those values from the pandas reorder results into
the final draft. This is intended to prevent an AI draft from changing exact order
quantities. The requested re-test was **not run**, so whether this change helped
has not been established.
