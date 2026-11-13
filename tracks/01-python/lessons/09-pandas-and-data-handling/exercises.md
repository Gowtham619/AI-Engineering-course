# Exercises: 1.9 pandas and data handling

Use the cleaned tickets from the lesson. Solutions are in [pandas_basics_solutions.py](pandas_basics_solutions.py). No row loops.

## 1. Tickets per day

Write `tickets_per_day(df)` returning the number of tickets created on each calendar day. Hint: the `.dt` accessor on a datetime column, used as the `groupby` key.

## 2. A category by priority table

Write `category_priority_table(df)` returning a table of counts with categories as rows and priorities as columns. Combinations that never occur should show 0. Hint: `pd.crosstab`.

## 3. The slowest ticket in each category

Write `slowest_per_category(df)` returning, for each category, the ticket that took longest to resolve, with its ID and hours. Unresolved tickets must not win. Hint: `idxmax` gives the row label of each group's maximum.

## 4. A reproducible split

Write `train_test_split(df, test_fraction, seed)` returning two frames with no row in both. The same seed must always give the same split. Why does that matter for evaluating a model?

<details>
<summary>Answer</summary>

If the split changes between runs, so does the test set, and you cannot tell whether a score moved because the model changed or because the examples did. A fixed seed makes results comparable across experiments.

</details>

## 5. Tickets per plan

Join tickets to customers and write `plan_summary(joined)` returning, for each plan, the number of tickets and the mean resolution time, largest first. Label tickets from unknown customers as `"unknown"` so they are counted and visible.

By default `groupby` drops rows whose key is missing. What would the summary have hidden if you had not relabelled them?

<details>
<summary>Answer</summary>

Ticket 9 would have vanished from the table, and the totals would add up to 8 tickets instead of 9, with nothing to indicate a problem. Missing keys silently dropped by `groupby` are a common source of numbers that do not reconcile.

</details>

## 6. Stretch: build a labelled eval file

Using `to_prompt_records`, write the cleaned tickets to a JSON Lines file with fields `id`, `input` (the ticket text) and `expected` (the category). This is the format of a classification evaluation set. Then write a function that reads it back and returns a DataFrame, and test that the round trip preserves every row.
