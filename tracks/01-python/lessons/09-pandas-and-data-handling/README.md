# 1.9 pandas and data handling

**Time:** about 3 hours. **Prerequisites:** 1.8.

**After this lesson you can:**

- Load a CSV and inspect it for problems
- Clean real data: duplicates, missing values, inconsistent text
- Summarize with `groupby` and combine tables with `merge`
- Avoid the mistakes that silently corrupt a dataset

## Why it matters

Before any model sees your data, someone has to look at it. Fine-tuning sets, evaluation sets, documents for a RAG index and logs of production traffic all arrive as messy tables: duplicated rows, missing fields, the same label spelled three ways. A model trained or evaluated on dirty data gives results that are wrong in ways no amount of prompt work will fix. pandas is the standard tool for finding and fixing those problems, and for the analysis that follows, such as "which category of question does our system fail on most?"

## Concept

### The two objects

A **DataFrame** is a table: named columns, each of one type, and a row index. A **Series** is one column. Each column is a NumPy-style array underneath, so everything from lesson 1.8 about vectorization applies.

```python
import pandas as pd

df = pd.read_csv("tickets.csv", parse_dates=["created_at"])
```

### Look before you touch

Always start here. These five lines find most problems:

```python
df.shape                       # (rows, columns)
df.head()                      # first rows
df.dtypes                      # is a number column stored as text?
df.isna().sum()                # missing values per column
df["category"].value_counts()  # distinct values: spot the misspellings
df.duplicated(subset="ticket_id").sum()
```

### Selecting

```python
df["text"]                               # one column -> Series
df[["ticket_id", "text"]]                # several columns -> DataFrame
df[df["priority"] == "high"]             # rows matching a condition
df[(df["priority"] == "high") & (df["category"] == "billing")]   # note & and the parentheses
df.loc[df["ticket_id"] == 4, "priority"] # rows by condition, column by name
df.iloc[0]                               # first row by position
```

Combine conditions with `&`, `|` and `~`, never `and`, `or`, `not`, and wrap each condition in parentheses.

### Cleaning

| Problem | Tool |
|---|---|
| Duplicate rows | `df.drop_duplicates(subset="ticket_id")` |
| Missing values you cannot use | `df.dropna(subset=["text"])` |
| Missing values with a sensible default | `df["priority"].fillna("normal")` |
| Inconsistent text | `df["category"].str.strip().str.lower()` |
| Wrong type | `pd.to_numeric(...)`, `pd.to_datetime(...)`, `.astype(...)` |

Missing values are `NaN`. Decide for each column what missing *means*. Here a missing priority means "default", so it is filled. A missing resolution time means "not resolved yet", which is information, so it stays missing. Filling it with 0 would say the ticket was resolved instantly and would drag down every average.

Add or replace columns with `assign`, which returns a new DataFrame and leaves the original alone:

```python
df = df.assign(category=df["category"].str.strip().str.lower())
```

### Split, apply, combine

`groupby` splits rows into groups by a column's values, applies a function to each group, and combines the results:

```python
df.groupby("priority")["resolution_hours"].agg(["count", "mean", "median"])
```

Aggregations skip missing values by default, so `count` here is the number of *resolved* tickets per priority.

### Joining tables

`merge` combines two tables on a shared key, like a SQL join.

| `how=` | Keeps |
|---|---|
| `"inner"` | Only rows whose key is in both tables |
| `"left"` | Every row of the left table; unmatched ones get `NaN` |
| `"outer"` | Every row of both |

The dangerous case is a key that is not unique on the side you thought was unique: every match multiplies rows, and your ticket counts are silently inflated. Pass `validate="many_to_one"` and pandas raises instead.

### Vectorized strings, not apply

`df["text"].str.len()`, `.str.contains(...)`, `.str.split()` operate on a whole column at once. `df.apply(function, axis=1)` calls a Python function per row and is typically one to two orders of magnitude slower. Reach for `apply` last.

## Build it from scratch

The lesson folder has a small, deliberately flawed dataset: [tickets.csv](tickets.csv), 11 rows of support tickets, and [customers.csv](customers.csv). Open the tickets file and find the five problems before reading on.

<details>
<summary>The five problems</summary>

Ticket 3 appears twice. Ticket 7 has no text. Ticket 4 has no priority. Categories are spelled `Billing`, ` technical ` and `Account` alongside their lowercase forms. Ticket 6 has no resolution time, which is not an error: it is unresolved.

</details>

[pandas_basics.py](pandas_basics.py) handles each one:

```python
def clean_tickets(df):
    df = df.drop_duplicates(subset="ticket_id")
    df = df.dropna(subset=["text"])
    df = df.assign(
        category=df["category"].str.strip().str.lower(),
        priority=df["priority"].fillna("normal"),
        text=df["text"].str.strip(),
    )
    return df.reset_index(drop=True)
```

Run it:

```bash
uv run python tracks/01-python/lessons/09-pandas-and-data-handling/pandas_basics.py
```

```
11 raw rows -> 9 clean rows

technical    4
billing      3
account      2

          count  mean  median
priority
high          3   4.0     4.0
normal        3  20.8    20.0
low           2  60.0    60.0
```

Without the cleaning step, `value_counts` reports six categories instead of three, and ticket 3 is counted twice. Note `count` is 3 for `normal` although four tickets have that priority: the unresolved one is skipped, as it should be.

The join attaches each customer's plan. Ticket 9 belongs to customer `c9`, who is not in the customers file. A left join keeps that ticket with a missing plan; an inner join would have dropped it without a word. [test_pandas_basics.py](test_pandas_basics.py) asserts both that it survives and that a duplicated customer makes the join raise.

## In production

- **File formats.** CSV is universal but slow and loses types. Parquet is columnar, compressed and typed; use it for anything large. JSON Lines (one JSON object per line) is the standard for LLM datasets: fine-tuning files, eval sets, batch requests.
- **Scale.** pandas holds everything in memory and uses one core. For data that does not fit, Polars and DuckDB are the usual next steps, with the same ideas.
- **Hugging Face `datasets`** is the standard container for training and evaluation data (Track 5); it converts to and from pandas.
- **Validation.** Check a DataFrame against a schema at pipeline boundaries, with Pydantic for records or `pandera` for frames.
- pandas 3 made copy-on-write the default, which removes most of the old "is this a view or a copy" confusion. Older tutorials warn about `SettingWithCopyWarning`; modern code using `assign` and `loc` avoids it.

## Pitfalls

- **Not looking at the data.** Every problem in this lesson is visible in thirty seconds with `value_counts` and `isna().sum()`.
- **Filling missing values with 0 or an empty string by reflex.** It changes the meaning. Decide per column.
- **A join that multiplies rows.** Check `len()` before and after every merge, and use `validate=`.
- **An inner join that drops rows.** Same check.
- **`and`/`or` in filters.** They raise an ambiguity error; use `&`/`|` with parentheses.
- **Row loops and `apply(axis=1)`.** Slow, and usually replaceable by a vectorized expression.
- **Leaking test data into training data.** Deduplicate *before* splitting, or the same example lands on both sides and your evaluation looks better than it is.
- **Modifying data in place across notebook cells.** Run cells out of order and the state is unknowable. Write functions that return new frames.

## Exercises

See [exercises.md](exercises.md). Solutions: [pandas_basics_solutions.py](pandas_basics_solutions.py).

## Quiz

1. Which two lines would you run first on an unfamiliar DataFrame to find data problems?
2. Why was the missing `resolution_hours` left as `NaN`?
3. What does a left join do with a row that has no match?
4. How can a merge increase the number of rows, and how do you guard against it?
5. Why must deduplication come before a train/test split?

<details>
<summary>Answers</summary>

1. `df.isna().sum()` and `value_counts()` on the categorical columns (plus `dtypes` and `duplicated`).
2. It means the ticket is unresolved. Any filled value would be false and would distort averages.
3. Keeps it, with `NaN` in the columns from the right table.
4. If the key is duplicated in the other table, each match produces a row. Use `validate=` and compare lengths.
5. Otherwise copies of the same example can land in both sets, which inflates evaluation scores.

</details>

## Interview questions

1. **You are handed a dataset to fine-tune a model on. What do you check first?** Size, schema and types, missing values, duplicates and near-duplicates, label distribution and consistency, text length distribution, leakage between splits, and a manual read of a random sample.
2. **Explain the join types and a bug each can cause.** Inner drops unmatched rows silently; left keeps them with nulls; any join multiplies rows when the key is not unique.
3. **How do you handle missing values?** It depends on why they are missing: drop, fill with a default, keep as missing, or add an indicator. Never fill without knowing the meaning.
4. **Why is `apply` with a Python function slow, and what do you use instead?** It runs the interpreter per row; use vectorized column operations, `.str` and `.dt` accessors, or NumPy.
5. **Your evaluation accuracy is suspiciously high. What data problems could cause it?** Duplicates across train and test, leakage of the label into the features, a test set that is not representative, or an easy majority class.
