# Exercises: 8.2 Document ingestion

Solutions are in [ingestion_solutions.py](ingestion_solutions.py).

## 0. By hand

Clean this text extracted from a PDF, and list each rule you applied.

```
Acme Corp - Router X1                     
NETWORK SETTINGS
To change the admin password, open the set-
tings page and choose Security.
Property        Value
Default IP      192.168.0.1
Page 4 of 12
Acme Corp - Router X1
```

<details>
<summary>Answer</summary>

Drop the repeated header "Acme Corp - Router X1" (it appears twice) and "Page 4 of 12"; rejoin "set-" + "tings"; treat "NETWORK SETTINGS" as a heading; turn the two aligned lines into table rows. Result: a section "Network settings" containing "To change the admin password, open the settings page and choose Security." and `| Property | Value |`, `| Default IP | 192.168.0.1 |`.

</details>

## 1. Tables as sentences

Write `table_to_sentences(product, body)`. Index the specification tables both ways and measure top-1 retrieval of specification questions (weight, water resistance, price) with BM25 only and with embeddings only. Which gains more, and why?

<details>
<summary>Answer</summary>

Both gain enormously. On the 36 specification questions, the supporting section ranked first 0.111 of the time with BM25 on the table and 1.000 on the sentences; with embeddings, 0.278 and 0.944. Each sentence repeats the product name, so the specification chunk now matches the product in the question as strongly as the prose sections do, and its wording ("the weight of the X is") is close to the question's. Before measuring, it is tempting to predict that only embeddings would benefit: measure.

</details>

## 2. Near-duplicates

Write `near_duplicates(docs, threshold)` with word 5-gram Jaccard similarity. Make an "old version" of a guide with one changed fact and check it is detected. What should the pipeline do with the pair?

<details>
<summary>Answer</summary>

Keep the newer version (by the `updated` metadata) and drop or archive the older one, or index both with versions and filter to the latest at query time. Never let both answer, or the model will cite two contradicting values.

</details>

## 3. A parser bug hunt

Change `Guide.pdf_text` to hyphenate a word that starts with a capital letter after the break (for example a product name). Does `parse_pdf_text` rejoin it? Should it? Write the test you would add.

## 4. Freshness metadata

Add a second version of three guides with an older `updated` date and different warranty values. Make the retriever prefer the newest version of each guide, and show the answers change accordingly.

## 5. Junk rate per source

Write a function that reports, per source format, the share of chunks containing markup, banners or page furniture. Run it before and after parsing. Which source would you prioritize fixing in a real system, and why?

## 6. Stretch: a real PDF

With the user's agreement to installing `pypdf`, generate a real PDF of one guide (for example with `reportlab`, also with agreement), extract its text with `pypdf`, and run `parse_pdf_text` on it. What breaks that the simulated PDF text did not show?
