# 8.2 Document ingestion

**Time:** about 3 hours. **Prerequisites:** 8.1. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Parse Markdown, HTML and text extracted from PDFs into clean, structured sections
- Remove boilerplate and repair what PDF extraction breaks
- Extract metadata that later stages use for filtering, freshness and citations
- Measure what ingestion quality is worth for retrieval and answers

## Why it matters

Everything downstream sees only what ingestion produces. A cookie banner indexed a thousand times, a table flattened into a string of numbers, a page header in the middle of a sentence, a word split by a hyphen: each becomes text that is retrieved, paid for and shown to the model. Ingestion is unglamorous, and in real projects it is often where most of the quality is won or lost: documents arrive as PDFs exported from slide decks, web pages full of navigation, spreadsheets, scans.

The aim is simple to state: turn every document into clean text with its **structure** (title, sections, tables) and **metadata** (source, date, product, permissions) intact.

## Concept

### What each format does to text

| Format | Typical damage |
|---|---|
| **HTML** | Navigation, banners, footers and scripts mixed with content; tables as nested tags |
| **PDF** | No real structure: text in drawing order; running headers and page numbers; words hyphenated across lines; columns interleaved; tables as aligned text; sometimes no text at all (scans) |
| **Office documents** | Usually good structure, available through their XML |
| **Scans and images** | Need OCR; errors in characters and layout |

### A parsing pipeline

1. **Extract** text with structure where the format has it: headings, paragraphs, tables, lists.
2. **Remove boilerplate**: navigation, footers, repeated headers, page numbers.
3. **Repair**: rejoin hyphenated words, fix encoding, normalize whitespace.
4. **Keep structure**: sections with their headings, tables as rows.
5. **Extract metadata**: title, source URL or path, last-updated date, product or department, language, access permissions.
6. **Deduplicate**: the same content in two formats or two versions.

### Tables

Tables carry many of the facts people ask about, and naive extraction destroys them. Keep each row together with its column headers. For retrieval, it often helps to also render rows as sentences that repeat the subject: "The weight of the Atlas tablet is 173 g." A row on its own, "| Weight | 173 g |", does not say which product it belongs to.

## Build it from scratch

The documentation set (lesson 8.1) publishes its 30 guides in three formats, ten each: clean Markdown, HTML with navigation, a cookie banner and a footer, and text extracted from a PDF with running headers, page numbers, words hyphenated across lines and a table flattened into space-aligned columns. A PDF guide, before parsing:

```
Example Devices Ltd - Atlas phone

SPECIFICATIONS
Property            Value
Weight              35 g
...
Page 1 of 3
...
The Atlas phone comes with a 12-month warranty that covers
manufacturing defects. Accidental damage is not cove-
red.
```

[ingestion.py](ingestion.py) has one parser per format, each returning a `Document` with a title, metadata and `(heading, body)` sections.

- **HTML** uses the standard library's `HTMLParser`, skipping `nav`, `footer`, `script` and the cookie banner, and turning `<tr>` rows into `| a | b |`.
- **PDF text** removes lines that repeat on several pages (running headers) and "Page n of m" lines, rejoins `cove-` + `red.`, treats ALL-CAPS lines as headings, and turns two-column space-aligned lines into table rows:

```python
repeated = {line for line, n in counts.items() if n >= 2 and not line.isupper()}     # running headers
if joined and joined[-1].endswith("-") and line and line[0].islower():               # a hyphenated word
    joined[-1] = joined[-1][:-1] + line
```

After parsing, the same PDF guide:

```
a PDF guide after parsing: title 'Terra tablet user guide', metadata {'format': 'pdf', 'updated': '2026-07-27', 'product': 'Terra tablet'}
  [Specifications] '| Property | Value |\n| Weight | 139 g |\n| Water resistance | IP67 |\n...'
  [Battery and charging] 'A full charge of the Terra tablet lasts about 18 hours of normal use. ...'
```

The tests check that all three parsers recover the same seven sections, the same title and the same metadata from the same guide.

### What ingestion is worth

The same chunker (fixed 400-character windows) on the raw files and on the parsed text, with single-fact questions grouped by the format their guide was published in:

```bash
uv run python tracks/08-retrieval-augmented-generation/lessons/02-document-ingestion/ingestion.py
```

```
ingestion                                  markdown             html              pdf
                                    recall  correct  recall  correct  recall  correct
raw files, fixed 400-character chunks    1.00     0.93    0.97     0.67    1.00     0.87
parsed, fixed 400-character chunks    1.00     1.00    1.00     1.00    1.00     1.00

what reaches the index:
  raw      120 chunks,  41,201 characters, 90 chunks containing markup, banners, footers or page furniture
  parsed    90 chunks,  29,666 characters, 0 chunks containing markup, banners, footers or page furniture
```

- **Three quarters of the raw chunks contain junk**, and the raw index is 39% larger: tokens paid for at every retrieval.
- **Answers improve for every format**, most for HTML (0.67 to 1.00). A caution on that number: the simulated reader cannot read a value out of `<td>Weight</td><td>173 g</td>`, and a strong real model often can. The *direction* is reliable, since markup and boilerplate cost tokens, dilute retrieval and confuse weaker models; the size of the HTML gap is a property of the simulator.
- **Retrieval recall is high even on raw text** here because the documents are short. On long, messy real documents, boilerplate does more damage to retrieval itself: it makes unrelated chunks look alike.

Chunking by section instead of fixed windows is lesson 8.3's subject, compared there at equal context budgets.

### Two more tools

From the solutions: **tables as sentences**,

```
The weight of the Atlas tablet is 173 g. The water resistance of the Atlas tablet is IP54. The price of the Atlas tablet is $213.
```

which changes retrieval dramatically: on the 36 specification questions, the right section ranks first 0.111 of the time for BM25 on the raw table and 1.000 on the sentences, and 0.278 against 0.944 for embeddings. A table row does not name its product; a sentence does. And **near-duplicate detection** with word 5-gram overlap, which finds a copy of a guide with a changed sentence (Jaccard 0.914) and nothing else.

## In production

- **Libraries.** `pypdf` and `pdfplumber` (PDF text and tables), PyMuPDF, `unstructured`, Docling and Marker (layout-aware parsing to Markdown), Beautiful Soup or `trafilatura` (HTML main-content extraction), `python-docx`. Try two on a sample of your real documents and read the output before choosing.
- **Vision models for hard documents.** Scanned or heavily formatted PDFs (slides, forms, multi-column layouts) are often best parsed by sending page images to a multimodal model and asking for Markdown (lesson 5.11). It costs more per page and handles layouts rule-based parsers cannot.
- **Keep the source.** Store the original file, its hash, the parser version and the extracted text. When the parser improves, you can re-ingest.
- **Metadata is a feature.** Dates power freshness ranking; products and departments power filters; permissions power access control (lesson 8.9); page numbers and URLs power citations.
- **Look at the output.** Sample parsed documents from every source and format, regularly. Most ingestion bugs are visible in seconds and invisible in metrics.

## Pitfalls

- **Indexing raw HTML or PDF text.**
- **Flattened tables** whose rows no longer say what they describe.
- **Running headers and footers** repeated in every chunk.
- **Losing section structure** that chunking and citations need.
- **Missing dates and sources**, so stale and current documents look the same.
- **Duplicates** that make answers cite two versions that disagree.
- **Assuming one parser fits all sources.** Measure per source.

## Exercises

See [exercises.md](exercises.md). Solutions: [ingestion_solutions.py](ingestion_solutions.py).

## Quiz

1. Name three things PDF extraction does to text.
2. How does the PDF parser recognise running headers?
3. Why render table rows as sentences?
4. What metadata would you extract, and what is each piece for?
5. Why does the HTML accuracy gain here overstate the effect for a strong model?
6. Why keep the original file and the parser version?

<details>
<summary>Answers</summary>

1. Running headers and page numbers mixed into the text; words hyphenated across lines; tables flattened into aligned text (also columns interleaved, reading order lost).
2. Lines that repeat on several pages and are not headings.
3. A row alone does not say what it describes; a sentence that names the subject is retrievable and self-contained.
4. Title and source (citations), date (freshness), product or department (filters), permissions (access control), language, format.
5. The simulated reader cannot read values inside HTML table markup; a strong model often can. Junk tokens and boilerplate still cost money and dilute retrieval.
6. To re-ingest when the parser improves, and to trace any answer back to exactly what was extracted.

</details>

## Interview questions

1. **How would you ingest 50,000 mixed PDFs, web pages and Word files for RAG?** A parser per format chosen by testing on samples, boilerplate removal, structure and table preservation, metadata extraction, deduplication, storing originals and parser versions, and a sampled human review.
2. **Your RAG system answers questions about tables badly. What do you check?** How tables were extracted; whether rows keep their headers and subject; whether chunks split tables; consider row-as-sentence rendering or a vision-based parser.
3. **How do you handle scanned documents?** OCR or a multimodal model that converts pages to Markdown; check quality on samples; flag low-confidence pages.
4. **Why does boilerplate hurt retrieval?** It adds the same text to many chunks, making unrelated chunks similar, wastes tokens, and can be retrieved in place of content.
5. **What metadata matters most for RAG?** Source and location for citations, dates for freshness, permissions for access control, and domain fields for filtering.
6. **How do you know ingestion is good enough?** Retrieval recall per source and format on a test set, junk-rate measurements, and regular reading of samples.
