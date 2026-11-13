# Exercises: 4.10 Word embeddings

Solutions are in [word_embeddings_solutions.py](word_embeddings_solutions.py).

## 0. By hand

1. List every (centre, context) pair for the sentence "we eat fresh bread" with a window of 1.
2. Three words have two-dimensional vectors: `king = [3, 4]`, `man = [1, 0]`, `woman = [1, 2]`. Compute `king − man + woman`. If `queen = [3, 6]` and `prince = [3, 3]`, which is nearer by Euclidean distance?
3. In a corpus of 10,000 word pairs, "cat" appears in 200, "fur" in 100, and they appear together in 20. Compute their PMI using natural logarithms. (`ln 10 ≈ 2.30`.)

<details>
<summary>Answers</summary>

1. (we, eat), (eat, we), (eat, fresh), (fresh, eat), (fresh, bread), (bread, fresh).
2. `[3, 4] − [1, 0] + [1, 2] = [3, 6]`, which is exactly `queen`; `prince` is 3 away.
3. `P(cat, fur) = 0.002`, `P(cat) = 0.02`, `P(fur) = 0.01`. PMI = `ln(0.002 / 0.0002) = ln 10 ≈ 2.30`. They co-occur ten times more often than chance would predict.

</details>

## 1. Score the analogies

Write `analogy_accuracy(emb, analogies)` returning the share of `(a, b, c, expected)` analogies answered correctly. Write eight analogies for the lesson's corpus and score both methods. Then retrain skip-gram on 500 sentences instead of 12,000. What happens to the score?

## 2. Sentence vectors

Write `sentence_vector(emb, sentence)` as the average of the word vectors, and `most_similar_sentence(emb, query, candidates)`. Check that a sentence about a cat retrieves the sentence about a dog and rabbit, not the one about a king. Then compare the vectors of "the dog chases the cat" and "the cat chases the dog". What does the result tell you about this method?

<details>
<summary>Answer</summary>

The two vectors are identical: an average does not depend on order. The sentences mean opposite things. Averaging captures the topic and loses the structure, which is why it serves as a baseline for retrieval by topic and fails on anything that depends on who did what to whom.

</details>

## 3. Find a concept direction

Write `concept_direction(emb, pairs)`: the average of the difference vectors for word pairs such as `(man, woman)` and `(boy, girl)`, normalized. Write `projection(emb, word, direction)`. Build the direction from the two common-people pairs only, then project `king`, `queen`, `prince`, `princess`, `cat` and `bread` onto it. Do the royal words, which you did not use, separate correctly?

## 4. Remove a direction

Write `remove_direction(emb, direction)` returning new embeddings with that direction projected out of every vector (lesson 3.1, exercise 5). After removing the gender direction, what happens to the similarity of `king` and `queen`? Do animals still cluster? This is the basis of one family of embedding-debiasing methods. What are its limits?

<details>
<summary>Answer</summary>

`king` and `queen` become more similar, since the main thing separating them is gone, and unrelated structure survives. The limit is that a concept is rarely confined to one direction. Removing the most obvious direction leaves the information recoverable from others, which research has shown for gender bias in real embeddings: the bias is reduced on the test that was optimized and persists elsewhere.

</details>

## 5. Window size

Retrain with windows of 1, 2 and 5. For each, list the three nearest neighbours of `king` and of `wears`. A small window tends to group words that can replace each other grammatically; a large one groups words on the same topic. Do you see that here?

## 6. Stretch: real text

Train skip-gram on a few megabytes of real text of your choice, lowercased and split on whitespace, with words occurring fewer than five times removed. Inspect nearest neighbours for ten words. Find one neighbour list that makes sense and one that shows the model picked up something you would not want in a product.
