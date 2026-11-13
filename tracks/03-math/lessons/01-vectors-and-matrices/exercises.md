# Exercises: 3.1 Vectors and matrices

Solutions are in [vectors_matrices_solutions.py](vectors_matrices_solutions.py).

## 0. By hand

Do these on paper, then check with NumPy.

1. For `a = [1, 2, 2]` and `b = [2, 0, 1]`: the dot product, both norms, and the cosine similarity.
2. `[[1, 2], [0, 1]] @ [[3, 1], [1, 2]]`.
3. The same two matrices multiplied in the other order. Are the results equal?

<details>
<summary>Answers</summary>

1. Dot product 4; norms 3 and √5 ≈ 2.236; cosine 4 / (3 × 2.236) ≈ 0.596.
2. `[[5, 5], [1, 2]]`.
3. `[[3, 7], [1, 4]]`. Not equal: matrix multiplication is not commutative.

</details>

## 1. Shape rule

Write `output_shape(a_shape, b_shape)` returning the shape of `a @ b`, or `None` if the multiplication is impossible. Then, without running code, give the shape after each step of: an input of shape `(4, 16)`, a layer `(16, 64)`, a layer `(64, 64)`, a layer `(64, 10)`.

## 2. Nearest by cosine

Write `most_similar(query, vectors, k)` returning the indices of the `k` rows of `vectors` most similar to `query` by cosine similarity. Normalize, then use one matrix-vector product.

## 3. Analogies

Word embeddings famously satisfy relations such as king − man + woman ≈ queen: a direction in the space corresponds to a concept. Write `analogy(a, b, c)` returning the vector that is to `c` what `b` is to `a`. What does "subtracting man and adding woman" do geometrically?

<details>
<summary>Answer</summary>

`b − a` is the displacement from one word to the other, a direction that encodes whatever differs between them. Adding it to `c` moves `c` the same distance in the same direction.

</details>

## 4. Count parameters

Write `parameter_count(layer_sizes)` for a fully connected network, counting weights and biases: `[784, 128, 10]` has `784 × 128 + 128 + 128 × 10 + 10`. Then estimate, in your head, the parameters in one `4096 × 4096` weight matrix, and how many such matrices a model with 7 billion parameters could hold.

<details>
<summary>Answer</summary>

4,096² ≈ 16.8 million. Seven billion divided by that is about 417 matrices. Large models are made of a few hundred to a few thousand large matrices.

</details>

## 5. Remove a direction

Write `remove_direction(vectors, direction)` that subtracts from every row its projection onto `direction`, so the result has no component along it. Verify that every resulting row has a dot product of zero with the direction. This operation is used to remove an unwanted concept from embeddings, and in interpretability research to switch off a feature inside a model.

## 6. Stretch: see a transformation

Plot the unit square's four corners, apply `rotation(30)`, `scaling(2, 0.5)` and their two products in each order, and plot the results. Describe each matrix's effect in a sentence.
