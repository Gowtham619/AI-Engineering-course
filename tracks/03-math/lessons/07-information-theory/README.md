# 3.7 Information theory

**Time:** about 3 hours. **Prerequisites:** 3.5, 3.6.

**After this lesson you can:**

- Compute entropy, cross-entropy and KL divergence, and say what each measures
- Explain why cross-entropy is the loss function of language models
- Convert between loss, bits per token and perplexity
- Read a training curve in these terms

## Why it matters

The number on a language model's training curve is cross-entropy. The number on a language-modelling benchmark is perplexity. The term that knowledge distillation and RLHF-style training add to keep a model close to a reference is KL divergence. These three quantities are the measurement system of the whole field, and they are all the same idea seen from different angles: how surprised is a model by what actually happens?

## Concept

### Surprise

How much information does an event carry? Information theory answers with a single requirement: rare events are more informative than common ones. Learning that the sun rose tells you nothing. Learning that it snowed in July tells you a lot.

The **surprise** of an event with probability `p` is

```
−log₂ p      bits
```

| Probability | Surprise |
|---|---|
| 1 | 0 bits |
| 1/2 | 1 bit |
| 1/8 | 3 bits |
| 1/1024 | 10 bits |

One bit is the information in a fair coin flip. The logarithm makes surprise add up for independent events: two coin flips, probability 1/4, carry 2 bits.

### Entropy: average surprise

The **entropy** of a distribution is the surprise you should expect on average:

```
H(p) = −Σ pᵢ log₂ pᵢ
```

| Distribution | Entropy |
|---|---|
| Fair coin `[0.5, 0.5]` | 1 bit |
| Loaded coin `[0.9, 0.1]` | 0.47 bits |
| Certain `[1, 0]` | 0 bits |
| Four equally likely outcomes | 2 bits |

Entropy measures uncertainty. It is highest when every outcome is equally likely and zero when the outcome is certain. A uniform distribution over `n` outcomes has entropy `log₂ n`.

For a language model, the entropy of its next-token distribution says how unsure it is at that point: low after "The capital of France is", high after "My favourite food is".

### Cross-entropy: surprise under the wrong beliefs

Now suppose outcomes really follow distribution `p`, but you predict them with a different distribution `q`. Your average surprise is the **cross-entropy**:

```
H(p, q) = −Σ pᵢ log₂ qᵢ
```

The weights are the true frequencies `p`; the surprises come from your predictions `q`.

Worked example. The truth is `p = [0.5, 0.25, 0.25]`.

| Your prediction `q` | Cross-entropy |
|---|---|
| `[0.5, 0.25, 0.25]` (correct) | 1.5 bits |
| `[1/3, 1/3, 1/3]` (uniform) | 1.585 bits |
| `[0.1, 0.1, 0.8]` (badly wrong) | 2.57 bits |

Cross-entropy is smallest when `q` equals `p`, where it equals the entropy of `p`. Any wrong belief costs extra. And if `q` gives zero probability to something that actually happens, the cross-entropy is infinite: being certain and wrong is punished without limit.

### KL divergence: the extra cost

The **Kullback–Leibler divergence** is that extra cost: how many more bits you pay for believing `q` when the truth is `p`.

```
KL(p ‖ q) = H(p, q) − H(p)
```

For the uniform guess above: `1.585 − 1.5 = 0.085` bits. Properties:

- It is never negative, and zero only when `q = p`.
- It is **not symmetric**: `KL(p ‖ q)` differs from `KL(q ‖ p)`. It is a divergence, not a distance.

Since `H(p)` does not depend on the model, **minimizing cross-entropy and minimizing KL divergence from the data are the same thing**. Training pushes the model's distribution toward the data's.

### Why it is the loss function

In classification and language modelling, the "true distribution" for a single example is a one-hot vector: probability 1 on the token that actually came next, 0 on everything else. The cross-entropy sum collapses to a single term:

```
loss = −log q[correct token]
```

That is the entire loss of a language model: **the negative log of the probability it gave to the token that actually appeared**, averaged over every position in the training text.

| Probability given to the correct token | Loss (natural log) |
|---|---|
| 0.99 | 0.01 |
| 0.7 | 0.36 |
| 0.1 | 2.30 |
| 0.01 | 4.61 |

Confident and right costs almost nothing. Confident and wrong is very expensive. The loss therefore rewards putting probability on what happens *and* being honest about uncertainty.

Deep learning uses the natural logarithm, so losses are in **nats** rather than bits. One nat is about 1.44 bits. Nothing else changes.

### Perplexity

A loss of 3.2 nats is hard to interpret. **Perplexity** converts it into something intuitive:

```
perplexity = exp(mean loss in nats) = 2^(bits per token)
```

Perplexity is the model's **effective number of choices** per token: a perplexity of 20 means the model is, on average, as uncertain as if it were choosing uniformly among 20 equally likely tokens.

Check the extremes. A model that always gives the right token probability 1 has loss 0 and perplexity 1: no uncertainty. A model that guesses uniformly over a 50,000-token vocabulary has perplexity 50,000. So a freshly initialized language model starts with a loss near `ln(50,000) ≈ 10.8`, a useful sanity check: if your first training step reports something very different, something is wrong.

| Mean loss (nats) | Bits per token | Perplexity |
|---|---|---|
| 10.8 | 15.6 | 50,000 |
| 4.0 | 5.8 | 55 |
| 3.0 | 4.3 | 20 |
| 2.0 | 2.9 | 7.4 |

### Mutual information

**Mutual information** measures how many bits knowing one variable tells you about another. It is zero when they are independent and equals the entropy when one determines the other. Feature selection, decision trees and several retrieval and representation-learning objectives are built on it.

## Build it from scratch

[information_theory.py](information_theory.py), tested in [test_information_theory.py](test_information_theory.py). Every function is a few lines:

```python
def entropy(p):
    nonzero = p[p > 0]
    return float(-(nonzero * np.log2(nonzero)).sum())

def cross_entropy(p, q):
    mask = p > 0
    if (q[mask] == 0).any():
        return float("inf")
    return float(-(p[mask] * np.log2(q[mask])).sum())

def kl_divergence(p, q):
    return cross_entropy(p, q) - entropy(p)

def perplexity(token_probabilities):
    return float(np.exp(-np.mean(np.log(token_probabilities))))
```

The tests are the worked examples above, plus two properties checked on random distributions: KL divergence is never negative, and it is not symmetric.

`test_cross_entropy_loss` makes the connection explicit: the one-line classification loss equals the general formula with a one-hot target, after converting bits to nats.

`test_perplexity` confirms the interpretation: a model that assigns probability 1/50 to every correct token has a perplexity of exactly 50.

## In production

- `torch.nn.functional.cross_entropy` takes **logits**, not probabilities, and applies log-softmax internally for numerical stability. Passing probabilities to it is a common bug.
- Training dashboards plot loss in nats. Convert to perplexity in your head with `e^loss`: 2.0 is 7.4, 3.0 is 20.
- **Perplexity is only comparable** between models that use the same tokenizer and the same evaluation text. A model with larger tokens faces a harder prediction per token.
- Perplexity measures how well a model predicts text, not whether it is useful, truthful or follows instructions. Modern LLM evaluation relies on task-based measures (Track 6) far more.
- **KL divergence in training**: distillation trains a small model to match a large model's output distribution (lesson 5.9); policy-optimization methods penalize divergence from a reference model so that fine-tuning does not drift too far (lesson 5.10).
- **Label smoothing** softens the one-hot target so the model is not pushed toward total certainty; exercise 2 implements it.

## Pitfalls

- **Mixing bits and nats.** Know which logarithm produced a number before comparing.
- **`log(0)`.** A predicted probability of zero for something that happens gives infinite loss. Compute from logits, or clamp.
- **Comparing perplexities across tokenizers or datasets.**
- **Treating KL divergence as a distance.** It is asymmetric, and which direction you minimize changes the behaviour of the result.
- **Reading low loss as good behaviour.** A model can predict text well and still be wrong, unhelpful or unsafe.
- **Averaging over padding tokens.** In batched training, padded positions must be masked out of the loss or they distort it.

## Exercises

See [exercises.md](exercises.md). Solutions: [information_theory_solutions.py](information_theory_solutions.py).

## Quiz

1. How many bits of surprise does an event of probability 1/16 carry?
2. Which has higher entropy: `[0.5, 0.5]` or `[0.99, 0.01]`? Why?
3. When is cross-entropy `H(p, q)` at its minimum, and what does it equal there?
4. What is a language model's loss for one token, in words?
5. A model's mean loss is 2.3 nats. What is its perplexity, and what does that mean?
6. What loss should an untrained model with a 32,000-token vocabulary start at?

<details>
<summary>Answers</summary>

1. 4 bits.
2. `[0.5, 0.5]`: 1 bit against 0.08. The outcome is far less predictable.
3. When `q = p`, where it equals the entropy of `p`.
4. The negative log of the probability the model gave to the token that actually came next.
5. About 10. The model is as uncertain, on average, as if choosing among 10 equally likely tokens.
6. About `ln(32,000) ≈ 10.4` nats.

</details>

## Interview questions

1. **Why is cross-entropy used as the loss for classification and language modelling?** It is the negative log-likelihood of the data; minimizing it is maximum likelihood and equals minimizing KL divergence from the data distribution; it penalizes confident errors heavily and has a clean gradient with softmax.
2. **What is perplexity?** The exponential of the mean negative log-likelihood; the effective branching factor; its limits as a quality measure.
3. **Explain KL divergence and where it is used.** Expected extra surprise from using `q` instead of `p`; non-negative and asymmetric; distillation, variational methods, policy constraints in RLHF-style training.
4. **Your model's initial training loss is 14 with a 50,000-token vocabulary. Is anything wrong?** Yes: uniform guessing gives about 10.8, so a higher value suggests bad initialization or a bug in the loss, such as summing instead of averaging.
5. **Two models report perplexities of 12 and 15. Which is better?** You cannot say without knowing they share a tokenizer and evaluation set; and lower perplexity does not guarantee better task performance.
