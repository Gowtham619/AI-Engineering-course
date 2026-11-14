# 5.9 Distillation and synthetic data

**Time:** about 3 hours. **Prerequisites:** 5.6, 5.8. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Explain knowledge distillation and write its loss
- Generate a synthetic training set with a large model and filter it
- Say when synthetic data helps and how it goes wrong
- Explain model collapse

## Why it matters

Lesson 5.7 said small models became good partly because large models teach them. This lesson is how. There are two techniques, and in practice they are used together:

- **Distillation**: train a small "student" to imitate a large "teacher".
- **Synthetic data**: have a large model write the training examples.

For an AI engineer the second is the everyday one. You will rarely have ten thousand labelled examples of your task. You will often have fifty, plus access to a strong model that can write a thousand more. Whether those thousand help or hurt depends on how you generate and filter them, which is what this lesson measures.

## Concept

### Hard labels and soft labels

Ordinary training uses **hard labels**: the next token was ` fox`, so the target is 100% ` fox`.

A trained teacher knows more than that. After "once there was a", it gives eight animals about 12% each. That **soft label** tells the student that any of eight continuations was correct, something a hard label can only teach across many examples. One soft label carries the information of many hard ones.

### The distillation loss

Train the student to match the teacher's distribution:

```
loss = alpha × cross_entropy(student, true next token)
     + (1 - alpha) × T² × KL( softmax(teacher / T)  ‖  softmax(student / T) )
```

- **KL divergence** (lesson 3.7) measures how far the student's distribution is from the teacher's. It is zero when they are identical.
- **The temperature `T`** softens both distributions before comparing, as in lesson 5.6. A confident teacher puts 99% on one token and the rest is too small to learn from. Dividing the logits by `T = 2` or more raises the small probabilities, which hold the teacher's knowledge about which wrong answers are nearly right.
- **`T²`** keeps the size of the gradient about the same as `T` changes.
- **`alpha`** mixes in the ordinary loss on the true label, when one exists.

This form needs the teacher's logits, so the teacher must be a model you can run.

### Distilling from a model behind an API

Most of the time the teacher is a hosted model and you get only text. Then "distillation" means: collect the teacher's *outputs* and fine-tune the student on them with the ordinary loss. This is synthetic data generation. It is weaker per example than matching logits, and it works with any teacher. Check the provider's terms: some restrict using outputs to train competing models.

### Generating synthetic data

A workable recipe:

1. **Seed.** Start from real examples, however few. They define the task and its style.
2. **Generate with variety.** Vary topics, personas, lengths, difficulty and formats explicitly in the prompt. A single prompt asked a thousand times gives a thousand similar examples.
3. **Filter.** Remove examples that are invalid, wrong, duplicated or off-task. Use rules, a schema, a second model as judge, or all three.
4. **Check diversity.** Measure duplicates and repeated phrases. Compare the mix with real data.
5. **Evaluate on real data.** Always. A model trained on synthetic data and tested on synthetic data tells you nothing.

### What goes wrong

- **Errors are inherited.** The student learns the teacher's mistakes as faithfully as its strengths.
- **Narrowness.** Sampling at low temperature gives clean and repetitive data. The student learns the common cases and not the rare ones.
- **Noise.** Sampling at high temperature gives varied and often wrong data.
- **Model collapse.** Train a model on a model's output, then train the next on *its* output, and repeat. Each generation loses some of the original distribution and adds its own errors. Quality declines generation after generation. As more of the web becomes model-written, this is a practical concern for future training data.

## Build it from scratch

[distillation.py](distillation.py) sets up the usual situation: a strong teacher and a student with little real data.

- **Teacher**: lesson 5.3's GPT, 391,008 parameters, trained on 1,800 stories.
- **Student**: 84,288 parameters, about a fifth of the size.
- **Real data the student may use**: 150 stories.

```python
def distillation_loss(student_logits, teacher_logits, temperature=2.0):
    student = F.log_softmax(student_logits / temperature, dim=-1)
    teacher = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(student.flatten(0, -2), teacher.flatten(0, -2), reduction="batchmean") * temperature ** 2
```

Synthetic stories are sampled from the teacher in batches, starting each row from the end-of-story marker and keeping only complete stories.

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/09-distillation-and-synthetic-data/distillation.py
```

```
synthetic stories at temperature 1.0: 1500, of which valid 95.7%
synthetic stories at temperature 1.5: 1500, of which valid 48.9%

student trained on                    val loss  valid stories
(the teacher itself)                     0.473            99%
150 real stories                         1.058            90%
150 real + teacher's soft labels         0.529            97%
1,500 synthetic stories                  0.489            83%
1,500 synthetic + soft labels            0.469            97%
synthetic at temperature 1.5             0.546            45%
the same, invalid stories removed        0.547            90%
```

Validation loss is measured on real held-out stories. "Valid stories" is the share of the student's own generated stories that keep one name, the matching pronoun and one object.

Reading the rows:

- **150 real stories alone: 1.058.** The student overfits its small dataset, as in lesson 5.5.
- **The same 150 stories with soft labels: 0.529.** No new data. The teacher's distributions alone halve the loss, because each position now teaches all the acceptable continuations instead of one.
- **1,500 synthetic stories: 0.489.** The student has never seen most of the real corpus and nearly matches a teacher five times its size on it. But its valid rate is 83%, below the 90% of the student trained on real data. The synthetic set is 4.3% invalid stories, and the student learned from those as well.
- **Synthetic plus soft labels: 0.469 and 97%.** The best student, and by validation loss level with the teacher. Soft labels also correct for the bad synthetic stories: on an invalid story the teacher's distribution still points to the right token.
- **Temperature 1.5: 45% valid.** Half the training stories break the rules, and so do the student's.
- **Filtering the hot data: 90% valid.** Removing the invalid half restores quality. The loss is the same as unfiltered, 0.547. Filtering fixed what the student *does* without changing the number that is usually watched. That is the third time in this track that loss and behaviour have told different stories.

### How much synthetic data, and what happens over generations

From the solutions file. A learning curve, training the student on teacher-written stories only:

```
    100 stories: 1.221
    400 stories: 0.565
   1500 stories: 0.498
```

And model collapse. Each generation is a fresh full-size model trained only on 400 stories sampled from the generation before:

```
generation   valid stories   val loss on real stories
    0             96%              0.473
    1             71%              0.546
    2             52%              0.642
    3             37%              0.741
```

Three generations take the valid rate from 96% to 37%. Each model reproduces its parent's errors and adds its own, and nothing pulls it back toward the real distribution. Unfiltered model output fed back into training degrades quickly. The defences are the ones already listed: filter, and keep real data in the mix.

## In production

- **The common workflow.** Write 20 to 50 excellent examples by hand. Have a strong model generate a few thousand more with deliberate variety. Filter with rules and a judge model. Fine-tune a small model. Evaluate on a real, hand-checked test set.
- **Use the strongest affordable teacher** for generation. It runs once; the student runs forever.
- **Have the teacher explain.** Asking the teacher for its reasoning as well as its answer, and training the student on both, often helps the student on harder tasks.
- **Keep a human-verified test set that no model wrote.** It is the only way to know whether the synthetic data helped.
- **Record provenance.** Which model and prompt produced each example, and which filter passed it. You will need to regenerate.
- **Tools.** `distilabel` and similar libraries structure generate-and-filter pipelines. Hugging Face `transformers` supports logit distillation for open teachers.
- **Licences and terms.** Read the provider's terms on training with outputs, and the licence of any open teacher.

## Pitfalls

- **Evaluating on synthetic data.** It measures agreement with the teacher, not correctness.
- **No filter.** Measured above: 4.3% bad examples cost seven points of valid output.
- **One prompt, many samples.** Low diversity; the student learns a narrow slice.
- **Raising temperature for diversity without filtering.** Variety and errors arrive together.
- **Forgetting that the student inherits the teacher's biases and mistakes.**
- **Training on your own model's outputs repeatedly** without fresh real data.
- **Expecting the student to exceed the teacher.** On the teacher's own distribution it generally cannot. It can be cheaper, faster and nearly as good.

## Exercises

See [exercises.md](exercises.md). Solutions: [distillation_solutions.py](distillation_solutions.py).

## Quiz

1. What is a soft label, and why is it more informative than a hard one?
2. What does the temperature do in the distillation loss?
3. How do you distil from a model you can only call through an API?
4. Give two ways synthetic data can hurt.
5. In the experiment, filtering the hot data changed the valid rate from 45% to 90% and left the loss unchanged. What does that tell you?
6. What is model collapse?

<details>
<summary>Answers</summary>

1. The teacher's full probability distribution over the next token. It says which alternatives are also acceptable and how likely each is, not only which one occurred.
2. It softens both distributions so that small probabilities are large enough to learn from.
3. Generate outputs from it and fine-tune the student on them with the ordinary loss.
4. The student inherits the teacher's errors; low-diversity data makes it narrow; noisy data makes it wrong; repeated self-training degrades it.
5. Validation loss is insensitive to the errors that matter here. Measure behaviour directly.
6. Progressive loss of quality and diversity when models are trained on the outputs of earlier models over successive generations.

</details>

## Interview questions

1. **Explain knowledge distillation.** A student is trained to match a teacher's softened output distribution, usually combined with the true-label loss; temperature exposes the teacher's relative preferences among wrong answers.
2. **You have 50 labelled examples and need a classifier for 5 million requests a day. What do you do?** Generate diverse synthetic examples with a strong model seeded by the 50, filter them, fine-tune a small model, evaluate on real held-out data, and consider a cascade for uncertain cases.
3. **How do you make synthetic data diverse?** Vary attributes explicitly in the prompt, use many seeds and personas, sample at moderate temperature, deduplicate, and measure n-gram and topic diversity against real data.
4. **How do you check the quality of a synthetic dataset?** Rule and schema validation, a judge model, spot checks by people, duplicate and diversity statistics, and above all the downstream result on real test data.
5. **Why can a distilled student sometimes beat a same-size model trained on the original labels?** Soft labels carry more information per example and smooth out label noise.
6. **What is the risk of training on model-generated web text?** Model collapse: errors compound and rare content disappears across generations; mitigations are filtering, provenance tracking and retaining human-written data.
