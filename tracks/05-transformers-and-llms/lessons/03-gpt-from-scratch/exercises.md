# Exercises: 5.3 GPT from scratch

Solutions are in [gpt_training_solutions.py](gpt_training_solutions.py).

## 0. By hand

1. A model has a vocabulary of 512 and has not been trained. What loss do you expect, and why?
2. A batch has shape `(32, 64)`. How many next-token predictions does one training step learn from?
3. A model's validation loss is 0.48. What is its perplexity? Put the number into words.
4. This lesson's model has a context of 64. You ask it to generate 200 tokens from a 5-token prompt. What does the model see when it produces the 100th new token?

<details>
<summary>Answers</summary>

1. `ln(512) = 6.24`. With small random weights every token gets about the same probability, 1/512, and the loss is `-ln(1/512)`.
2. `32 × 64 = 2,048`. Every position of every sequence is a training example.
3. `e^0.48 = 1.62`. On average the model is as uncertain as if it were choosing between 1.6 equally likely tokens.
4. Only the most recent 64 tokens. The prompt has already slid out of the window, so the model can no longer use it.

</details>

## 1. Loss in other units

Write `perplexity(loss)` and `bits_per_character(loss, tokens, characters)`. Why is bits per character the fairer number when comparing two models that use different tokenizers?

<details>
<summary>Answer</summary>

Loss per token depends on how big the tokens are. A tokenizer with longer tokens makes each prediction harder and each sequence shorter, so per-token losses are not comparable. Dividing the total by the number of characters removes the tokenizer from the comparison. The lesson's model reaches 0.17 bits per character, far below real text (about 1 for the best models), because the corpus is so regular.

</details>

## 2. Look at the distribution

Write `next_token_distribution(model, tokenizer, prompt, k)`. Run it after `"once there was a"`, after `"once there was a fox named"` and after `"mia the cat lived in a town. one day"`. Which predictions are confident and which are spread out? Is the spread a failure of the model?

<details>
<summary>Answer</summary>

After "one day" the model gives ` she` a probability of 1.00: the name fixes the pronoun. After "once there was a" it gives each of the eight animals about one eighth. That is not a failure. The corpus picks the animal at random, so one eighth each is the *correct* answer and no model can do better. A language model's loss can never reach zero on text that contains real choices. The remaining loss of a well-trained model is mostly this irreducible part.

</details>

## 3. Overfit one batch

Write `overfit_one_batch(config, data)`: train on a single fixed batch of four sequences and return the final loss. What does it prove when the loss goes to nearly zero, and what would you suspect if it did not?

<details>
<summary>Answer</summary>

It proves the model, loss and optimizer are wired together correctly and that the model has the capacity to memorize. If the loss stalls, suspect a bug before anything else: targets not shifted, gradients not flowing, the mask leaking or blocking, a learning rate far off. It is the cheapest test there is and should be run before every long training job.

</details>

## 4. The logit lens

Write `logit_lens(model, tokens)`: apply the final norm and the output layer to the residual stream after the embeddings and after each block, and return the top prediction at the last position each time. Run it on `"tom the dog lived in a farm. one day"`. What does the stream predict before any block has run, and why?

<details>
<summary>Answer</summary>

Before any block it predicts ` day`, the input token itself. With tied weights the output layer scores each token by the dot product with its own embedding, and a vector matches itself best. After the first block the prediction is already ` he`: one round of attention is enough to look back at the name. The remaining blocks refine probabilities without changing the top answer.

</details>

## 5. Size against loss

Train three sizes for 600 steps each (1 layer of width 32, 2 of width 64, 3 of width 96) and compare validation loss. Then train the largest for 3,000 steps and watch training and validation loss. What happens, and what would fix it?

<details>
<summary>Answer</summary>

At 600 steps: 0.595, 0.559 and 0.542. The largest model has twelve times the parameters of the smallest for a modest gain, because the corpus is simple. At 3,000 steps the training loss keeps falling while the validation loss turns upward: the model has started to memorize 1,800 stories. More data is the real fix. Dropout, weight decay and stopping early are the substitutes.

</details>

## 6. Change the temperature

Generate ten stories each at temperatures 0, 0.5, 1.0 and 1.5 and measure `consistency_rates` for each. At which temperature do the stories start to break the rules? At temperature 0, how many distinct stories do you get from the same prompt?

## 7. Stretch: characters instead of tokens

Train the same model on the corpus with a vocabulary of 256, which is raw bytes with no merges. Use the same number of steps and the same context of 64. Compare bits per character and the consistency rates. Explain the result in terms of how many *characters* the context now covers.
