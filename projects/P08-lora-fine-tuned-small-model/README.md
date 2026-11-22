# P08 LoRA fine-tuned small model

**Track:** 5. **Time:** 15-20 hours. **Prerequisites:** lessons 5.8, 5.10, 5.12, and project P07. **Needs:** `uv sync --group dl`.

## What you build

The whole post-training pipeline, small enough to run on a laptop in a few minutes, and judged honestly:

1. A **base model**: the course GPT, pretrained on stories. It can only continue text.
2. An **instruction dataset** with two tasks and a checker for each.
3. A **LoRA fine-tune** (supervised fine-tuning, SFT) that teaches the base to follow instructions.
4. A **DPO pass** that teaches the fine-tuned model to prefer responses that follow the instruction.
5. An **evaluation** of all three stages on the same held-out instructions, with intervals and paired tests.

```
$ uv run --group dl python p08_tuning.py
stage      QA exact match    follows (greedy)   follows (sampled)         valid story
base     0.0% [0%-3%]    0.0% [0%-2%]    0.0% [0%-1%]    0.0% [0%-2%]
sft     85.2% [79%-90%]   96.7% [92%-99%]   26.8% [22%-32%]   96.7% [92%-99%]
dpo     83.2% [76%-88%]   99.3% [96%-100%]   51.7% [46%-57%]   99.3% [96%-100%]
sft -> dpo: McNemar p = QA 0.51, follows greedy 0.22, sampled 1.2e-11
```

This is the same sequence real chat models go through, with one change: the base model and the data are tiny and generated, so every behaviour can be checked by code. The skills transfer directly. Swap in a small open model and `peft` and `trl`, and the structure of your code stays the same.

## The tasks

Both are built from stories the base model never saw in pretraining.

**Questions.** The first two sentences of a story and a question; the answer is one word.

```
instruction: tom the rabbit lived in a village. one day he found a old hat. what did tom find? response: hat
```

**Story requests.** Write a story about a named character.

```
instruction: write a story about lily the dog. response: lily the dog lived in a forest. one day she found ...
```

## Requirements

### Data and checkers

1. About 600 training examples and 300 test examples, half of each kind, from stories that were not used to pretrain the base model.
2. **Write the checkers before you train anything.** QA is exact match on one word. A story is **valid** only if every sentence is one of the corpus's sentence patterns, in order, and the story is consistent. It **follows the instruction** if it is valid and about the requested name and animal.
3. Test the story checker: it must accept every story `generate_stories` produces and reject hand-written broken ones (wrong pronoun, misspelled word, extra sentence, unfinished).

### Fine-tuning

4. LoRA from scratch: frozen base, `B` initialized to zero, the model's output unchanged before training.
5. Loss on the response tokens only.
6. Report the number of trainable parameters as a fraction of the model.

### Preference tuning

7. Build pairs from the fine-tuned model's own samples: for each story instruction, sample several responses and keep one that follows the instruction and one that does not.
8. DPO with the fine-tuned model as the frozen reference. The first loss must equal `ln 2`.

### Evaluation

9. Evaluate base, SFT and DPO on the same test set. For story requests, measure both greedy decoding and sampling at temperature 1 with fixed seeds shared by all stages.
10. Report every number with a 95% interval, and compare consecutive stages with a paired test.
11. Check for **regressions**: the DPO data contains only story requests. Did question answering suffer?

### Tests

12. Offline, under a minute: the checkers, the masking of the loss, LoRA's starting behaviour and trainable parameters, that SFT improves the measured behaviour, that the DPO loss starts at `ln 2` and raises the probability of chosen responses, and the statistics functions.

## Getting started

Copy [starter/p08_tuning_starter.py](starter/p08_tuning_starter.py) into your repository as `p08_tuning.py`.

Suggested order:

1. The data and the checkers, with their tests. Look at twenty examples by eye.
2. Pretrain the base and evaluate it. Expect zeros: it has never seen "instruction:".
3. LoRA and SFT. Evaluate. Read ten failures.
4. Sample the SFT model at temperature 1 and read twenty story responses. Note how they fail.
5. Preference pairs, then DPO. Start with few steps and a low learning rate.
6. The full table with intervals and paired tests.

Questions to answer in your README:

- Why does the base model score zero? What would it take for it to score above zero without fine-tuning?
- The SFT model follows 97% of instructions greedily and 27% when sampled. Explain the gap.
- Which of DPO's improvements are significant, and which are within the noise?
- Did DPO cause a regression anywhere? How would you prevent it?
- What did your first checker accept that it should not have?

## Done when

- SFT beats the base model, and DPO beats SFT on sampled instruction following, each by more than the noise, shown with a paired test.
- No significant regression on question answering from DPO.
- Tests pass offline.
- Your README reports all three stages with intervals and answers the questions above.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Data | Two tasks, held out from pretraining | Slices by question type reported |
| Checkers | Strict, tested on real and broken stories | Every false pass you found is a test case |
| LoRA | Correct and tested | Rank and layer choices justified by an ablation |
| DPO | Pairs from the model's own samples, `ln 2` start | Learning rate, steps and `β` swept, with regressions tracked |
| Evaluation | Intervals and paired tests for every stage | Failure analysis with categorized examples |
| Honesty | Reports the numbers as measured | Reports what did not work and why |

## Stretch goals

- **A real model.** With the user's agreement to the download, repeat the pipeline on a small open model (under 1B parameters) with Hugging Face `peft` and `trl`'s `SFTTrainer` and `DPOTrainer`, and a task of your choosing with a programmatic checker.
- **Mix in SFT data during DPO** to protect question answering, and measure whether it helps.
- **A second DPO round** on pairs sampled from the DPO model. Does it keep improving, or collapse (lesson 5.9)?
- **Merge the adapter** and confirm the merged model gives identical outputs.
- **A judge.** Replace the strict checker with `llm_judge` from lesson 5.12 using `MockLLM` or a real model, and measure its agreement with the checker.

## Reference solution

[solution/p08_tuning.py](solution/p08_tuning.py), tested by [solution/test_p08_tuning.py](solution/test_p08_tuning.py). About three and a half minutes on a laptop CPU. Open it after yours meets the bar.

The adapter has 41,472 trainable parameters, 10.5% of the 3-layer model, on all attention and MLP layers. DPO used 195 pairs, a learning rate of `1e-4`, 100 steps and `β = 0.5`.

```
stage      QA exact match    follows (greedy)   follows (sampled)         valid story
base     0.0% [0%-3%]    0.0% [0%-2%]    0.0% [0%-1%]    0.0% [0%-2%]
sft     85.2% [79%-90%]   96.7% [92%-99%]   26.8% [22%-32%]   96.7% [92%-99%]
dpo     83.2% [76%-88%]   99.3% [96%-100%]   51.7% [46%-57%]   99.3% [96%-100%]
base -> sft: McNemar p = QA 1.2e-38, follows greedy 2.2e-44, sampled 8.3e-25
sft -> dpo: McNemar p = QA 0.51, follows greedy 0.22, sampled 1.2e-11
```

What the numbers say:

- **SFT is where nearly everything is learned.** The base model scores zero on every measure; one LoRA adapter trained on 600 examples takes question answering to 85% and greedy instruction following to 97%.
- **Greedy decoding hides a weak distribution.** Sampled at temperature 1, the SFT model follows only 27% of instructions: the right response is its most likely one, but much of its probability sits on wrong names, wrong animals and broken sentences.
- **DPO fixes what SFT left.** It nearly doubles sampled instruction following, 27% to 52%, a difference far outside the noise (p = 1e-11). Its greedy gains (97% to 99%) are within the noise, because there was little left to gain.
- **The question-answering dip is not significant.** 85.2% to 83.2% with p = 0.51. It still deserves watching: the DPO data contains no questions at all.

Three things went wrong on the way, and each is a lesson.

**The first checker passed garbage.** It checked only that a story named one character, used the matching pronoun and mentioned one object. Sampled outputs such as `...max the bird. max the hat made max feel curious...` passed. Under that checker SFT appeared to follow 54% of sampled instructions; under the strict one, 27%. The loose checker made every model look better and made the DPO gain look smaller. Write strict checkers, and test them on broken outputs as well as good ones.

**The first DPO run did harm.** At a learning rate of `1e-3` for 150 steps the DPO loss fell to 0.001 and question answering collapsed from 85% to 37%. The model over-optimized the preference data, which contained no questions, and forgot the other task. A tenth of the learning rate and fewer steps gave the result above.

**Greedy evaluation said DPO was pointless.** Measured greedily, SFT already followed nearly every instruction. Only the sampled measurement showed the problem DPO was there to solve. Evaluate the way the model will be used.
