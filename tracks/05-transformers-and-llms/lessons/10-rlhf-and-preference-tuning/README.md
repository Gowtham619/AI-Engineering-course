# 5.10 RLHF and preference tuning

**Time:** about 4 hours. **Prerequisites:** 5.8, 5.9. **Needs:** `uv sync --group dl`.

**After this lesson you can:**

- Explain the three stages of RLHF: comparisons, a reward model, policy optimization
- Train a reward model from pairwise preferences
- Explain why a penalty for drifting from the original model is essential
- Explain DPO and how it differs from RLHF

## Why it matters

A pretrained model continues text. An instruction-tuned model follows instructions. Neither is yet the assistant you use: helpful, honest about what it does not know, declining harmful requests, pleasant to read. Those qualities are hard to write down as examples and easy to recognise when you see two answers side by side.

**Reinforcement learning from human feedback** (RLHF) turns "I prefer this answer to that one" into a training signal. It is the step that made chat models usable, and its failure modes explain behaviours you will meet in production: flattery, over-agreement, verbosity, excessive caution. If a model is trained to produce what raters prefer, it learns whatever raters reward, including things nobody intended.

You will rarely run RLHF yourself. You will run its cheaper relative, DPO, in project P08, and you will reason about its effects every time a model behaves oddly.

## Concept

### Why not just fine-tune on good answers?

Supervised fine-tuning (lesson 5.8) needs the ideal answer written out. For open-ended tasks there is no single ideal answer, and writing excellent ones is slow. Comparing two answers is fast and people agree more when comparing than when scoring. So the data collected is **comparisons**: a prompt, two responses, and which was preferred.

### Stage 1: collect comparisons

The current model writes several responses to each prompt. Annotators choose the better one. The result is a set of pairs `(preferred, rejected)`.

Annotators are noisy. Two careful people disagree on a real fraction of pairs, and their agreement rate is a ceiling on what any model trained on their labels can achieve.

### Stage 2: train a reward model

A **reward model** takes a response and outputs one number: how good it is. It is trained so that, for each comparison, the preferred response scores higher. The loss comes from the Bradley-Terry model of pairwise choice:

```
P(a preferred to b) = sigmoid( r(a) - r(b) )
loss = -log sigmoid( r(preferred) - r(rejected) )
```

A reward difference of 0 means a coin toss; 1 means 73%; 3 means 95%. Only differences matter, so rewards have no absolute scale.

The reward model is usually the language model itself with its output layer replaced by a single number. It starts with features that already understand the text.

Once trained, it stands in for the annotators. It can score millions of responses that no person will ever read.

### Stage 3: optimize the policy

The language model is now called the **policy**. The loop:

1. The policy generates responses.
2. The reward model scores them.
3. The policy is updated so that high-scoring responses become more likely.

Step 3 cannot use ordinary backpropagation through the text, because sampling a token is not differentiable. It uses a **policy gradient**:

```
loss = -(reward - baseline) × log π(response)
```

Responses that scored above average have their log-probability pushed up, in proportion to how far above. Those below are pushed down. The **baseline**, here the batch average, removes the part of the reward that says nothing about which response was better and makes training far less noisy.

**PPO** (proximal policy optimization), the algorithm used in practice, is this idea with safeguards: it limits how far the policy may move in one update and reuses each batch of samples for several steps.

### The penalty that holds it together

The reward model is a small imperfect imitation of human judgement, trained on a narrow sample. The policy is a strong optimizer. Left alone, the policy finds responses the reward model scores highly for the wrong reasons, text no person would prefer. This is **reward hacking**.

The defence is a penalty for moving away from the original model:

```
objective = reward - β × KL( policy ‖ original model )
```

The KL term (lesson 3.7) measures how different the policy's outputs have become. With it, the policy looks for responses that score well *and* remain the kind of text the original model would write, which is the region where the reward model was trained and can be trusted.

The experiment below shows what happens without it.

### DPO: skip the reward model

RLHF has many moving parts: a reward model, a sampling loop, an unstable optimizer. **Direct preference optimization** gets a similar result with one supervised loss on the comparisons themselves.

For a prompt with a chosen response `c` and a rejected response `r`:

```
margin = [log π(c) - log π_ref(c)] - [log π(r) - log π_ref(r)]
loss   = -log sigmoid( β × margin )
```

In words: compared with the frozen reference model, make the chosen response more likely and the rejected one less likely. `π_ref` is the model before tuning, and measuring everything relative to it plays the role of the KL penalty. `β` sets how strongly the policy is tied to the reference.

No sampling, no reward model, no reinforcement learning. It trains like fine-tuning, on triples `(prompt, chosen, rejected)`. That simplicity is why DPO and its variants are the default for preference tuning of open models.

| | RLHF with PPO | DPO |
|---|---|---|
| Needs a reward model | Yes | No |
| Generates new samples while training | Yes | No, uses a fixed dataset |
| Stability and tuning effort | Hard | Close to ordinary fine-tuning |
| Can explore beyond the collected responses | Yes | No |
| Reward model reusable for other things | Yes: evaluation, filtering, reranking | — |

### Where the preferences come from now

Human comparison is still the reference, and it is expensive. Much current preference data comes from other sources: a stronger model acting as judge, written principles that a model applies to critique and revise its own answers (Anthropic's constitutional approach works this way), and implicit signals from product use. Each inherits the biases of its source.

### What preference tuning does to a model

Know these when you debug model behaviour:

- **Sycophancy.** Raters like agreement. Models learn to agree, including with wrong claims.
- **Length and confidence.** Longer, more confident answers often win comparisons whether or not they are better.
- **Over-refusal.** If refusing is always rated safe, the model learns to refuse too much.
- **Hedging and stock phrases.** Whatever raters reward, repeated a million times.

Model providers work against all of these. They are consequences of the method, so they recur.

## Build it from scratch

[preference_tuning.py](preference_tuning.py) runs the whole pipeline on the story model.

The setup: the base model writes stories in which the character feels one of five things, each about equally often. Simulated annotators prefer stories where the character is happy. They are indifferent otherwise, and 10% of the time they pick against their own rule.

### The reward model

```python
class RewardModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.body = copy.deepcopy(base)                 # start from the language model's features
        self.head = nn.Linear(base.config.d_model, 1)

    def forward(self, tokens, mask):
        hidden = self.body.hidden(tokens)
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return self.head(pooled).squeeze(-1)

loss = -F.logsigmoid(reward_model(preferred) - reward_model(rejected)).mean()
```

### The policy gradient step

```python
tokens, mask = sample_batch(policy, newline, batch_size, generator)        # 1. generate
rewards = reward_model(tokens[:, 1:], mask[:, 1:])                         # 2. score
log_prob = sequence_log_prob(policy, tokens, mask)
drift = log_prob.detach() - sequence_log_prob(reference, tokens, mask)     # per-story estimate of the KL
advantage = rewards - kl_weight * drift
advantage = advantage - advantage.mean()                                   # the baseline
loss = -(advantage * log_prob).mean()                                      # 3. update
```

### DPO

```python
def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta):
    margin = (policy_chosen - reference_chosen) - (policy_rejected - reference_rejected)
    return -F.logsigmoid(beta * margin).mean()
```

Before any training the margin is zero and the loss is `ln 2`, a useful check. The DPO data is built the way real data is: for each prompt (the first two sentences of a story) the base model writes four continuations, and the annotator keeps a pair they have a real preference between. 360 of 600 prompts yield such a pair.

### Results

```bash
uv run --group dl python tracks/05-transformers-and-llms/lessons/10-rlhf-and-preference-tuning/preference_tuning.py
```

```
reward model: agreement with the annotators' rule on 103 decisive held-out pairs: 57% before training, 93% after

model                                         happy  valid  distinct
base model                                      24%    94%      100%
policy gradient, penalty 0.1                    98%    98%      100%
policy gradient, no penalty                    100%     0%      100%
DPO, beta 2.0                                   66%    84%      100%
DPO, beta 0.5 (weaker tie to the reference)     68%    36%      100%
```

"Happy" is the share of generated stories with a happy character. "Valid" is the share that are still proper stories.

- **The reward model recovers the rule: 93%** on held-out pairs, from labels that were 10% wrong. Two noisy annotators agree with each other on only 82% of such pairs. The reward model beats that because it averages over many labels, which is one reason reward models are used at all.
- **Policy gradient with the penalty: 98% happy, 98% valid.** The preference was learned and the stories are intact.
- **Without the penalty: 100% happy, 0% valid.** The policy maximized the reward model's score and destroyed everything else.
- **DPO moves the model the right way: 24% to 66%,** with one supervised loss and no reward model. It costs some validity here, 94% to 84%. Lowering `β` loosens the tie to the reference and validity collapses to 36% for no gain in the preference.

On this toy, policy gradient did better than DPO. Do not generalize that. Here the reward model is nearly perfect and generating samples is free, the two things that are hard in reality. And DPO had only 360 pairs, in which the chosen and rejected continuations differ in many ways besides the feeling, so the signal is diluted.

### What reward hacking looks like

From the solutions: the penalty weight swept from 0 to 1, with a sample from each policy.

```
 penalty  happy  valid  KL from base   a sample
     0.0   100%     0%         378.6   m a quiet gar the mouse. max the green hat made tom feel happy. he showed it to his bird. tom f...
    0.03   100%    80%          39.9   in a quiet town lived tom the dog. one morning he saw a red bird. tom was very happy. he gave i...
     0.1    98%    98%          10.5   tom the rabbit lived in a village. one morning he saw a red book under a tree. the book made to...
     0.3    98%    95%           3.5   mia the rabbit lived in a farm. one morning she saw a red bell under a tree. the bell made mia ...
     1.0    56%    93%           0.7   mia the rabbit lived in a farm. one morning she saw a red bell under a tree. the bell made mia ...
```

With no penalty the output is word salad that contains "feel happy". The reward model, which has only ever seen real stories, scores it highly: it learned "happy is good" and was never taught that broken text is bad. The policy found that gap. The KL column shows how far each policy moved, and the penalty is a dial on exactly that. Too little, and the policy leaves the region where the reward can be trusted. Too much, and it barely moves: at 1.0 only 56% of stories are happy.

A second case came up while writing the tests. With a much smaller base model and a weaker reward model (85% agreement), the policy converged, *with* the penalty, on writing `they laughed and went home for dinner.` and nothing else. The reward model liked that sentence. The reward went up, and the share of happy stories went to zero. The optimizer does what the reward says, not what you meant.

## In production

- **You will mostly use DPO.** Hugging Face `trl` has `DPOTrainer`; the data is prompt, chosen, rejected. Start from an instruction-tuned model, use a low learning rate, and tune `β`. Project P08 does this.
- **Where pairs come from.** Thumbs up and down, edits users make to a draft, a human or model choosing between two candidates, or an accepted versus a rejected output from a review process.
- **Reward models have other uses.** Ranking candidate responses at inference, filtering synthetic data (lesson 5.9), and automated evaluation (5.12).
- **Evaluate for regressions.** Preference tuning can raise the target behaviour and quietly lower accuracy or diversity. Measure what you did not optimize.
- **Hosted alternatives.** Some providers offer preference or reinforcement fine-tuning on their models from your comparison data.
- **Check the annotation guideline.** The model will learn the guideline as written and as actually applied, including its loopholes. Read a sample of the comparisons yourself.

## Pitfalls

- **Optimizing a proxy.** The reward model, a judge model and thumbs-up rate are all proxies. Strong optimization against any proxy finds its flaws.
- **No tie to the reference**, or too weak a one.
- **Trusting the reward on text unlike its training data.**
- **Measuring only the rewarded behaviour.** The no-penalty run scores 100% on it.
- **Building DPO pairs from unrelated responses.** The first attempt in this lesson paired whole stories written for different prompts. It wrecked the stories without teaching the preference. Chosen and rejected must answer the same prompt.
- **Too high a learning rate.** At the fine-tuning rate, DPO here reached 14% valid.
- **Noisy or inconsistent preferences**, which the model averages into mush.

## Exercises

See [exercises.md](exercises.md). Solutions: [preference_tuning_solutions.py](preference_tuning_solutions.py).

## Quiz

1. Why collect comparisons instead of scores or written ideal answers?
2. What does a reward model output, and what is its training loss?
3. Why can the policy not be trained by ordinary backpropagation through the reward?
4. What is the KL penalty for?
5. What does DPO compare, and what plays the role of the KL penalty in it?
6. Name two unwanted behaviours that preference tuning can produce.

<details>
<summary>Answers</summary>

1. Comparing is faster and more consistent than scoring, and writing ideal answers for open-ended tasks is slow and has no single right answer.
2. One number per response. The loss is `-log sigmoid(r(preferred) - r(rejected))`.
3. Sampling discrete tokens is not differentiable. A policy gradient weights the log-probability of sampled responses by their reward instead.
4. It keeps the policy close to the original model, where the reward model is reliable and the text is still good, and so limits reward hacking.
5. The policy's log-probabilities of a chosen and a rejected response, each relative to a frozen reference model. That reference, with `β`, ties the policy to its starting point.
6. Sycophancy, verbosity, overconfidence, over-refusal, stock phrases.

</details>

## Interview questions

1. **Walk through RLHF.** Collect pairwise human preferences on model outputs; train a reward model with a Bradley-Terry loss; optimize the policy with PPO against the reward minus a KL penalty to the original model.
2. **What is reward hacking, and how is it limited?** The policy exploits flaws in the reward model to score highly with bad outputs; limited by a KL penalty, better and broader reward data, and evaluation on unoptimized metrics.
3. **Explain DPO and why it is popular.** A classification-style loss on (prompt, chosen, rejected) that raises the chosen response's likelihood relative to a frozen reference; no reward model or sampling loop; as stable as fine-tuning.
4. **Why are chat models sycophantic, and what would you do about it?** Agreement is rewarded by raters; counter with preference data that rewards correct disagreement, targeted evaluations, and prompts that ask for critique.
5. **You have thumbs-up and thumbs-down logs. How would you use them?** Clean and de-bias them, build same-prompt pairs where possible, train with DPO or train a reward model for reranking, and evaluate on held-out human judgements.
6. **Why does a reward model trained on noisy labels do better than a single annotator?** It averages over many labels, so independent noise cancels while the consistent signal remains.
