# 0.1 The AI engineer role map

**Time:** about 45 minutes. **Prerequisites:** none.

**After this lesson you can:**

- Say what an AI engineer does and how that differs from neighbouring roles
- Read a job posting and identify which role it actually describes
- Pick the tracks in this course that matter most for the job you want

## Why it matters

"AI engineer" on a job posting can mean four different jobs. People waste months preparing for the wrong one: grinding ML theory for a role that needs system building, or the reverse. Knowing the map lets you aim your effort.

## Concept

### What changed

Until about 2022, putting a model in a product meant collecting data and training one, so the scarce skill was machine learning. Foundation models changed that: a strong general model is now one API call away. The scarce skill became building reliable software around a model that is powerful, non-deterministic and sometimes wrong. That work is AI engineering.

### The roles

| Role | Main job | Daily work | Typical background |
|---|---|---|---|
| **AI engineer** | Build products on top of existing models | Prompts and context, RAG, agents, evals, latency and cost, shipping features | Software engineering |
| **ML engineer** | Train and serve models | Datasets, training pipelines, fine-tuning, model serving, experiment tracking | Software plus ML |
| **MLOps / platform engineer** | Run the infrastructure other teams build on | Pipelines, model registries, GPU clusters, deployment, monitoring | DevOps, infrastructure |
| **Research scientist / engineer** | Invent or improve models and methods | Experiments, papers, large-scale training | Graduate-level ML |
| **Data scientist** | Answer questions with data | Analysis, statistics, classical models, dashboards | Statistics, analytics |

The boundaries blur. At a small company one person does the first three. At a large one they are separate teams.

### What an AI engineer is judged on

Not whether the demo works; demos are easy. You are judged on whether the system is still right on the thousandth input, and whether you can show it:

- **Evaluation:** you can measure quality and prove a change made it better.
- **Reliability:** it handles bad input, model errors and outages.
- **Cost and latency:** you know what each request costs and how long it takes.
- **Security:** it resists prompt injection and does not leak data.
- **Judgment:** you choose the simplest thing that works: a single call before a chain, a chain before an agent.

### Reading a job posting

Ignore the title and look at the verbs.

- "Build LLM-powered features", "RAG", "agents", "evals", "prompt" → AI engineer.
- "Train", "fine-tune", "PyTorch", "feature pipelines", "model serving" → ML engineer.
- "Kubernetes", "GPU infrastructure", "CI/CD for models", "platform" → MLOps.
- "Publish", "novel architectures", "PhD" → research.

### Which tracks for which job

Everyone needs Tracks 0-3 as a base and Track 17 at the end.

| Target role | Core tracks | Useful extras |
|---|---|---|
| AI engineer | 5 (first half), 6-11, 13, 15, 16 | 12, 14 |
| ML engineer | 4, 5, 12, 14 | 7, 13, 16 |
| MLOps / platform | 12, 14, 15, 16 | 4, 13 |

The course is designed to be taken in full, because the strongest candidates understand the layer below the one they work on: an AI engineer who has built a transformer debugs prompts better. If you are short of time, do the core tracks for your role first.

## Pitfalls

- **Tutorial collecting.** Watching and reading without building. The fix is the rule in lesson 0.3: no lesson is done until its code runs on your machine.
- **Skipping evaluation.** It is the least glamorous skill and the one that most separates juniors from seniors.
- **Framework-first learning.** Learning LangChain before you can write the loop it wraps leaves you unable to debug it. This course always builds from scratch first.
- **Chasing every new model.** Models change monthly. Retrieval, evaluation, system design and security change slowly. Invest there.

## Exercises

1. Find three current job postings with "AI" in the title. For each, classify the role using the verb test and list the five skills it asks for most.
2. From those lists, write down the three tracks of this course you most need. Keep the note; you will revisit it in Track 17.
3. Write two sentences describing the job you want in a year. Be specific about the kind of company and the kind of work.

## Quiz

1. What changed around 2022 that created the AI engineer role?
2. A posting asks for "fine-tuning, PyTorch, and model serving". Which role is it?
3. Name three things an AI engineer is judged on beyond a working demo.
4. Why does this course teach from-scratch implementations before frameworks?

<details>
<summary>Answers</summary>

1. Strong general-purpose models became available through an API, so building around a model became the bottleneck instead of training one.
2. ML engineer.
3. Any three of: evaluation, reliability, cost and latency, security, judgment about complexity.
4. So you can debug and reason about what the framework does when it fails.

</details>

## Interview questions

1. **What is the difference between an AI engineer and an ML engineer?** Building on existing models versus training and serving models; overlapping skills, different centre of gravity.
2. **When would you fine-tune a model instead of prompting or using RAG?** When you need a behaviour or format that prompting cannot reach reliably, lower latency or cost from a smaller model, or knowledge of a style rather than of facts. RAG for facts that change; prompting first, always.
3. **How do you know an LLM feature is good enough to ship?** A test set that represents real inputs, a metric tied to the product goal, a baseline, and a threshold agreed before you look at the results.
