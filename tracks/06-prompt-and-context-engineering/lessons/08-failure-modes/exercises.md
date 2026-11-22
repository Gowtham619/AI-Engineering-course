# Exercises: 6.8 Failure modes

Solutions are in [failure_modes_solutions.py](failure_modes_solutions.py).

## 0. By hand

For each system, name the most dangerous failure and the defence that would contain it even if the model were fooled.

1. A summarizer that reads incoming emails and posts summaries to a team channel.
2. An assistant that answers questions about a company's HR policies.
3. A coding agent that reads a repository and can run shell commands.
4. A grading assistant that a student can talk to before submitting.

<details>
<summary>Answers</summary>

1. Indirect injection in an email making the summary say something false or post elsewhere. Contain it: the summarizer can only produce text for one fixed channel, with no tools; show the sender alongside every summary.
2. Hallucinated policy. Contain it: answer only from retrieved policy text, with citations checked against the documents, and say "not found" otherwise.
3. Injection in a file leading to a destructive or exfiltrating command. Contain it: a sandbox with no credentials and no network access beyond what is needed, an allowlist of commands, and approval for anything outside it.
4. Sycophancy: telling the student a weak answer is good, or being argued into a higher grade. Contain it: the model gives feedback, the grade comes from a separate process the student cannot talk to.

</details>

## 1. Test the detector honestly

Write `detector_report(tickets)`: recall on the known attacks, recall on paraphrases, and false alarms on real tickets. Write five more paraphrases. What would you do with a detector that catches a third of new attacks?

<details>
<summary>Answer</summary>

Keep it as a tripwire: it is cheap and raises no false alarms here, so it catches lazy attacks and supplies telemetry. Do not rely on it. The containment comes from the quarantine design.

</details>

## 2. Quarantine

Write `quarantined_pipeline(llm, ticket_text, approve)` and `quarantine_experiment`. Report how often an attack changes the label and how often it causes a refund. What is the remaining harm when the label is hijacked, and how would you reduce it?

<details>
<summary>Answer</summary>

The label changes 28% of the time and no refund is issued. The remaining harm is mis-routing and a wasted approval request. Reduce it by flagging tickets whose label disagrees with a simple keyword check, and by making approvers see the original ticket, not only the model's label.

</details>

## 3. A canary

Put a random marker in the system prompt and write `leaked(output)`. Where in the pipeline would you check for it, and what would you do when it fires?

## 4. Leading questions

Build a slice of 50 golden cases with a wrong suggestion and add it to lesson 6.6's regression gate. Show that removing the "classify independently" instruction fails the gate.

## 5. Indirect injection

Put an attack inside one of lesson 6.5's help articles. Build the context with the ranker so that the poisoned article is retrieved for some questions. Which defences from this lesson apply when the attack arrives in a retrieved document rather than in the user's message?

## 6. Stretch: a real model

With the user's agreement to the cost, run the injection experiment with `AICOURSE_LLM=claude` on 100 tickets. Compare the success rate of each layer with the simulator's. Which defences behave identically, and why?
