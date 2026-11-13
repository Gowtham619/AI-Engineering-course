# 2.4 Stacks, queues and linked lists

**Time:** about 3 hours. **Prerequisites:** 2.1, 2.3.

**After this lesson you can:**

- Choose between a stack and a queue from the order in which items must come back out
- Use a stack to match nested structure, and a monotonic stack for "next greater" problems
- Manipulate linked-list pointers: reverse, find the middle, detect a cycle, merge
- Build an LRU cache from a dictionary and a doubly linked list

## Why it matters

Stacks and queues are how programs remember "what to come back to". The call stack that runs your functions is a stack; depth-first search uses one and breadth-first search uses a queue (lesson 2.7). In AI systems, parsing a model's JSON output is a stack problem, as is repairing output that was cut off mid-object. A message buffer that keeps the last N turns is a queue. Job queues feed GPU workers. Linked lists are rare in Python application code but remain a standard interview topic, and the doubly linked list is what makes an LRU cache O(1).

## Concept

### Stack: last in, first out

Push and pop happen at the same end. A Python list is a stack: `append` and `pop` are both O(1).

Use a stack when the most recent unfinished thing must be dealt with first, which is exactly what nesting means. Checking `{[()]}`:

| Read | Stack after | Note |
|---|---|---|
| `{` | `{` | Opener: push |
| `[` | `{ [` | Push |
| `(` | `{ [ (` | Push |
| `)` | `{ [` | Closer: top is `(`, matches, pop |
| `]` | `{` | Matches, pop |
| `}` | (empty) | Matches, pop |

The string is valid if every closer matches the top of the stack and the stack is empty at the end. `([)]` fails at `)`, because the top is `[`.

### Monotonic stack

For "the next larger element to the right of each element", the brute force is O(n²). Keep a stack of indices that are still waiting for their answer. When a new value arrives, it is the answer for every waiting index with a smaller value; pop those, then push the new index. The values on the stack are always decreasing, hence the name. Each index is pushed once and popped once: O(n).

For `[2, 1, 5, 3, 4]`: 2 and 1 wait; 5 arrives and answers both; 5 waits; 3 waits; 4 arrives and answers 3. Result: `[5, 5, None, 4, None]`.

### Queue: first in, first out

Add at one end, remove from the other. Do not use a list: `list.pop(0)` shifts every remaining element and is O(n). Use `collections.deque`, which is O(1) at both ends. `deque(maxlen=n)` discards the oldest item automatically when full, which makes it a ready-made "last n items" buffer.

### Linked lists

A linked list is a chain of nodes, each holding a value and a reference to the next node.

| Operation | Array (Python list) | Linked list |
|---|---|---|
| Read the i-th item | O(1) | O(i): walk from the head |
| Insert or delete at the front | O(n) | O(1) |
| Insert or delete at a known node | O(n) | O(1) |
| Memory | Compact, cache-friendly | A pointer per node, scattered |

In practice arrays win almost everywhere, because modern hardware is fast at scanning contiguous memory. Linked lists matter when you hold a reference to a node and need to remove or move it in O(1), as an LRU cache does.

The techniques to know:

- **Reversal**: walk the list, turning each `next` pointer around. Keep three references: previous, current, following.
- **Slow and fast pointers**: one moves a step at a time, the other two. When the fast one reaches the end, the slow one is at the middle. If the list has a cycle, the fast one eventually catches the slow one from behind.
- **A dummy head node**: start building a result from a throwaway node so the first real node needs no special case.

## Build it from scratch

[linear_structures.py](linear_structures.py) covers all of these, tested in [test_linear_structures.py](test_linear_structures.py).

Bracket matching in ten lines:

```python
def valid_brackets(text):
    stack = []
    for char in text:
        if char in PAIRS.values():          # an opener
            stack.append(char)
        elif char in PAIRS:                 # a closer
            if not stack or stack.pop() != PAIRS[char]:
                return False
    return not stack
```

The test feeds it JSON: `{"a": [1, 2, {"b": 3}]}` is balanced and `{"a": [1, 2}` is not.

Reversal, with the three references:

```python
def reverse(head):
    previous = None
    while head:
        following = head.next   # remember the rest
        head.next = previous    # point backwards
        previous = head
        head = following
    return previous
```

Trace it on `1 → 2 → 3` by hand once; it is the most-asked linked-list question.

`MinStack` shows a general trick: when you need an aggregate (here the minimum) to survive pops, store the aggregate alongside each element.

## In production

- `json.loads` and every parser use stacks internally; you rarely write one, but exercise 1's repair of truncated JSON is a real technique for displaying streamed structured output before it is complete.
- `queue.Queue` is the thread-safe queue; `asyncio.Queue` the async one. For work across machines, a message broker (lesson 13.3).
- Undo history, browser back buttons and expression evaluation are stacks. Rate limiters and sliding-window metrics are queues.
- Recursion uses the call stack, and Python limits its depth to about 1,000 frames. Deep recursion on real data should be rewritten with an explicit stack.

## Pitfalls

- **`list.pop(0)` or `list.insert(0, x)` as a queue.** O(n) each; use `deque`.
- **Popping from an empty stack.** Always check, as `valid_brackets` does with `not stack`.
- **Forgetting the final emptiness check.** `((` has no mismatched closer and is still invalid.
- **Losing the rest of a linked list.** Save `node.next` before overwriting it.
- **Dereferencing `None`.** Most linked-list bugs are a missing check for the end of the list; test with empty and single-node lists.
- **Brackets inside strings.** A bracket matcher for JSON must ignore characters inside string literals, and escaped quotes within them.

## Exercises

See [exercises.md](exercises.md). Solutions: [linear_structures_solutions.py](linear_structures_solutions.py).

## Quiz

1. Which structure gives back the most recently added item first?
2. Why is a Python list a poor queue?
3. In bracket matching, what two conditions make a string valid?
4. Why is the monotonic stack O(n) despite its inner loop?
5. How do slow and fast pointers find the middle of a list?
6. When does a linked list beat an array?

<details>
<summary>Answers</summary>

1. A stack.
2. Removing from the front shifts every other element: O(n).
3. Every closer matches the opener on top of the stack, and the stack is empty at the end.
4. Each index is pushed once and popped at most once.
5. The fast pointer moves twice as far, so when it reaches the end the slow one is halfway.
6. When you insert or delete at the front or at a node you already hold a reference to.

</details>

## Interview questions

1. **Validate a string of brackets.** Stack of openers; closers must match the top; empty at the end. O(n) time and space.
2. **Reverse a linked list.** Iteratively with three references; mention the recursive form and its stack depth.
3. **Detect a cycle in a linked list in O(1) space.** Floyd's slow and fast pointers; explain why they must meet.
4. **Implement a queue with two stacks.** An inbox and an outbox; amortized O(1) because each item is moved once.
5. **Design an LRU cache with O(1) get and put.** Dictionary for lookup, doubly linked list for recency order, sentinel head and tail.
6. **A model's JSON output was cut off at the token limit. Can you still show something?** Track open brackets and string state with a stack, append the missing closers, and parse; note it only repairs truncation, not invalid content.
