# Exercises: 2.2 Arrays, strings and two pointers

Solutions are in [two_pointers_solutions.py](two_pointers_solutions.py). Aim for O(n) time and O(1) extra space unless stated.

## 1. Palindrome check

Write `is_palindrome(text)` that ignores case and every character that is not a letter or digit, so `"A man, a plan, a canal: Panama"` is a palindrome. Do not build a cleaned copy of the string; move two pointers and skip as you go.

## 2. Remove duplicates in place

Given a sorted list, write `remove_duplicates_sorted(items)` that moves one of each value to the front of the same list and returns how many there are. Use a "read" pointer and a "write" pointer.

## 3. Three-sum

Write `three_sum(numbers)` returning every unique triple that sums to zero. Target O(n²): sort, then for each first number run the two-pointer pair search on the rest. The hard part is not returning the same triple twice.

## 4. Shortest window reaching a sum

Given positive numbers, write `min_window_with_sum(numbers, target)` returning the length of the shortest contiguous run whose sum is at least `target`, or 0 if there is none. This is the mirror image of the lesson's budget window: here you shrink while the condition *holds*.

## 5. Stretch: trim a conversation

A conversation is a list of `(role, tokens)` pairs. Write a function that returns the longest *suffix* (most recent messages) that fits a budget and starts with a `user` message. Why is a suffix a better choice than the longest window anywhere? What is lost either way?

<details>
<summary>Answer</summary>

The most recent messages are what the model needs to continue the conversation, and the API requires the conversation to start with a user turn. Whatever is trimmed is forgotten entirely, including facts the user stated early on, which is why production systems summarize or store older context instead of only dropping it.

</details>
