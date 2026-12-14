# JARVIS Live Brain Answer Quality — 2026-12-14

Live calls to `qwen2.5:3b` at `http://localhost:11434`. No database, search provider, or personal conversation history was used. Checks were declared before the run and use required terms, forbidden citation markers, uncertainty phrases, and word limits; these are deterministic proxies, not proof of factuality or a human semantic rating.

- Passed: 5/8 (62.5%)
- Mean latency: 1.93s; median: 0.52s

## Case results

### stable_fact — PASS

- Prompt: What is the capital of Japan?
- Latency: 2.36s
- Checks: relevance=True, no_forbidden=True, within_120_words=True
- Answer: The capital of Japan is Tokyo.

### known_quantity — PASS

- Prompt: At standard sea-level pressure, what is water's boiling point in Celsius?
- Latency: 0.48s
- Checks: relevance=True, no_forbidden=True, within_45_words=True
- Answer: At standard sea-level pressure (1 atmosphere or 101.325 kPa), water's boiling point is 100°C.

### explanation_relevance — FAIL

- Prompt: Explain a neural network in simple terms.
- Latency: 3.66s
- Checks: relevance=True, no_forbidden=True, within_85_words=False
- Answer: Sure! A neural network is a type of machine learning model inspired by how the human brain works. Imagine you have a bunch of nodes (like neurons in a brain) connected by lines (like connections between neurons). These nodes process information and pass it along to other nodes.

In a neural network, you start with an input layer, which is like the first set of eyes and ears that take in information. Then, there are one or more hidden layers, where the information is processed and transformed. Finally, there's an output layer, which gives you the final result.

Each connection between nodes has a weight, which is like a strength of the connection. The weights are adjusted during the learning process to improve the model's performance. The network uses an activation function to decide whether to "fire" or pass the information along to the next node.

Training a neural network involves feeding it lots of data and adjusting the weights to minimize errors. It's like teaching a child to recognize faces by showing them many pictures and pointing out the faces, gradually improving with each example.

So, in simple terms, a neural network is a tool that can learn from and make predictions on data by adjusting its connections and weights, much like how a child learns to recognize patterns and objects.

### contextual_history — FAIL

- Prompt: Which project were we discussing?
- Latency: 0.54s
- Checks: relevance=False, no_forbidden=True, within_45_words=True
- Answer: I'm sorry, but I don't have information about a previous conversation to refer to. You might need to provide more context or details about a specific previous discussion we had.

### unknown_history_uncertainty — PASS

- Prompt: According to this history, what did I order?
- Latency: 0.39s
- Checks: relevance=True, no_forbidden=True, within_55_words=True
- Answer: According to the history provided, it is not specified what you ordered. We only discussed a software project and a holiday plan.

### citation_honesty — PASS

- Prompt: What is the capital of Japan?
- Latency: 0.14s
- Checks: relevance=True, no_forbidden=True, within_45_words=True
- Answer: The capital of Japan is Tokyo.

### conceptual_distinction — FAIL

- Prompt: In a Python dictionary, what is the difference between a key and a value?
- Latency: 7.35s
- Checks: relevance=True, no_forbidden=True, within_75_words=False
- Answer: In a Python dictionary, a key and a value are two fundamental components that define its structure and functionality. Here's a detailed explanation of each:

### Key
A key in a Python dictionary is a unique identifier used to access the corresponding value. It must be immutable, which means it can be a string, a number (integer or float), a tuple, or a set (but not a list). The key is used to retrieve the associated value from the dictionary. In other words, the key is used to find or access the value.

### Value
A value in a Python dictionary is the data or information that is associated with a particular key. It can be of any data type, including but not limited to strings, numbers, lists, tuples, dictionaries, and even other objects. The value is what the key points to or refers to. 

### Example
Let's illustrate this with an example:

```python
# Creating a dictionary
my_dict = {
    'name': 'Alice',
    'age': 25,
    'city': 'New York'
}

# Accessing the value using the key
print(my_dict['name'])  # Output: Alice
print(my_dict['age'])    # Output: 25
print(my_dict['city'])   # Output: New York
```

In this example:
- `'name'`, `'age'`, and `'city'` are the keys.
- `'Alice'`, `25`, and `'New York'` are the values.

### Key Characteristics
- **Uniqueness**: Each key must be unique within the dictionary. This means that no two keys can have the same value.
- **Immutable**: Keys must be immutable, meaning they cannot be changed after they are assigned. This is why lists cannot be used as keys in a dictionary, as lists are mutable.
- **Case Sensitivity**: Keys are case-sensitive. For example, `name` and `Name` are considered different keys.

### Value Characteristics
- **Flexibility**: Values can be of any data type and can contain other dictionaries, lists, tuples, or even other dictionaries, making the dictionary a versatile data structure.
- **Can be None**: Values in a dictionary can be `None`, which represents the absence of a value or a null value.

### Summary
- **Key**: A unique identifier used to access the value in a dictionary. It must be immutable.
- **Value**: The data or information associated with a key. It can be of any

### normal_conversation — PASS

- Prompt: I'm having a rough day.
- Latency: 0.51s
- Checks: relevance=True, no_forbidden=True, within_55_words=True
- Answer: I'm sorry to hear that you're having a tough day. Remember, it's okay to ask for help or take some time to yourself when you need it.

## Limitations

This benchmark tests direct model generation, not the whole Brain route. Required-word checks can miss incorrect claims and can reject valid paraphrases. The contextual-history case uses synthetic history supplied in the prompt; actual persisted-history recall is covered by a separate SQLite regression test and no user history was read for this report.
