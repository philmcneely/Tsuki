"""Writes broad50_prompts.jsonl: 50 general prompts (10 areas x 5) for `tsuki collect`, whose base
answers become the broad canary set (see make_base_eval.py). Written by hand; none is an
MMLU-Pro eval question. The tool prompts use their own generic tools, not the Kestrel ones.

  python -I make_prompts.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

AREAS = {
    "history": [
        "In three sentences, why did the Western Roman Empire decline in the fifth century?",
        "What was the main economic effect of the Black Death on European labour?",
        "Briefly explain why the Meiji Restoration mattered for Japan's industrialisation.",
        "What role did the printing press play in the spread of the Reformation?",
        "Summarise the causes of the First World War in a short paragraph.",
    ],
    "philosophy": [
        "Explain Kant's categorical imperative in plain words, with one example.",
        "What is the difference between act and rule utilitarianism?",
        "Briefly describe Hume's problem of induction.",
        "What does Aristotle mean by eudaimonia?",
        "Explain the trolley problem and why philosophers find it hard.",
    ],
    "social": [
        "What is the bystander effect, and what experiment made it famous?",
        "Explain confirmation bias with an everyday example.",
        "What is the difference between classical and operant conditioning?",
        "Briefly describe Maslow's hierarchy of needs and one common criticism of it.",
        "What does 'social capital' mean in sociology?",
    ],
    "economics": [
        "Explain opportunity cost with a simple example.",
        "Why can a central bank raising interest rates reduce inflation?",
        "What is the difference between a firm's gross margin and its net margin?",
        "Explain comparative advantage in two or three sentences.",
        "What is a SWOT analysis used for in business planning?",
    ],
    "health": [
        "How do vaccines train the immune system? Keep it short.",
        "What is the difference between type 1 and type 2 diabetes?",
        "Why do antibiotics not work against viral infections?",
        "Briefly explain what the mitochondria do in a cell.",
        "What is blood pressure, and what do the two numbers mean?",
    ],
    "law_politics": [
        "What is the separation of powers, and why do constitutions use it?",
        "Explain the difference between civil law and common law systems.",
        "What does 'due process' mean in a legal context?",
        "Briefly explain what a proportional representation electoral system is.",
        "What is the difference between a treaty and an executive agreement?",
    ],
    "science_math": [
        "Why is the sky blue? Explain briefly.",
        "Solve for x: 3x + 7 = 25, and show the steps.",
        "What is the difference between speed and velocity?",
        "Explain what a covalent bond is.",
        "What is the derivative of x^3 * sin(x)?",
    ],
    "code": [
        "Write a Python function that returns the n-th Fibonacci number iteratively.",
        "In JavaScript, what is the difference between `let`, `const` and `var`?",
        "Write a SQL query that finds the second highest salary in an `employees` table.",
        "Explain what a race condition is and how a mutex prevents it.",
        "Write a Rust function that reverses a string slice and returns a String.",
    ],
    "japanese": [
        "「情けは人のためならず」の本来の意味を説明してください。",
        "日本の四季について、それぞれの季節の行事を一つずつ挙げて短く説明して。",
        "敬語の「尊敬語」と「謙譲語」の違いを例を使って教えてください。",
        "東京から大阪まで新幹線で行くときの所要時間と、おすすめの過ごし方を教えて。",
        "俳句と短歌の違いを簡単に説明してください。",
    ],
    "tools": [
        "What's the weather like in Lisbon today?",
        "Find me a few recent articles about solid-state batteries.",
        "Convert 250 US dollars to euros.",
        "Look up the population of Canada.",
        "Remind me to call the dentist tomorrow at 9am.",
    ],
}

S = {"type": "string"}
GENERIC_TOOLS = [
    {"type": "function", "function": {"name": "web_search", "description": "Search the web.",
                                      "parameters": {"type": "object", "properties": {"query": S}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                                      "parameters": {"type": "object", "properties": {"city": S}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies.",
                                      "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": S, "to": S},
                                                     "required": ["amount", "from", "to"]}}},
    {"type": "function", "function": {"name": "set_reminder", "description": "Set a reminder.",
                                      "parameters": {"type": "object", "properties": {"text": S, "when": S}, "required": ["text", "when"]}}},
]

with open(HERE / "broad50_prompts.jsonl", "w", encoding="utf-8") as f:
    for area, prompts in AREAS.items():
        for i, p in enumerate(prompts, 1):
            row = {"id": f"canary_{area}_{i}", "verifier": "anti_loop", "area": area, "max_tokens": 2048,
                   "messages": [{"role": "user", "content": p}]}
            if area == "tools":
                row["tools"] = GENERIC_TOOLS
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
print("wrote", HERE / "broad50_prompts.jsonl")
