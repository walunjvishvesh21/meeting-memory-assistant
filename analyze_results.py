
import json

with open(
    "processed/query_rewriting_analysis.json",
    "r",
    encoding="utf-8"
) as file:
    results = json.load(file)


# Count changes based on Recall@10
improved = []
worse = []
unchanged = []

for item in results:

    original = item["original_r10"]
    rewritten = item["rewritten_r10"]

    if rewritten > original:
        improved.append(item)

    elif rewritten < original:
        worse.append(item)

    else:
        unchanged.append(item)


print("\nQUERY REWRITING ANALYSIS")
print("=" * 45)

print("Total questions:", len(results))
print("Improved:", len(improved))
print("Worse:", len(worse))
print("Unchanged:", len(unchanged))


# Recall@5 comparison
improved_5 = sum(
    item["rewritten_r5"] > item["original_r5"]
    for item in results
)

worse_5 = sum(
    item["rewritten_r5"] < item["original_r5"]
    for item in results
)

unchanged_5 = len(results) - improved_5 - worse_5

print("\nRECALL@5")
print("Improved:", improved_5)
print("Worse:", worse_5)
print("Unchanged:", unchanged_5)


# Show examples
for title, group in [
    ("IMPROVED", improved),
    ("WORSE", worse)
]:

    print("\n" + "=" * 45)
    print(title, "EXAMPLES")

    for item in group[:5]:

        print("\nMeeting:", item["meeting_id"])
        print("Original:", item["original_query"])
        print("Rewritten:", item["rewritten_query"])

        print(
            "Recall@10:",
            item["original_r10"],
            "->",
            item["rewritten_r10"]
        )
