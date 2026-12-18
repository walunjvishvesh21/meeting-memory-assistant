
import json

with open("data/Bdb001.json", "r", encoding="utf-8") as file:
    meeting = json.load(file)

print("FIRST 10 MEETING CONVERSATION ENTRIES")
print("-------------------------------------")

for entry in meeting["meeting_transcripts"][:10]:
    print("Speaker:", entry["speaker"])
    print("Conversation:", entry["content"])
    print("-" * 50)
