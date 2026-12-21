
import json

file_path = "data/train.jsonl"

meetings = []

with open(file_path, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            meetings.append(json.loads(line))

print("Total meetings:", len(meetings))

for i, meeting in enumerate(meetings[:5], start=1):
    print(f"\nMeeting {i}")
    print("Transcript entries:", len(meeting["meeting_transcripts"]))
    print("Topics:", len(meeting["topic_list"]))
    print("General questions:", len(meeting["general_query_list"]))
    print("Specific questions:", len(meeting["specific_query_list"]))

lengths = [
    len(meeting["meeting_transcripts"])
    for meeting in meetings
]

print("\nDATASET STATISTICS")
print("Shortest meeting:", min(lengths))
print("Longest meeting:", max(lengths))
print("Average transcript entries:", round(sum(lengths) / len(lengths), 2))



# Explore transcript entry lengths

entry_lengths = []

for meeting in meetings:
    for entry in meeting["meeting_transcripts"]:
        word_count = len(entry["content"].split())
        entry_lengths.append(word_count)

print("\nTRANSCRIPT ENTRY STATISTICS")
print("Total transcript entries:", len(entry_lengths))
print("Shortest entry (words):", min(entry_lengths))
print("Longest entry (words):", max(entry_lengths))
print("Average entry length (words):", round(sum(entry_lengths) / len(entry_lengths), 2))

print("\nFIRST 5 TRANSCRIPT ENTRIES")

for entry in meetings[0]["meeting_transcripts"][:5]:
    print("\nSpeaker:", entry["speaker"])
    print("Content:", entry["content"])
    print("Word count:", len(entry["content"].split()))


empty_entries = 0

for meeting in meetings:
    for entry in meeting["meeting_transcripts"]:
        if not entry["content"].strip():
            empty_entries += 1

print("Empty transcript entries:", empty_entries)
print("Percentage:", round(empty_entries / len(entry_lengths) * 100, 2), "%")


longest_entry = None
longest_word_count = 0
meeting_number = 0

for i, meeting in enumerate(meetings, start=1):
    for entry in meeting["meeting_transcripts"]:
        word_count = len(entry["content"].split())

        if word_count > longest_word_count:
            longest_word_count = word_count
            longest_entry = entry
            meeting_number = i

print("\nLONGEST TRANSCRIPT ENTRY")
print("Meeting number:", meeting_number)
print("Speaker:", longest_entry["speaker"])
print("Word count:", longest_word_count)
print("Content:")
print(longest_entry["content"])

short_entries = []

for meeting_no, meeting in enumerate(meetings, start=1):
    for entry_no, entry in enumerate(meeting["meeting_transcripts"], start=1):
        content = entry["content"].strip()

        if content:
            word_count = len(content.split())

            short_entries.append((
                word_count,
                meeting_no,
                entry_no,
                entry["speaker"],
                content
            ))

short_entries.sort(key=lambda x: x[0])

print("\nSHORTEST 10 NON-EMPTY ENTRIES")

for item in short_entries[:10]:
    print("\nMeeting:", item[1])
    print("Entry:", item[2])
    print("Speaker:", item[3])
    print("Word count:", item[0])
    print("Content:", item[4])


long_entries = []

for meeting_no, meeting in enumerate(meetings, start=1):
    for entry_no, entry in enumerate(meeting["meeting_transcripts"], start=1):
        content = entry["content"].strip()
        word_count = len(content.split())

        if word_count > 100:
            long_entries.append((
                word_count,
                meeting_no,
                entry_no,
                entry["speaker"]
            ))

long_entries.sort(reverse=True)

print("\nENTRIES WITH MORE THAN 100 WORDS")
print("Total long entries:", len(long_entries))

for item in long_entries[:10]:
    print(
        f"Meeting: {item[1]} | Entry: {item[2]} | "
        f"Speaker: {item[3]} | Words: {item[0]}"
    )

percentage = (len(long_entries) / 33605) * 100

print("Percentage of long entries:", round(percentage, 2), "%")


print("\nONE TRANSCRIPT ENTRY")
print(meetings[0]["meeting_transcripts"][0])

print("\nMEETING-LEVEL FIELDS")
print(meetings[0].keys())


print("\nFIRST 10 CONVERSATION ENTRIES")

for i, entry in enumerate(meetings[0]["meeting_transcripts"][:10], start=1):
    print(f"\nEntry {i}")
    print("Speaker:", entry["speaker"])
    print("Content:", entry["content"])


## lets start the chunking process

def create_chunks(meeting, meeting_id, chunk_size=300):
    chunks = []
    current_chunk = []
    current_word_count = 0
    start_entry = None
    end_entry = None

    def save_chunk(text, start, end, part=None):
        chunk = {
            "meeting_id": meeting_id,
            "start_entry": start,
            "end_entry": end,
            "text": text
        }

        if part is not None:
            chunk["part"] = part

        chunks.append(chunk)

    for index, entry in enumerate(meeting["meeting_transcripts"]):
        speaker = entry["speaker"]
        content = entry["content"].strip()

        if not content:
            continue

        entry_number = index + 1
        content_words = content.split()

        # Handle an unusually long transcript entry
        if len(content_words) > chunk_size:

            if current_chunk:
                save_chunk(
                    " ".join(current_chunk),
                    start_entry,
                    end_entry
                )
                current_chunk = []
                current_word_count = 0
                start_entry = None
                end_entry = None

            for i in range(0, len(content_words), chunk_size):
                part = content_words[i:i + chunk_size]
                part_number = i // chunk_size + 1

                text = f"{speaker}: {' '.join(part)}"

                save_chunk(
                    text,
                    entry_number,
                    entry_number,
                    part_number
                )

        else:
            entry_text = f"{speaker}: {content}"
            entry_word_count = len(entry_text.split())

            if current_chunk and current_word_count + entry_word_count > chunk_size:
                save_chunk(
                    " ".join(current_chunk),
                    start_entry,
                    end_entry
                )
                current_chunk = []
                current_word_count = 0
                start_entry = None
                end_entry = None

            if start_entry is None:
                start_entry = entry_number

            current_chunk.append(entry_text)
            current_word_count += entry_word_count
            end_entry = entry_number

    if current_chunk:
        save_chunk(
            " ".join(current_chunk),
            start_entry,
            end_entry
        )

    return chunks

chunks = create_chunks(meetings[0], "meeting_1")

print("\nSOURCE TRACKING TEST")
print("Total chunks:", len(chunks))

print("\nFIRST CHUNK DETAILS")
print("Meeting ID:", chunks[0]["meeting_id"])
print("Start entry:", chunks[0]["start_entry"])
print("End entry:", chunks[0]["end_entry"])
print("Text:", chunks[0]["text"])


all_chunks = []

for index, meeting in enumerate(meetings):
    meeting_id = f"meeting_{index + 1}"

    chunks = create_chunks(meeting, meeting_id)

    all_chunks.extend(chunks)

print("\nALL MEETINGS CHUNKING RESULTS")
print("Total meetings:", len(meetings))
print("Total chunks:", len(all_chunks))

print("\nFIRST CHUNK:")
print(all_chunks[0])

chunk_sizes = []

for chunk in all_chunks:
    word_count = len(chunk["text"].split())
    chunk_sizes.append(word_count)

print("\nCHUNK SIZE ANALYSIS")
print("Total chunks:", len(chunk_sizes))
print("Smallest chunk:", min(chunk_sizes))
print("Largest chunk:", max(chunk_sizes))
print("Average chunk size:", round(sum(chunk_sizes) / len(chunk_sizes), 2))

above_300 = sum(1 for size in chunk_sizes if size > 300)
print("Chunks above 300 words:", above_300)

smallest_chunks = sorted(
    all_chunks,
    key=lambda chunk: len(chunk["text"].split())
)

print("\n10 SMALLEST CHUNKS")

for chunk in smallest_chunks[:10]:
    print("\nMeeting:", chunk["meeting_id"])
    print("Entries:", chunk["start_entry"], "-", chunk["end_entry"])
    print("Words:", len(chunk["text"].split()))
    print("Text:", chunk["text"])

    import os

os.makedirs("processed", exist_ok=True)

with open("processed/chunks.json", "w", encoding="utf-8") as file:
    json.dump(all_chunks, file, ensure_ascii=False, indent=2)

print("\nChunks saved successfully!")
print("File: processed/chunks.json")

from transformers import AutoTokenizer
import json

# Load the BGE-small tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "BAAI/bge-small-en-v1.5"
)

# Load our saved chunks
with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

token_counts = []

for chunk in chunks:
    tokens = tokenizer(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    )

    token_counts.append(len(tokens["input_ids"]))

# Analyse token counts
print("Total chunks:", len(token_counts))
print("Smallest token count:", min(token_counts))
print("Largest token count:", max(token_counts))
print("Average token count:", round(sum(token_counts) / len(token_counts), 2))

# Count chunks exceeding 512 tokens
exceeded = sum(count > 512 for count in token_counts)

print("Chunks exceeding 512 tokens:", exceeded)
print("Chunks within limit:", len(token_counts) - exceeded)


from sentence_transformers import SentenceTransformer

# Load BGE-small embedding model
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

print("BGE-small model loaded successfully!")
import numpy as np
# Verify saved embeddings
saved_embeddings = np.load("processed/embeddings.npy")

print("\nVerification:")
print("Shape:", saved_embeddings.shape)
print("Data type:", saved_embeddings.dtype)
print("First vector:", saved_embeddings[0][:5])


print("\nFirst specific question annotation:")
print(meetings[0]["specific_query_list"][0])

print("\nFirst 5 specific question annotations:")

for question in meetings[0]["specific_query_list"][:5]:
    print("\nQuestion:", question["query"])
    print("Relevant spans:", question["relevant_text_span"])

    print("\nChecking transcript span:")

for i in range(27, 37):
    entry = meetings[0]["meeting_transcripts"][i]
    print(f"Index {i}: {entry['speaker']} - {entry['content']}")

print("\nChecking second relevant span:")

for i in range(213, 238):
    entry = meetings[0]["meeting_transcripts"][i]
    print(f"Index {i}: {entry['speaker']} - {entry['content']}")