"""Quick diagnostic: count topics per chapter in educationData.json and subtopics in YAML."""
import json
import yaml

# --- educationData.json ---
with open('educationData.json', 'r', encoding='utf-8') as f:
    d = json.load(f)

cls = next(c for c in d['classes'] if str(c['class']) == '11')
subj = next(s for s in cls['subjects'] if s['subject'].lower() == 'accountancy')

print("=== educationData.json ===")
total_json = 0
for ch in subj['chapters']:
    cnt = len(ch['Topic'])
    total_json += cnt
    print(f"  Ch {ch['chapter_number']:2d}: {ch['chapter_name'][:55]:55s} => {cnt} topics")
print(f"  TOTAL subtopics expected: {total_json}\n")

# Print all topic names for chapters 5-7
for ch in subj['chapters']:
    if ch['chapter_number'] >= 5:
        print(f"\n  Ch {ch['chapter_number']}: {ch['chapter_name']}")
        for i, t in enumerate(ch['Topic'], 1):
            print(f"    [{i}] {t}")

# --- YAML ---
with open('pedagogical_analysis_accountancy_class11.yaml', 'r', encoding='utf-8') as f:
    ydata = yaml.safe_load(f)

print("\n=== YAML ===")
print(f"  metadata.total_subtopics: {ydata['metadata']['total_subtopics']}")
print(f"  metadata.processed:       {ydata['metadata']['processed']}")
st_list = ydata.get('subtopics', [])
print(f"  actual subtopics in file: {len(st_list)}")

# Group by chapter
from collections import defaultdict
by_ch = defaultdict(list)
for st in st_list:
    sid = st['subtopic_id']  # e.g. st_11_accountancy_005_003
    parts = sid.split('_')
    ch_num = int(parts[4])
    by_ch[ch_num].append(sid)

print("\n  Subtopics per chapter in YAML:")
for ch_num in sorted(by_ch.keys()):
    print(f"    Ch {ch_num:2d}: {len(by_ch[ch_num])} subtopics => {sorted(by_ch[ch_num])}")

# Find missing
print("\n  Missing chapters in YAML:")
json_chs = {ch['chapter_number'] for ch in subj['chapters']}
yaml_chs = set(by_ch.keys())
for ch_num in sorted(json_chs - yaml_chs):
    ch = next(c for c in subj['chapters'] if c['chapter_number'] == ch_num)
    print(f"    Ch {ch_num}: {ch['chapter_name']} ({len(ch['Topic'])} topics)")
