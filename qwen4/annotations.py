"""Descriptive checks on train. Positional patterns are not dependency parses."""
import re
from collections import Counter, defaultdict

from run import read


def norm(text):
    return re.sub(r"[\W_]+", "", text.casefold().replace("ё", "е"))


def main():
    train = read("train_data.csv")
    dev_text = {norm(r["sentence"]) for r in read("validation_data.csv")}
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    mentions = defaultdict(set)
    for r in train:
        s, tag, y = r["sentence"], r["entity_tag"], int(r["label"])
        a, b = (int(r[f"entity_pos_{side}_rel"]) for side in ("start", "end"))
        assert s[a:b] == r["entity"]
        groups[s].append((a, b, tag, y))
        counts[tag][y] += 1
        mentions[norm(s[:a]), norm(r["entity"]), norm(s[b:])].add(y)
        left, right = s[:a].lower(), s[b:].lower()
        for group, verb in {
            "speech": r"(?:заяви|сообщи|сказа|рассказа|объяви|поясни|добави|уточни|написа)л[аои]?",
            "criticism": r"(?:обвини|осуди|раскритикова|критикова)л[аои]?",
            "death": r"(?:погиб(?:ла|ли|ло)?|умер(?:ла|ли|ло)?|скончал(?:ся|ась|ись)|пострадал[аои]?)",
            "support": r"(?:поддержа|поблагодари|награди|поздрави|похвали)л[аои]?",
        }.items():
            if re.match(r'^[»"\s]+(?:также |нередко |ранее )?' + verb + r"\b", right):
                counts[group + " before"][y] += 1
            if re.search(r"\b" + verb + r'[\s«"]+$', left):
                counts[group + " after"][y] += 1
        if tag == "COUNTRY" and re.search(r"\b(?:в|во|из|на)\s+$", left):
            counts["country after preposition"][y] += 1
        if re.search(r"\b(?:известн|знаменит|выдающ|лучш|сильнейш|велики|велико)\w+\s+$", left):
            counts["positive adjective"][y] += 1
    adjacent = Counter()
    for s, spans in groups.items():
        for a, b, tag, label in spans:
            for start, _, other, y in spans:
                if tag == "PROFESSION" and other == "PERSON" and s[b:start].isspace():
                    adjacent[label, y] += 1
                    counts["adjacent title"][label] += 1
                    counts["adjacent name"][y] += 1
    print("group / negative / neutral / positive / total")
    for name, hist in counts.items():
        print(name, hist[-1], hist[0], hist[1], hist.total())
    print("title,name", adjacent)
    print("sentences / with several mentions / with different labels",
          len(groups), sum(len(v) > 1 for v in groups.values()),
          sum(len({x[3] for x in v}) > 1 for v in groups.values()))
    print("conflicting normalized spans", sum(len(y) > 1 for y in mentions.values()))
    print("train sentences also in dev after normalization", sum(norm(s) in dev_text for s in groups))


if __name__ == "__main__":
    main()
