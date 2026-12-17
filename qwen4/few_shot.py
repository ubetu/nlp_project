"""Fixed RuSentNE demonstrations. The IDs are zero-based train row numbers."""
from collections import Counter

from annotations import norm
from run import LABELS, read


EXAMPLES = (1201, 406, 1805, 1121, 2769, 1654, 6186, 460, 5684,
            2660, 2346, 3656, 368, 942, 6118, 4114, 4237, 1508)

GUIDE = """Разметь одно упоминание из русской новости по правилам RuSentNE. Предскажи метку только для текста внутри <target>...</target>. Тип упоминания указан перед предложением.

A — отрицательная оценка или отрицательное отношение.
B — нейтрально, к этому упоминанию нет оценки.
C — положительная оценка или положительное отношение.

Учитывай и автора, и участников событий, включая цитаты. Ищи, кто к кому как относится. Прямая характеристика, аргумент, поступок или отношение могут выражать оценку и без эмоциональных слов.
Критика, обвинение, осуждение, враждебные действия и указание на проступок дают основания для A. В конфликте между сторонами отрицательное отношение может быть взаимным. Сам факт сообщения новости обычно нейтрален.
Признание заслуг, поддержка, доверие, приглашение на ответственный пост, награда, преимущество или похвала дают основания для C. Учитывай также оценку в определениях и придаточных.
Различай отношение к человеку и то, что с ним случилось. Смерть или травма сама по себе не делает отношение отрицательным. Проверь, не выражено ли при этом уважение.
Место события, принадлежность, название должности рядом с именем часто нейтральны. Если дана должность и имя, оценка обычно относится к имени. Если профессия сама обозначает оцениваемого человека, учитывай оценку этого человека.
Не переноси оценку на соседнее упоминание. Не используй репутацию и сведения извне. При отсутствии оснований для A или C выбери B.

Примеры из разметки RuSentNE:"""


GUIDE_EN = """Annotate one mention in a Russian news sentence according to the RuSentNE guidelines. Predict the label only for the span inside <target>...</target>. The mention type precedes the sentence.

A — negative evaluation or negative attitude.
B — neutral, no evaluation directed at this mention.
C — positive evaluation or positive attitude.

Consider the author and the participants, including quoted speakers. Identify who feels what toward whom. A description, argument, action or relationship can convey an evaluation without emotional language.
Criticism, accusations, condemnation, hostile acts and allegations of wrongdoing support A. Hostility between parties in a conflict may be mutual. Simply reporting news is usually neutral.
Recognition, support, trust, an invitation to a position of responsibility, an award, an advantage or praise support C. Look for evaluations in modifiers and subordinate clauses too.
Distinguish attitudes toward a person from what happens to them. Death or injury alone does not imply a negative attitude. Check for expressions of respect in the same sentence.
Locations, affiliations and job titles next to a person's name are often neutral. When both title and name appear, the evaluation usually applies to the name. When a profession itself identifies the person being evaluated, consider the attitude toward that person.
Do not transfer sentiment to a nearby mention. Ignore reputation and outside knowledge. If there is no evidence for A or C, choose B.

Examples from RuSentNE:"""


def build_prompt(language="ru"):
    guide, answer, instruction = {
        "ru": (GUIDE, "Ответ", "Теперь разметь следующий пример. Ответь одной латинской буквой A, B или C без пояснений."),
        "en": (GUIDE_EN, "Answer", "Now label the next example. Reply with exactly one Latin letter A, B or C and no explanation."),
    }[language]
    train = read("train_data.csv")
    excluded = {norm(r["sentence"]) for r in read("validation_data.csv")}
    letters = {str(y): k for k, y in LABELS.items()}
    examples = []
    counts = Counter()
    for i in EXAMPLES:
        r = train[i]
        s = r["sentence"]
        a, b = int(r["entity_pos_start_rel"]), int(r["entity_pos_end_rel"])
        if norm(s) in excluded or s[a:b] != r["entity"]:
            raise ValueError(f"Check demonstration {i}")
        letter = letters[r["label"]]
        counts[letter] += 1
        examples.append(f'{r["entity_tag"]} | {s[:a]}<target>{s[a:b]}</target>{s[b:]}\n{answer}: {letter}')
    if counts != {"A": 6, "B": 6, "C": 6} or len(set(EXAMPLES)) != 18:
        raise ValueError("Unexpected demonstration set")
    return guide + "\n\n" + "\n\n".join(examples) + "\n\n" + instruction
