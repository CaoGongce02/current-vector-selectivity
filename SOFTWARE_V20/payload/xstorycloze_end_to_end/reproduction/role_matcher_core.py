from __future__ import annotations

import hashlib
import math
import unicodedata
from dataclasses import dataclass

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:  # input reconstruction does not require the matcher dependency
    Levenshtein = None

SEED = "XSC96-A-role-matcher-v1-20260803"
HEADER = ("InputStoryid", "InputSentence1", "InputSentence2", "InputSentence3", "InputSentence4", "RandomFifthSentenceQuiz1", "RandomFifthSentenceQuiz2", "AnswerRightEnding")


@dataclass(frozen=True)
class Metadata:
    story_id: str
    answer: int
    line_number: int


def digest(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def eval_metadata_from_bytes(raw: bytes, line_number: int) -> Metadata:
    raw = raw.rstrip(b"\r\n")
    first, last = raw.find(b"\t"), raw.rfind(b"\t")
    if first <= 0 or last <= first:
        raise AssertionError(f"invalid metadata TSV line {line_number}")
    story_id = raw[:first].decode("utf-8")
    answer = raw[last + 1 :].decode("ascii")
    if answer not in {"1", "2"}:
        raise AssertionError(f"invalid answer metadata at line {line_number}")
    return Metadata(story_id, int(answer), line_number)


def ranked(rows: list[Metadata], stratum: str) -> list[Metadata]:
    return sorted(rows, key=lambda row: (digest(SEED, stratum, row.answer, row.story_id), row.story_id))


def choose_eval_roles(metadata: list[Metadata]) -> tuple[list[Metadata], list[Metadata], list[Metadata]]:
    if len(metadata) != 1511 or len({row.story_id for row in metadata}) != 1511:
        raise AssertionError("eval metadata must have exactly 1511 unique story IDs")
    targets: list[Metadata] = []
    donors: list[Metadata] = []
    for answer in (1, 2):
        pool = ranked([row for row in metadata if row.answer == answer], "eval-target")
        if len(pool) < 176:
            raise AssertionError(f"insufficient answer-{answer} pool")
        chosen_targets = pool[:48]
        targets.extend(chosen_targets)
        target_ids = {row.story_id for row in chosen_targets}
        donors.extend(ranked([row for row in pool if row.story_id not in target_ids], "eval-donor")[:128])
    target_ids, donor_ids = {row.story_id for row in targets}, {row.story_id for row in donors}
    if len(targets) != 96 or len(donors) != 256 or target_ids & donor_ids:
        raise AssertionError("target/donor allocation invariant failed")
    reserve = [row for row in metadata if row.story_id not in target_ids | donor_ids]
    if len(reserve) != 1159:
        raise AssertionError("untouched eval reserve must have 1159 rows")
    return sorted(targets, key=lambda row: row.story_id), sorted(donors, key=lambda row: row.story_id), sorted(reserve, key=lambda row: row.story_id)


def choose_train_roles(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    if len(rows) != 360 or len({row["InputStoryid"] for row in rows}) != 360:
        raise AssertionError("train must have exactly 360 unique story IDs")
    ordered = sorted(rows, key=lambda row: (digest(SEED, "train", row["AnswerRightEnding"], row["InputStoryid"]), row["InputStoryid"]))
    return {"formation": ordered[:256], "development_instrument": ordered[256:320], "train_reserve": ordered[320:]}


def swap_flag(story_id: str) -> bool:
    return bool(int(digest(SEED, "swap", story_id)[-1], 16) & 1)


def presented_gold(answer: int, swapped: bool) -> int:
    if answer not in {1, 2}:
        raise AssertionError("answer must be 1 or 2")
    return 3 - answer if swapped else answer


def render(row: dict[str, str], swapped: bool) -> str:
    candidates = [row["RandomFifthSentenceQuiz1"], row["RandomFifthSentenceQuiz2"]]
    if swapped:
        candidates.reverse()
    return "\n".join(("Story:", f"1. {row['InputSentence1']}", f"2. {row['InputSentence2']}", f"3. {row['InputSentence3']}", f"4. {row['InputSentence4']}", f"Candidate A: {candidates[0]}", f"Candidate B: {candidates[1]}"))


def normalize(text: str) -> str:
    characters = []
    for char in unicodedata.normalize("NFKC", text).casefold():
        category = unicodedata.category(char)
        characters.append(" " if category.startswith("P") or category.startswith("Z") or char.isspace() else char)
    return " ".join("".join(characters).split())


def trigrams(text: str) -> set[str]:
    text = normalize(text)
    return {text[index:index + 3] for index in range(len(text) - 2)} if len(text) >= 3 else ({text} if text else set())


def jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left or right else 1.0


def levenshtein_similarity(left: str, right: str) -> float:
    if Levenshtein is None:
        raise RuntimeError("rapidfuzz is required to rebuild the donor matching")
    return float(Levenshtein.normalized_similarity(normalize(left), normalize(right)))


def word_count(text: str) -> int:
    return max(1, len(normalize(text).split()))


def ratio(left: float, right: float) -> float:
    return max(left, right) / max(min(left, right), 1e-12)


def edge_metrics(target: dict[str, object], donor: dict[str, object]) -> dict[str, float | bool]:
    cosine = float(target["embedding"] @ donor["embedding"])
    char_ratio = ratio(float(target["char_length"]), float(donor["char_length"]))
    words_ratio = ratio(float(target["words"]), float(donor["words"]))
    norm_ratio = ratio(float(target["embedding_norm"]), float(donor["embedding_norm"]))
    trigram_similarity = jaccard(target["trigrams"], donor["trigrams"])
    edit_similarity = levenshtein_similarity(str(target["rendered"]), str(donor["rendered"]))
    accepted = int(target["answer"]) == int(donor["answer"]) and str(target["story_id"]) != str(donor["story_id"]) and cosine >= 0.25 and char_ratio <= 1.75 and words_ratio <= 1.75 and trigram_similarity <= 0.80 and edit_similarity <= 0.92
    cost = (1 - cosine) + .35 * abs(math.log(char_ratio)) + .20 * abs(math.log(words_ratio)) + .10 * abs(math.log(norm_ratio))
    return {"cosine": cosine, "char_length_ratio": char_ratio, "word_length_ratio": words_ratio, "embedding_norm_ratio": norm_ratio, "char_trigram_jaccard": trigram_similarity, "normalized_levenshtein_similarity": edit_similarity, "accepted": accepted, "cost": cost}


def max_cardinality(adjacency: list[list[int]], donor_count: int) -> int:
    owners = [-1] * donor_count
    def find(target: int, seen: list[bool]) -> bool:
        for donor in adjacency[target]:
            if seen[donor]:
                continue
            seen[donor] = True
            if owners[donor] == -1 or find(owners[donor], seen):
                owners[donor] = target
                return True
        return False
    return sum(find(target, [False] * donor_count) for target in range(len(adjacency)))
