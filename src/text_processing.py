"""Токенизация и нормализация русского текста для BM25.

Без внешних зависимостей: стеммер Портера для русского языка (вариант
Snowball) реализован на регулярных выражениях. Стемминг нужен, потому что
запрос «просроченные задачи» должен находить «просрочены» и «просрочена».
"""

from __future__ import annotations

import re
from functools import lru_cache

# --- Стеммер Портера для русского языка -----------------------------------

_VOWELS = "аеиоуыэюя"
_RVRE = re.compile(rf"^(.*?[{_VOWELS}])(.*)$")
_PERFECTIVE_GROUND = re.compile(r"((ив|ивши|ившись|ыв|ывши|ывшись)|((?<=[ая])(в|вши|вшись)))$")
_REFLEXIVE = re.compile(r"(с[яь])$")
_ADJECTIVE = re.compile(
    r"(ее|ие|ые|ое|ими|ыми|ей|ий|ый|ой|ем|им|ым|ом|его|ого|ему|ому|их|ых|ую|юю|ая|яя|ою|ею)$"
)
_PARTICIPLE = re.compile(r"((ивш|ывш|ующ)|((?<=[ая])(ем|нн|вш|ющ|щ)))$")
_VERB = re.compile(
    r"((ила|ыла|ена|ейте|уйте|ите|или|ыли|ей|уй|ил|ыл|им|ым|ен|ило|ыло|ено|ят|ует|уют|ит|ыт|ены|ить|ыть|ишь|ую|ю)"
    r"|((?<=[ая])(ла|на|ете|йте|ли|й|л|ем|н|ло|но|ет|ют|ны|ть|ешь|нно)))$"
)
_NOUN = re.compile(
    r"(а|ев|ов|ие|ье|е|иями|ями|ами|еи|ии|и|ией|ей|ой|ий|й|иям|ям|ием|ем|ам|ом|о|у|ах|иях|ях|ы|ь|ию|ью|ю|ия|ья|я)$"
)
_DERIVATIONAL = re.compile(rf".*[^{_VOWELS}]+[{_VOWELS}]+[^{_VOWELS}]+[{_VOWELS}]+.*ость?$")
_DER = re.compile(r"ость?$")
_SUPERLATIVE = re.compile(r"(ейше|ейш)$")


@lru_cache(maxsize=50_000)
def stem_ru(word: str) -> str:
    word = word.lower().replace("ё", "е")
    m = _RVRE.match(word)
    if not m:
        return word
    pre, rv = m.groups()

    temp = _PERFECTIVE_GROUND.sub("", rv, count=1)
    if temp == rv:
        rv = _REFLEXIVE.sub("", rv, count=1)
        temp = _ADJECTIVE.sub("", rv, count=1)
        if temp != rv:
            rv = _PARTICIPLE.sub("", temp, count=1)
        else:
            temp = _VERB.sub("", rv, count=1)
            rv = _NOUN.sub("", rv, count=1) if temp == rv else temp
    else:
        rv = temp

    rv = re.sub(r"и$", "", rv, count=1)
    if _DERIVATIONAL.match(rv):
        rv = _DER.sub("", rv, count=1)

    temp = re.sub(r"ь$", "", rv, count=1)
    if temp == rv:
        rv = _SUPERLATIVE.sub("", rv, count=1)
        rv = re.sub(r"нн$", "н", rv, count=1)
    else:
        rv = temp
    return pre + rv


# --- Токенизация -----------------------------------------------------------

STOPWORDS = frozenset(
    """
    и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
    только ее её мне было вот от меня еще ещё нет о из ему теперь когда даже ну вдруг ли если
    уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей
    может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз
    тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом
    один почти мой тем чтобы нее неё сейчас были куда зачем всех никогда можно при наконец
    два об другой хоть после над больше тот через эти нас про всего них какая много
    разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой
    им более всегда конечно всю между это также является какие каких каким
    the a an of to and in is for on
    """.split()
)

_TOKEN_RE = re.compile(r"[0-9a-zа-я]+(?:[-–][0-9a-zа-я]+)*")


def tokenize(text: str) -> list[str]:
    """Нижний регистр, ё→е, токены с дефисом, стоп-слова, стемминг.

    Идентификаторы и даты с цифрами (``task-002``, ``2026-12-18``, ``risk-001``)
    сохраняются целиком — это самые точные признаки для поиска.
    Слова с дефисом без цифр (``кто-то``) делятся на части.
    """
    text = text.lower().replace("ё", "е")
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        raw = raw.replace("–", "-")
        if any(ch.isdigit() for ch in raw):
            tokens.append(raw)
            continue
        for part in raw.split("-"):
            if not part or part in STOPWORDS:
                continue
            if len(part) == 1 and not part.isdigit():
                continue
            tokens.append(stem_ru(part))
    return tokens
