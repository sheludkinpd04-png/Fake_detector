import re
import simplemma

STOP_WORDS = set([
    'и', 'в', 'во', 'не', 'что', 'на', 'я', 'с', 'со', 'как', 'а', 'то', 'все',
    'она', 'так', 'его', 'но', 'да', 'ты', 'к', 'у', 'же', 'вы', 'за', 'бы',
    'по', 'только', 'ее', 'мне', 'было', 'вот', 'от', 'меня', 'еще', 'нет',
    'о', 'из', 'ему', 'теперь', 'когда', 'даже', 'ну', 'вдруг', 'ли', 'если',
    'уже', 'или', 'ни', 'быть', 'был', 'него', 'до', 'вас', 'нибудь', 'опять',
    'уж', 'вам', 'ведь', 'там', 'потом', 'себя', 'ничего', 'ей', 'может', 'они',
    'тут', 'где', 'есть', 'надо', 'ней', 'для', 'мы', 'тебя', 'их', 'чем', 'была',
    'сам', 'чтоб', 'без', 'будто', 'чего', 'раз', 'тоже', 'себе', 'под', 'будет',
    'ж', 'тогда', 'кто', 'этот', 'того', 'потому', 'этого', 'какой', 'совсем',
    'ним', 'здесь', 'этом', 'один', 'почти', 'мой', 'тем', 'чтобы', 'нее', 'сейчас',
    'были', 'куда', 'зачем', 'всех', 'никогда', 'можно', 'при', 'наконец', 'два',
    'об', 'другой', 'хоть', 'после', 'над', 'больше', 'тот', 'через', 'эти', 'нас',
    'про', 'всего', 'них', 'какая', 'много', 'разве', 'три', 'эту', 'моя', 'впрочем',
    'хорошо', 'свою', 'этой', 'перед', 'иногда', 'лучше', 'чуть', 'том', 'нельзя',
    'такой', 'им', 'более', 'всегда', 'конечно', 'всю', 'между', 'однако', 'должен'
])

LANGS = ['ru', 'en', 'be']


def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def lemmatize_text(text):
    words = text.split()
    lemmatized_words = []
    for word in words:
        if word in STOP_WORDS:
            continue
        if len(word) < 2:
            continue
        try:
            lemmatized = simplemma.lemmatize(word, lang='ru')
            if lemmatized == word and len(word) > 3:
                for lang in LANGS[1:]:
                    candidate = simplemma.lemmatize(word, lang=lang)
                    if candidate != word:
                        lemmatized = candidate
                        break
            lemmatized_words.append(lemmatized)
        except:
            lemmatized_words.append(word)
    return ' '.join(lemmatized_words)


def preprocess_text(text, do_lemmatize=True):
    cleaned = clean_text(text)
    if do_lemmatize and cleaned:
        processed = lemmatize_text(cleaned)
    else:
        processed = cleaned
    if not processed:
        processed = cleaned
    return processed