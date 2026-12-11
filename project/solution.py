#!/usr/bin/env python3
"""Финальный YetiRank с текстовыми признаками и скором BGE для VK MARCO."""

import argparse
import re
from collections import Counter
from math import log1p
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

tokenize = re.compile(r"(?u)\b\w\w+\b").findall
SEED = 42
MODEL_ID = "BAAI/bge-reranker-v2-m3"
BATCH_SIZE = 8
MAX_LENGTH = 256


continuation = bytes(range(0x80, 0xC0)).decode("cp1251", errors="ignore")
broken_text = re.compile(r"(?:[РС][" + re.escape(continuation) + r"]){2,}")

def fix_encoding(text):
    def restore(match):
        return match.group().encode("cp1251").decode("utf-8")

    return broken_text.sub(restore, text)


def read_queries(path):
    queries = {}
    with path.open(encoding='utf-8') as file:
        for line in file:
            query_id, query = line.rstrip('\r\n').split('\t', 1)
            queries[int(query_id)] = fix_encoding(query)
    return queries


def documents(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            fields = line.rstrip("\r\n").split("\t", 3)
            fields.extend([""] * (4 - len(fields)))
            yield fields[0], fields[1], fix_encoding(fields[2]), fix_encoding(fields[3])


def position_features(words, query, bigrams):
    first_hit = 0.0
    for i, word in enumerate(words):
        if word in query:
            first_hit = 1 / (i + 1)
            break
    matched = bigrams.intersection(zip(words, words[1:]))
    return first_hit, len(matched) / max(len(bigrams), 1)


def url_terms(url):
    try:
        parts = urlsplit(url if "://" in url or url.startswith("//") else "//" + url)
        host = parts.hostname or ""
    except ValueError:
        return set(), set()
    return set(tokenize(host.lower())), set(tokenize(unquote(parts.path).lower()))


def bm25(tf, weight):
    return weight * tf / (1.2 + tf)


def bm25_features(query, title_counts, body_counts, title_len, body_len, avg_title, avg_body, idf):
    title_norm = 0.7 + 0.3 * title_len / avg_title
    body_norm = 0.25 + 0.75 * body_len / avg_body
    combined = 0.0
    title_score = body_score = 0.0

    for word, count in query.items():
        t = title_counts[word] / title_norm
        b = body_counts[word] / body_norm
        weight = count * idf[word] * 2.2
        combined += bm25(5 * t + b, weight)
        title_score += bm25(t, weight)
        body_score += bm25(b, weight)

    return [combined, title_score, body_score]


def build_features(train, test, queries, docs_path):
    query_tokens = {qid: tokenize(query.lower()) for qid, query in queries.items()}
    query_tf = {qid: Counter(tokens) for qid, tokens in query_tokens.items()}
    vocabulary = {word for words in query_tokens.values() for word in words}

    df = Counter()
    total_title = total_body = n_docs = 0

    for _, _, title, body in documents(docs_path):
        title_words = tokenize(title.lower())
        body_words = tokenize(body.lower())
        total_title += len(title_words)
        total_body += len(body_words)
        n_docs += 1
        df.update((set(title_words) | set(body_words)) & vocabulary)

    avg_title = max(total_title / n_docs, 1)
    avg_body = max(total_body / n_docs, 1)
    idf = {word: log1p((n_docs - df[word] + 0.5) / (df[word] + 0.5)) for word in vocabulary}

    query_mass = {qid: sum(idf[word] for word in counts) for qid, counts in query_tf.items()}
    query_bigrams = {qid: set(zip(words, words[1:])) for qid, words in query_tokens.items()}

    extra_cols = [
        'title_bm25', 'body_bm25', 'title_coverage', 'body_coverage',
        'title_phrase', 'title_length', 'body_length', 'title_idf_coverage',
        'body_idf_coverage', 'title_first_hit', 'title_bigram_coverage',
        'lead_first_hit', 'lead_bigram_coverage', 'host_coverage', 'path_coverage'
    ]
    lex_cols = ['bm25f_w5'] + extra_cols
    columns = lex_cols

    pairs = pd.concat([train[['QueryId', 'DocumentId']], test[['QueryId', 'DocumentId']]],
                      ignore_index=True)
    rows_by_doc = pairs.groupby('DocumentId', sort=False).indices
    qids = pairs['QueryId'].to_numpy()

    values = np.full((len(pairs), len(columns)), np.nan, dtype=np.float32)
    passages = {}

    for doc_id, url, title, body in documents(docs_path):
        if doc_id not in rows_by_doc:
            continue

        title_words = tokenize(title.lower())
        body_words = tokenize(body.lower())
        title_counts, body_counts = Counter(title_words), Counter(body_words)
        title_len, body_len = len(title_words), len(body_words)
        padded_title = ' ' + ' '.join(title_words) + ' '
        lead = body_words[:256]
        host, path = url_terms(url)
        passages[doc_id] = (title[:512] + ' ' + body[:1500]).strip()

        for row in rows_by_doc[doc_id]:
            qid = qids[row]
            query = query_tf[qid]
            size = max(len(query), 1)
            mass = query_mass[qid] or 1.0
            in_title = [word for word in query if word in title_counts]
            in_body = [word for word in query if word in body_counts]
            phrase = ' ' + ' '.join(query_tokens[qid]) + ' '

            scores = bm25_features(query, title_counts, body_counts, title_len, body_len, avg_title, avg_body, idf)
            values[row] = scores + [
                len(in_title) / size, len(in_body) / size, bool(query) and phrase in padded_title,
                title_len, body_len, sum(idf[w] for w in in_title) / mass,
                sum(idf[w] for w in in_body) / mass,
                *position_features(title_words, query, query_bigrams[qid]),
                *position_features(lead, query, query_bigrams[qid]),
                len(host.intersection(query)) / size, len(path.intersection(query)) / size
            ]

    assert np.isfinite(values).all(), 'Для части кандидатов не нашлось признаков в корпусе'
    X = pd.DataFrame(values[:len(train)], columns=columns)
    X_test = pd.DataFrame(values[len(train):], columns=columns)

    return X, X_test, passages


def fit_ranker(frame, targets, ids):
    model = CatBoostRanker(loss_function="YetiRank", iterations=400, depth=6,
                           learning_rate=0.05, random_seed=SEED,
                           verbose=False, allow_writing_files=False)
    model.fit(Pool(frame, label=targets, group_id=ids))
    return model


def add_neural_feature(X, X_test, train, test, queries, passages):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    encoder = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(device).eval()
    if device.type == "cuda":
        encoder.half()

    @torch.inference_mode()
    def neural_scores(frame):
        result = np.empty(len(frame), dtype=np.float32)
        for start in range(0, len(frame), BATCH_SIZE):
            batch = frame.iloc[start:start + BATCH_SIZE]
            tokens = tokenizer([queries[q] for q in batch.QueryId], [passages[d] for d in batch.DocumentId],
                               padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            logits = encoder(**tokens.to(device)).logits
            result[start:start + len(batch)] = logits.reshape(-1).float().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Кросс-энкодер вернул неконечные скоры")
        return result

    unique_queries = np.unique(train.QueryId)
    pilot_ids = np.random.default_rng(SEED).choice(unique_queries, size=min(100, len(unique_queries)), replace=False)
    pilot = train.QueryId.isin(pilot_ids)
    X.loc[pilot, "neural"] = neural_scores(train.loc[pilot])
    X.loc[~pilot, "neural"] = neural_scores(train.loc[~pilot])
    X_test["neural"] = neural_scores(test)


def main(data_dir, submission_file):
    train = pd.read_csv(
        data_dir / 'vkmarco-doctrain-qrels.tsv', sep=r'\s+', header=None,
        names=['QueryId', 'Unused', 'DocumentId', 'Label'], dtype={'DocumentId': str}
    ).drop(columns='Unused')
    train = train.sort_values('QueryId', kind='stable').reset_index(drop=True)
    test = pd.read_csv(data_dir / 'objects.csv', dtype={'DocumentId': str})

    print(len(train), 'пар на', train['QueryId'].nunique(), 'обучающих запросов')
    print(len(test), 'пар в тесте')

    train_queries = read_queries(data_dir / 'vkmarco-doctrain-queries.tsv')
    test_queries = read_queries(data_dir / 'vkmarco-doceval-queries.tsv')
    assert train_queries.keys().isdisjoint(test_queries)
    assert set(train['QueryId']) <= train_queries.keys()
    assert set(test['QueryId']) <= test_queries.keys()
    assert train['QueryId'].nunique() == 14_543, 'Нужны qrels финального соревнования'
    assert train['Label'].isin([0, 1, 2, 3]).all()
    assert not train.duplicated(['QueryId', 'DocumentId']).any()
    assert test['ObjectId'].is_unique
    queries = train_queries | test_queries
    X, X_test, passages = build_features(train, test, queries, data_dir / 'vkmarco-docs.tsv')
    add_neural_feature(X, X_test, train, test, queries, passages)
    model = fit_ranker(X, train.Label, train.QueryId)
    scores = model.predict(X_test)

    sample = pd.read_csv(data_dir / "sample_submission.csv")
    assert list(sample.columns) == ["ObjectId", "Score"]
    assert sample.ObjectId.is_unique and set(sample.ObjectId) == set(test.ObjectId)
    scores_by_id = pd.Series(scores, index=test.ObjectId)
    submission = sample[["ObjectId"]].copy()
    submission["Score"] = submission.ObjectId.map(scores_by_id)
    assert np.isfinite(submission.Score).all()
    submission.to_csv(submission_file, index=False)
    print(submission_file, len(submission), "строк")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path, help='Папка с данными финального соревнования')
    parser.add_argument('--submission_file', type=Path, required=True, help='Путь для готового CSV')
    args = parser.parse_args()
    main(args.data_dir, args.submission_file)
