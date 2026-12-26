# Part III: does the main finding survive when I change the model?
# Refits the Part II model with one change at a time and saves a row for each run.
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from load_data import load, long_statements, PROC

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
STOP = list(ENGLISH_STOP_WORDS.union(PROC))

# the ten top words of the judicial-role topic in Part II
ROLE = 'congress law courts judicial judges legislative constitutional power precedent branch'.split()

sub = long_statements(load())
rows = []


def test(name, data, k=12, seed=0, stop=STOP, min_df=25, max_df=0.40):
    vec = CountVectorizer(stop_words=stop, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", min_df=min_df, max_df=max_df)
    X = vec.fit_transform(data.clean)
    lda = LatentDirichletAllocation(n_components=k, learning_method='online', max_iter=15, learning_offset=50,
                                    batch_size=512, random_state=seed, n_jobs=-1).fit(X)
    theta = lda.transform(X)
    vocab = np.array(vec.get_feature_names_out())

    # LDA numbers its topics at random, so find the one that shares the most words with Part II's
    tops = [vocab[row.argsort()[::-1][:20]] for row in lda.components_]
    match = [len(set(ROLE) & set(top)) for top in tops]
    j = int(np.argmax(match))
    share = pd.Series(theta[:, j] * 100, index=data.index)

    nom, sen = share[data.role == 'nominee'].mean(), share[data.role == 'senator'].mean()
    rows.append({'run': name, 'statements': X.shape[0], 'terms': X.shape[1], 'words_matched': match[j],
                 'nominee_pct': round(nom, 1), 'senator_pct': round(sen, 1), 'ratio': round(nom / sen, 2),
                 'co_party_pct': round(share[data.copart == 'co'].mean(), 1),
                 'opposition_pct': round(share[data.copart == 'opp'].mean(), 1)})
    print(f'{name:36} nominee {nom:5.1f}%  senator {sen:5.1f}%  ratio {nom / sen:.2f}', flush=True)


test('Baseline (Part II model)', sub)
for s in [1, 2, 3]:
    test(f'Random seed {s}', sub, seed=s)
test('Without Bork and Kavanaugh', sub[~sub.hearing.isin(['Judge Robert Bork', 'Brett M. Kavanaugh'])])
test('2005 to 2018 only', sub[sub.year >= 2005], min_df=12)
test('Stop words kept', sub, stop=PROC)
test('Rare-word cutoff of 10', sub, min_df=10)
test('Common-word cap of 20%', sub, max_df=0.20)
test('Twenty topics', sub, k=20)
for n in [500, 2000]:
    for s in [1, 2, 3]:
        test(f'Random sample of {n}, draw {s}', sub.sample(n, random_state=s), seed=s,
             min_df=max(3, round(25 * n / len(sub))))

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'robustness.csv'), index=False)
