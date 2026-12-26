# Part II: sort the long statements into 12 topics with LDA, then compare who uses which topic.
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from load_data import load, long_statements, PROC

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
K = 12
STOP = list(ENGLISH_STOP_WORDS.union(PROC))

sub = long_statements(load())

# 1. Count words. Keep terms in at least 25 statements and no more than 40% of them.
vec = CountVectorizer(stop_words=STOP, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", min_df=25, max_df=0.40)
X = vec.fit_transform(sub.clean)
vocab = np.array(vec.get_feature_names_out())
print('Statements:', X.shape[0], '| terms:', X.shape[1], '| words counted:', int(X.sum()))

# 2. Fit the model. random_state=0 so I get the same topics every time.
lda = LatentDirichletAllocation(n_components=K, learning_method='online', max_iter=15, learning_offset=50,
                                batch_size=512, random_state=0, n_jobs=-1).fit(X)
T = [f'topic_{k + 1}' for k in range(K)]
sub[T] = lda.transform(X)

# 3. Top words in each topic, and how much of the talk it takes up
rows = []
for k in range(K):
    top = vocab[lda.components_[k].argsort()[::-1][:10]]
    rows.append([k + 1, round(sub[T[k]].mean() * 100, 1), ' '.join(top)])
topics = pd.DataFrame(rows, columns=['topic', 'share_pct', 'top_words'])
print(topics.to_string(index=False))
topics.to_csv(os.path.join(OUT, 'topics.csv'), index=False)

# 4. Who uses each topic
who = pd.concat([sub.groupby('role')[T].mean(),
                 sub[sub.copart != ''].groupby('copart')[T].mean().rename(index={'co': 'co-party senator', 'opp': 'opposition senator'}),
                 sub[sub.role == 'nominee'].groupby('era')[T].mean().rename(index=lambda e: 'nominee ' + e)]) * 100
who.round(1).to_csv(os.path.join(OUT, 'topic_share_by_speaker.csv'), index_label='speaker')
print(who.round(1).T.to_string())
