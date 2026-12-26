# Load and clean the R Street hearing transcripts.
# Every script here starts with this so the cleaning is the same each time.
import io, os, re
import numpy as np
import pandas as pd

PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'hearings.csv')

# the speaker label that opens each row, like "Senator HARRIS." or "Chairman GRASSLEY [continuing]."
LABEL = re.compile(r"^\s*(?:[A-Z][A-Za-z\.]*\s+){0,3}[A-Z][A-Z'\-]{1,}(?:\s+[A-Z][A-Z'\-]+)*\s*(?:\[[^\]]*\])?\.\s+")

# stop words I added to scikit-learn's English list: procedural words, then names
PROC = ['senator','judge','court','chairman','mr','ms','think','know','just','say','said','going','question',
 'questions','thank','yes','don','didn','did','does','doesn','ve','ll','let','way','sure','really','want','like',
 'time','thing','things','make','look','come','right','case','cases','supreme','committee','hearing','nomination',
 'nominee','justice','mean','yeah','okay','would','could','one','well','also','us','ask','asked','answer','point',
 'minutes','minute','good','lot','believe','view','views','issue','issues','important','understand','people','years',
 'year','get','go','got','fact','certainly','matter','great','different','particular','person','try','talk','talking',
 'talked','discuss','record','respond','senators',
 'kennedy','biden','thurmond','hatch','leahy','grassley','feinstein','specter','kavanaugh','gorsuch','bork','thomas',
 'souter','alito','roberts','sotomayor','kagan','breyer','ginsburg','scalia','rehnquist','stevens','connor','powell',
 'durbin','schumer','graham','kohl','sessions','cornyn','metzenbaum','heflin','simpson','dewine','kyl','cruz','lee',
 'whitehouse','klobuchar','franken','coons','blumenthal','hirono','booker','harris','tillis','sasse','flake','ted',
 'joe','dick','orrin']


def load():
    """All 35,590 statements, cleaned, with a speaker role on each one."""
    # the file is saved in an old Mac encoding, so decode it that way and swap out the curly punctuation
    raw = open(PATH, 'rb').read().decode('mac_roman')
    for a, b in {'\u2014': ' - ', '\u2013': '-', '\u2018': "'", '\u2019': "'",
                 '\u201c': '"', '\u201d': '"', '\u2026': '...'}.items():
        raw = raw.replace(a, b)
    df = pd.read_csv(io.StringIO(raw))
    df.columns = ['total', 'order', 'year', 'hearing', 'title', 'party', 'speaker', 'text']
    df['text'] = df.text.astype(str)
    df['clean'] = df.text.str.replace(LABEL, '', regex=True)
    df['words'] = df.clean.str.findall(r"[A-Za-z']+").str.len()

    t = df.title.astype(str).str.lower()
    df['role'] = np.where(t.str.contains('chair'), 'chair',
                 np.where(t.str.contains('senator'), 'senator',
                 np.where(t.str.contains('nominee'), 'nominee', 'other')))

    # a nominee's "party" is the party of the president who picked them
    nompty = df[df.role == 'nominee'].groupby('hearing').party.agg(lambda s: s.mode().iat[0])
    df['nomparty'] = df.hearing.map(nompty)
    # Thomas II and Kavanaugh II are the reopened hearings, which are mostly witnesses
    df['second'] = df.hearing.str.contains(r' II$')
    return df


def long_statements(df):
    """The 12,058 statements the model uses: 50+ words, first-round hearings, no outside witnesses."""
    sub = df[(~df.second) & (df.role.isin(['senator', 'chair', 'nominee'])) & (df.words >= 50)].copy()
    sub['era'] = np.where(sub.year >= 2005, '2005-2018', '1971-1994')
    sub['copart'] = np.where(sub.role.eq('senator') & sub.party.eq(sub.nomparty), 'co',
                    np.where(sub.role.eq('senator') & sub.party.isin(['R', 'D']), 'opp', ''))
    return sub


if __name__ == '__main__':
    df = load()
    sub = long_statements(df)
    print('All statements:', len(df))
    print('Used in the model:', len(sub))
    print(sub.role.value_counts())
