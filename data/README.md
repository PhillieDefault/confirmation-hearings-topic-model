# Getting the data

The transcripts come from the R Street Institute and aren't included here, because they aren't mine to share.

1. Go to [Supreme Court Confirmation Hearing Transcripts, As Data](https://www.rstreet.org/research/supreme-court-confirmation-hearing-transcripts-as-data/).
2. Download the CSV. I used the version dated March 22, 2022.
3. Save it in this folder as `hearings.csv`.

There is one row per statement: 35,590 rows from 19 transcripts, 1971 to 2018. Amy Coney Barrett (2020) and Ketanji Brown Jackson (2022) aren't in it.

The file uses an old Mac text encoding, so a plain `read_csv` turns dashes and curly quotes into junk. `code/load_data.py` fixes that.
