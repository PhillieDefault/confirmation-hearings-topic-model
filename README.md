# What do Supreme Court nominees talk about?

I used Python to sort 12,058 statements from Supreme Court confirmation hearings into topics, then checked who talks about what. The hearings run from 1971 to 2018.

**The short answer:** nominees lean on the role of judges. They gave that topic 21.6% of their long statements. Senators gave it 12.2%. Senators from the president's party used it more than the other side did, 14.5% to 10.4%.

![Bar chart: nominees 21.6%, senators from the president's party 14.5%, senators from the other party 10.4%, committee chairs 5.7%](results/who_talks_about_judging.png)

## Does it hold up?

Partly. I refit the model 15 more ways, with new random seeds, different hearings and different word filters. In all nine of the versions that used full hearings, nominees still came out ahead of senators. The size of the gap was another story. The ratio ran from 1.01 to 2.13, so I trust the direction and not the number.

![Dot plot of the nominee-to-senator ratio across ten versions of the model, from 1.01 to 2.13](results/robustness.png)

Small samples fell apart. With only 500 statements, two of three draws flipped the result.

## What surprised me

Privacy and technology never became a topic. "Privacy" kept landing inside topics about rights, abortion or precedent. The Court was deciding cellphone cases in those years, and the hearings barely touched them.

## What this can't tell you

- A topic is a set of words that show up together. I named them. The model didn't.
- The model can't tell a nominee who is dodging a question from one who is explaining a principle.
- Barrett and Jackson aren't in the data.

## Run it

You need Python 3 and the transcripts ([how to get them](data/README.md)).

```
pip install -r requirements.txt
python code/topic_model.py     # the 12 topics, about a minute
python code/robustness.py      # the 15 checks, 5 to 10 minutes
python code/figures.py         # the charts above
```

## What's here

| Folder | What's in it |
|---|---|
| `code/` | The scripts, in the order above. `load_data.py` does the cleaning |
| `notebooks/` | My original Colab notebooks with their output |
| `results/` | Topics, shares by speaker, every robustness run, charts |

## How it was made

This was my semester project for GVPT429 at the University of Maryland in fall 2026. I had Claude's help with the code. In December 2026 Claude reorganized the notebooks into these scripts, and rerunning them gave the same numbers as my paper.

Philip Frazier | [LinkedIn](https://www.linkedin.com/in/philip-frazier-004ab1285/)
