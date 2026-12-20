import pandas as pd
import numpy as np
import re
seed=42
file_path="shots_2025_26_regular.csv"
games=pd.read_csv(file_path)
'''converting raw strings like 'np.int64(163011)' from json file into numbers.
r"(?<![a-zA-Z0-9_])-?\d+" in re.findall() extracts the numbers, the numbers
are converted to ints, and then a set collects them all for a lineup of 1 row in the dataset'''
home_lineups=games["home_team_lineup"].apply(lambda s: set(int(num) for num in re.findall(r"(?<![a-zA-Z0-9_])-?\d+",s)))
away_lineups=games["away_team_lineup"].apply(lambda s: set(int(num) for num in re.findall(r"(?<![a-zA-Z0-9_])-?\d+",s)))
'''creating masks for home and away lineups
returns true only if lineups are faulty'''
home_lineups=home_lineups.apply(lambda x: len(x)!=5)
away_lineups=away_lineups.apply(lambda x: len(x)!=5)
'''combine the masks and then flip them.
this filters the dataframe to rows where only 5 man lineups
are present.'''
games=games[~(home_lineups | away_lineups)]
game_ids=games["game_id"].unique()
#shuffle the games before splitting into training, validation and testing
rng=np.random.default_rng(seed)
rng.shuffle(game_ids)
total=int(games["game_id"].nunique())
#split game ids into training, validation, testing
train_end=int(0.7*total)
val_end=int((0.15*total)+train_end)
train_ids=game_ids[0:train_end]
val_ids=game_ids[train_end:val_end]
test_ids=game_ids[val_end:]

'''function to create masks for each of the 3 sets.
use this to pull shot rows from dataframe into the 3 sets'''
def create_mask(ids):
    mask=games["game_id"].isin(ids)
    return games[mask]
train=create_mask(train_ids)
val=create_mask(val_ids)
test=create_mask(test_ids)
