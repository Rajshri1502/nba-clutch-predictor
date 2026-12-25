import pandas as pd
import numpy as np
import re
from nba_api.stats.endpoints import leaguegamefinder
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)
gamefinder= leaguegamefinder.LeagueGameFinder(season_nullable="2025-26", season_type_nullable="Regular Season", 
                                              league_id_nullable="00")
games_df= gamefinder.get_data_frames()[0]
seed=42
file_path="shots_2025_26_regular.csv"
games=pd.read_csv(file_path, dtype={"game_id": str})

#converting raw strings like 'np.int64(163011)' from json file into numbers. 
# he pattern in re.findall() extracts the numbers, the numbers are converted to ints,
#  and then a set collects them all for a lineup of 1 row in the dataset
home_lineups=games["home_team_lineup"].apply(lambda s: set(int(num) 
                                            for num in re.findall(r"(?<![a-zA-Z0-9_])-?\d+",s)))
away_lineups=games["away_team_lineup"].apply(lambda s: set(int(num) 
                                            for num in re.findall(r"(?<![a-zA-Z0-9_])-?\d+",s)))

#creating masks for home and away lineups returns true only if lineups are faulty
home_lineups=home_lineups.apply(lambda x: len(x)!=5)
away_lineups=away_lineups.apply(lambda x: len(x)!=5)

#combine the masks and then flip them, this filters the dataframe to rows where only 5 man lineups are present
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

def create_mask(ids):
    """ return the masked dataframe for train, val and test
    
    Args:
        ids (np.ndarray): numpy array containing ids for train/val/test
    
    Returns:
        pd.Dataframe: rows of games whose game_id is in ids """
    mask=games["game_id"].isin(ids)
    return games[mask]

train=create_mask(train_ids)
val=create_mask(val_ids)
test=create_mask(test_ids)

#baseline: guessing each team's highest shot taker, group training data by shooter_id and team_id, 
#then count shooter_id: this gives the count for every shooter_id for every team. After grouping, 
# pick the shooter_id with the max count to find each team's highest volume shot taker.
grouped= train.groupby(["team_id", "shooter_id"])["shooter_id"].count() 
#After grouping, pick the shooter_id with the max count to find each team's highest volume shot taker.
top_shooters= grouped.groupby(level="team_id").idxmax().str[1]

#add a guess column that contains the top shooter 
#for each team as a guess for being the shooter for that row in val.
val["guess"]= val["team_id"].map(top_shooters)

#check baseline accuracy
correct=0
for row in val.itertuples():
    if row.shooter_id==row.guess:
        correct+=1
accuracy=(correct/val["shooter_id"].count())*100
print(accuracy)

#filter all rows where "MATCHUP" contains "vs. " 
#(if a row contains it, then the team_id is of the home team for that row).
vs_columns=games_df[games_df["MATCHUP"].str.contains("vs. ", na=False, case=False)]
#list of all game_ids whose rows contain "vs. " in "MATCHUP"
vs_games=list(vs_columns["GAME_ID"])
# mask to filter games_df using vs_games.
game_mask= games_df["GAME_ID"].isin(vs_games)
# filtered dataframe using the mask.
different_games=(games_df[~game_mask])
# exceptions which were played at neutral venues; NBA designated teams after '@' as home teams.
matchups=different_games["MATCHUP"].str.split("@ ")
# extract home teams
extracted_team=matchups.str[1]
# create mask to filter games played at neutral venues.
alt_mask= different_games["TEAM_ABBREVIATION"]==extracted_team
# filter dataframe using the mask.
matchups_final=different_games[alt_mask]
# home team lookup table, formed by combining home team rows("vs. " rows)
# and neutral venue rows(home= team after the '@')
home_team_table= pd.concat([vs_columns, matchups_final])
# set "GAME_ID" as index for home team table, so .map() can use it to search for a "TEAM_ID".
index= home_team_table.set_index("GAME_ID")["TEAM_ID"]
# add column "home_team_id" to val using .map()
val["home_team_id"]= val["game_id"].map(index)

