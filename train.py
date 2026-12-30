import pandas as pd
import numpy as np
import re
from nba_api.stats.endpoints import leaguegamefinder
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)
seed=42
file_path="shots_2025_26_regular.csv"
def convert_clock(clock):
    """Returns the time left on the clock in seconds, PT11M34.00S -> 694"""
    time_list=re.findall(r"\d+", clock)
    total_seconds=(int(time_list[0])*60) + int(time_list[1])
    return total_seconds

def create_mask(ids):
    """ return the masked dataframe for train, val and test
    
    Args:
        ids (np.ndarray): numpy array containing ids for train/val/test
    
    Returns:
        pd.Dataframe: rows of games whose game_id is in ids """
    mask=games["game_id"].isin(ids)
    return games[mask]

def check_accuracy(table,guess_column):
    """Return the accuracy of a guess"""
    comparision=table["shooter_id"]==table[guess_column]
    correct=comparision.sum()
    accuracy=(correct/table["shooter_id"].count())*100
    return accuracy

def get_shooting_lineup(row):
    """Return the shooting team's lineup"""
    if row.team_id==row.home_team_id:
        lineup=row.home_team_lineup
    else:
        lineup=row.away_team_lineup
    return lineup
    
def get_highest_volume_shooter(row, shot_counts):
    """Return the highest volume shooter(in training games) that is on the floor.
    
    Args:
        row (pd.Series): shot row containing team_id, home_team_id, home_team_lineup, away_team_lineup
        shot_counts (pd.Series): shot counts/ shot shares of each player for each team
        
    Returns:
        int: ID of the highest volume shooter that is in the lineup right now
    """
    lineup=get_shooting_lineup(row)    
    best_count=0
    # set best_shooter to the first player in the lineup,
    # in case all 5 players in the lineup do not have a shot in train
    lineup_list=list(lineup)
    best_shooter=lineup_list[0]
    for shooter in lineup:
        if shot_counts.get((row.team_id, shooter),0)>best_count:
            best_count= shot_counts.get((row.team_id,shooter),0)
            best_shooter=shooter
    return best_shooter

def  get_clutch_rows(table):
    """Returns table with only clutch rows(4th quarter or OT,
      300 seconds or less left on clock, score difference of 5 or less)"""
    quarter_mask=table["quarter"]>=4
    clock_mask=table["clock_seconds"]<=300
    score_mask=abs(table["score_difference"])<=5
    return table[quarter_mask & clock_mask & score_mask]

gamefinder= leaguegamefinder.LeagueGameFinder(season_nullable="2025-26", season_type_nullable="Regular Season", 
                                              league_id_nullable="00")
games_df= gamefinder.get_data_frames()[0]
games=pd.read_csv(file_path, dtype={"game_id": str})
#converting raw strings like 'np.int64(163011)' from csv file into numbers. 
# the pattern in re.findall() extracts the numbers, the numbers are converted to ints,
# and then a set collects them all for a lineup of 1 row in the dataset
home_lineups=games["home_team_lineup"].apply(lambda s: set(int(num) 
                                            for num in re.findall(r"(?<![a-zA-Z0-9_])-?\d+",s)))
away_lineups=games["away_team_lineup"].apply(lambda s: set(int(num) 
                                            for num in re.findall(r"(?<![a-zA-Z0-9_])-?\d+",s)))
#creating masks for home and away lineups returns true only if lineups are faulty
home_lineups_mask=home_lineups.apply(lambda x: len(x)!=5)
away_lineups_mask=away_lineups.apply(lambda x: len(x)!=5)
games["home_team_lineup"]= home_lineups
games["away_team_lineup"]= away_lineups
#combine the masks and then flip them, this filters the dataframe to rows where only 5 man lineups are present
games=games[~(home_lineups_mask | away_lineups_mask)]

games["clock_seconds"]=games["clock"].apply(convert_clock)
#filter all rows where "MATCHUP" contains "vs. " 
#(if a row contains it, then the team_id is of the home team for that row).
vs_columns=games_df[games_df["MATCHUP"].str.contains("vs. ", na=False, case=False)]
vs_games=list(vs_columns["GAME_ID"])
game_mask= games_df["GAME_ID"].isin(vs_games)
different_games=(games_df[~game_mask])
# exceptions which were played at neutral venues; NBA designated teams after '@' as home teams.
matchups=different_games["MATCHUP"].str.split("@ ")
extracted_team=matchups.str[1]
# create mask to filter games played at neutral venues.
alt_mask= different_games["TEAM_ABBREVIATION"]==extracted_team
matchups_final=different_games[alt_mask]
# home team lookup table, formed by combining home team rows("vs. " rows)
# and neutral venue rows(home= team after the '@')
home_team_table= pd.concat([vs_columns, matchups_final])
# set "GAME_ID" as index for home team table, so .map() can use it to search for a "TEAM_ID".
index= home_team_table.set_index("GAME_ID")["TEAM_ID"]
games["home_team_id"]=games["game_id"].map(index)
# shuffle and split by game and not by row, because shots from the same game are alike
# if one game were in both train and val, the score would look better than it really is
game_ids=np.asarray(games["game_id"].unique())
rng=np.random.default_rng(seed)
rng.shuffle(game_ids)
total=int(games["game_id"].nunique())
assert len(set(game_ids))==1230, "shuffle repeated a game"
train_end=int(0.7*total)
val_end=int((0.15*total)+train_end)
train_ids=game_ids[0:train_end]
val_ids=game_ids[train_end:val_end]
test_ids=game_ids[val_end:]
train=create_mask(train_ids)
val=create_mask(val_ids)
test=create_mask(test_ids)
#baseline: guessing each team's highest shot taker, group training data by shooter_id and team_id, 
#then count shooter_id: this gives the count for every shooter_id for every team. After grouping, 
#pick the shooter_id with the max count to find each team's highest volume shot taker.
grouped= train.groupby(["team_id", "shooter_id"])["shooter_id"].count()
#pandas lines up tables by index name when dividing; one table said shooter_id
#and the other shooting_lineup, so they needed the same name
grouped.index= grouped.index.set_names("player_id",level=1) 
top_shooters= grouped.groupby(level="team_id").idxmax().str[1]
train["shooting_lineup"]=train.apply(get_shooting_lineup, axis=1)
# exploding 1 shooting lineup into 5 player rows per row in train
exploded_train=train.explode("shooting_lineup",ignore_index=True)
clutch_time_train=get_clutch_rows(train)
clutch_grouped=clutch_time_train.groupby(["team_id","shooter_id"])["shooter_id"].count()
exploded_clutch_train=get_clutch_rows(exploded_train)
clutch_shooters=clutch_grouped.groupby(level="team_id").idxmax().str[1]
# count the number of times a player was on court for every shot his team took
exploded_grouped=exploded_train.groupby(["team_id","shooting_lineup"])["shooting_lineup"].count()
exploded_grouped.index=exploded_grouped.index.set_names("player_id",level=1)
exploded_clutch_grouped=exploded_clutch_train.groupby(["team_id","shooting_lineup"])["shooting_lineup"].count()
exploded_clutch_grouped.index=exploded_clutch_grouped.index.set_names("player_id",level=1)
clutch_grouped.index=clutch_grouped.index.set_names("player_id",level=1)
# total shots favours the player who played more, even if another player played less but shot more in 
# the games he played, so use the player's share of the teams shots while he was on court
shot_shares=grouped/exploded_grouped
clutch_shot_shares=clutch_grouped/exploded_clutch_grouped
# with only a few clutch shots, the share cannot be trusted
# one player had a share of 1.0 from only 1 shot
# at 33(median of exploded_clutch_grouped), one shot only moves the share by 3%
enough_clutch=(exploded_clutch_grouped>=33)
exploded_clutch_grouped_filtered=exploded_clutch_grouped[enough_clutch]
# replace blanks in shot_share with 0, since it is possible 
# there are players who were on the floor but never took a shot in train
shot_shares_cleaned=shot_shares.fillna(0)
clutch_shot_shares_cleaned=clutch_shot_shares.fillna(0)
# all players start with their normal shot shares; only players who were
# on court for 33 or more team clutch shots get their clutch shot shares instead
clutch_share_estimate=shot_shares_cleaned.copy()
clutch_share_estimate.loc[exploded_clutch_grouped_filtered.index]=clutch_shot_shares_cleaned
exploded_train=exploded_train.join(shot_shares_cleaned.rename("shot_share"), on=["team_id","shooting_lineup"])
exploded_train=exploded_train.join(clutch_share_estimate.rename("clutch_shot_share"), 
                                   on=["team_id","shooting_lineup"])
# the target: what the model will learn to predict. True for exactly one of the five players on each shot
exploded_train["took_shot"]=exploded_train["shooter_id"]==exploded_train["shooting_lineup"]
val["guess"]= val["team_id"].map(top_shooters)
val["smart_guess"]=val.apply(get_highest_volume_shooter, axis=1,shot_counts=grouped)
val["shot_share_guess"]=val.apply(get_highest_volume_shooter, axis=1, shot_counts=shot_shares_cleaned)
val["clutch_shot_share_guess"]=val.apply(get_highest_volume_shooter, axis=1, shot_counts=clutch_share_estimate)
# after the guesses because it's a copy of val's clutch rows, so it only 
# has the columns val had till that moment
clutch_time_val=get_clutch_rows(val)
clutch_filter_mask=val.index.isin(clutch_time_val.index)
clutch_time_val["clutch_guess"]=val.apply(get_highest_volume_shooter, axis=1, shot_counts=clutch_grouped)
# final guess combines smart guess on normal rows and clutch guess on clutch rows
val["final_guess"]=val["smart_guess"]
val.loc[clutch_filter_mask,"final_guess"]=clutch_time_val["clutch_guess"]
exploded_train.to_csv("train_features.csv",index=False)
print("smart guess on val:  ",check_accuracy(val,"smart_guess"))
print("smart guess on clutch val:   ",check_accuracy(clutch_time_val,"smart_guess"))
print("clutch guess on clutch val:  ",check_accuracy(clutch_time_val,"clutch_guess"))
print("final guess: ", check_accuracy(val,"final_guess"))
print("shot share guess:   ", check_accuracy(val,"shot_share_guess"))
print("shot share guess on clutch rows: ", check_accuracy(clutch_time_val,"shot_share_guess"))
print("clutch shot share guess on clutch rows:  ", check_accuracy(clutch_time_val,"clutch_shot_share_guess"))