from nba_api.stats.endpoints import leaguegamefinder, playbyplayv3,boxscoretraditionalv3
import pandas as pd
import unicodedata
import os
import time
import re
# show all columns/rows when printing DataFrames
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)
# get every 2025-26 regular season game
gamefinder= leaguegamefinder.LeagueGameFinder(season_nullable="2025-26", season_type_nullable="Regular Season", 
                                              league_id_nullable="00")
games= gamefinder.get_data_frames()[0]
print(games.head())
gameid=games["GAME_ID"]
# CSV where shot rows are saved
file_path="shots_2025_26_regular.csv"

def quarter_starters(pbp, boxscore, period, team_id):
    """Return the starters for a quarter for a team.
    
    Args:
        pbp (pd.DataFrame): play-by-play data for one game, one row per event
        boxscore (pd.DataFrame): box score for one game, one row per player
        period (int): quarter in a game(5 and up are overtime)
        team_id (int): id of a team
        
    Returns:
        set: player IDs of the team's five starters for that period.
        """
    # only this quarter's rows for this team
    filtered_pbp=pbp[(pbp["period"]== period) & (pbp["teamId"]== team_id)]
    subbed_in_quarterset=set()
    quarter_starterset=set()
    for row in filtered_pbp.itertuples():

        #skip ejections and technicals: a bench player can get these without being on court,
        #so they would wrongly be counted as a quarter starter
        if row.actionType=="Ejection" or row.subType=="Technical":
            continue

        # on a sub row personId is the player going out
        subbed_out_quarter=row.personId

        #personId is zero for actions like jumpball or other actions not involving players
        if row.personId!=0: 
            if subbed_out_quarter not in subbed_in_quarterset:
                quarter_starterset.add(subbed_out_quarter)

        # on a sub row, find the ID of the player coming in, so their later rows aren't counted as starters
        if row.actionType=="Substitution":
            desc=row.description
            desc=desc.replace("SUB: ","").split("FOR")
            subbed_in_quarter=remove_accents((desc[0].strip()))

            # first try: match the SUB name against names in this game's play-by-play (same team)
            subbed_in_quarter_match=pbp[((pbp["new_playerNameI"]==subbed_in_quarter) | 
                                         (pbp["new_playerName"]==subbed_in_quarter)) & (pbp["teamId"]==row.teamId)]
            
            # fallback: player has no other pbp rows (example: Seth Curry), so look them up in the boxscore
            if subbed_in_quarter_match.empty:
                #for names like "Se. Curry", get the first-name start + last name. 
                #For one part names, just a last name (or first name, like for Hansen Yang)
                subbed_in_quarter=subbed_in_quarter.split(". ")
                if len(subbed_in_quarter)==1:
                    familyName_quarter=subbed_in_quarter[0].strip()
                    subbed_in_quarter_match=boxscore[((boxscore["new_familyName"]==familyName_quarter) | 
                                                      (boxscore["new_firstName"]==familyName_quarter)) 
                                                      & (boxscore["teamId"]==row.teamId)]
                else:
                    firstName_quarter=subbed_in_quarter[0].strip()
                    familyName_quarter=subbed_in_quarter[1].strip()
                    subbed_in_quarter_match=boxscore[((boxscore["new_familyName"]==familyName_quarter) 
                                                      & (boxscore["new_firstName"].str.startswith(firstName_quarter)))
                                                      & (boxscore["teamId"]==row.teamId)]

            subbed_in_quarter_id=subbed_in_quarter_match["personId"].iloc[0]
            subbed_in_quarterset.add(subbed_in_quarter_id)
            if subbed_out_quarter not in subbed_in_quarterset:
                quarter_starterset.add(subbed_out_quarter)
        if len(quarter_starterset)==5:
            return quarter_starterset
        
    # if ran out of rows without finding 5 starters, print warning plus current incomplete set
    print("Warning! set size not 5")
    return quarter_starterset

def remove_accents(text):
    """Return text with accents removed, e.g. "Nurkić" -> "Nurkic"."""
    nfd=unicodedata.normalize("NFD",text)
    return "".join(ch for ch in nfd if unicodedata.combining(ch)==0)

# builds one DataFrame of shot rows, where one rows represents one shot, for a single game
def build_shot_rows(game_id):
    """ Return Dataset of shot rows for one game
    
    Args:
        game_id (str): NBA game id, keeps its leading zeroes.
        
    Returns:
        pd.DataFrame: Dataframe with game_id, team_id, shooter_id, quarter, clock,
        score difference, home_team_lineup and away_team_lineup for each shot in a game
        """
    # fetch play-by-play and boxscore for this game
    pbp=playbyplayv3.PlayByPlayV3(game_id)
    pbp= pbp.get_data_frames()[0]
    boxscore=boxscoretraditionalv3.BoxScoreTraditionalV3(game_id)
    boxscore=boxscore.get_data_frames()[0]   

    # accent-cleaned name columns, used to match the names in SUB descriptions
    pbp["new_playerNameI"]=pbp["playerNameI"].apply(remove_accents)
    pbp["new_playerName"]=pbp["playerName"].apply(remove_accents)
    boxscore["new_familyName"]=boxscore["familyName"].apply(remove_accents)
    boxscore["new_firstName"]=boxscore["firstName"].apply(remove_accents)

    # find game starters by using boxscore players with a position filled in
    home_team=boxscore[(boxscore["teamId"]==boxscore["homeTeamId"]) & (boxscore["position"]!= "")]
    home_team_starters=set(home_team["personId"])
    away_team=boxscore[(boxscore["teamId"]==boxscore["awayTeamId"]) & (boxscore["position"]!= "")]
    away_team_starters=set(away_team["personId"])
    home_team_Id=boxscore["homeTeamId"][0]
    away_team_Id=boxscore["awayTeamId"][0]

    # state carried through the loop: current quarter, score BEFORE the current row, collected shot rows
    quarter=1
    home_score=0
    away_score=0
    score_difference=0
    data_list=[]

    #score columns are blank on rows where nobody scored,
    #fill forward from the last score, then convert to numbers.
    pbp["scoreHome"]=pbp["scoreHome"].replace([""," "],pd.NA)
    pbp["scoreHome"]=pbp["scoreHome"].ffill()
    pbp["scoreHome"]=pd.to_numeric(pbp["scoreHome"],errors="coerce")
    pbp["scoreAway"]=pbp["scoreAway"].replace([""," "],pd.NA)
    pbp["scoreAway"]=pbp["scoreAway"].ffill()
    pbp["scoreAway"]=pd.to_numeric(pbp["scoreAway"],errors="coerce")

    # one pass over the whole game, in order
    for row in pbp.itertuples():

        # for a new quarter, lineups can change at the break, so work out who started this quarter
        if row.period!=quarter:
            quarter=row.period
            home_team_starters=quarter_starters(pbp,boxscore,row.period,home_team_Id)
            away_team_starters=quarter_starters(pbp,boxscore,row.period,away_team_Id)

        # substitution: swap the OUT player for the IN player in that team's lineup
        if row.actionType=="Substitution":
            if row.teamId==home_team_Id:
                lineup=home_team_starters
            else:
                lineup=away_team_starters    

            # personId on a sub row = player going OUT
            subbed_out=row.personId
            desc=row.description
            desc=desc.replace("SUB: ","").split("FOR")
            subbed_in=remove_accents((desc[0].strip()))
            #same lookup as in quarter_starters, pbp names first, boxscore fallback if no match
            subbed_in_match=pbp[((pbp["new_playerNameI"]==subbed_in) | (pbp["new_playerName"]==subbed_in)) & (pbp["teamId"]==row.teamId)]
            if subbed_in_match.empty:
                subbed_in=subbed_in.split(". ")
                if len(subbed_in)==1:
                    familyName=subbed_in[0].strip()
                    subbed_in_match=boxscore[(((boxscore["new_familyName"]==familyName) | (boxscore["new_firstName"]==familyName)) & (boxscore["teamId"]==row.teamId))]
                else:
                    firstName=subbed_in[0].strip()
                    familyName=subbed_in[1].strip()
                    subbed_in_match=boxscore[((boxscore["new_familyName"]==familyName) & (boxscore["new_firstName"].str.startswith(firstName))) 
                                             & (boxscore["teamId"]==row.teamId)]
            subbed_in_id=subbed_in_match["personId"].iloc[0]

            # remove (not discard) so a missing player raises an error instead of hiding a bug
            lineup.remove(subbed_out)
            lineup.add(subbed_in_id)
            if(len(lineup)!=5):
                print("Warning, set size not 5")

        # shot row (free throws not included): record one dataset row
        if row.actionType=="Made Shot" or row.actionType=="Missed Shot":
            #score difference from the shooter's team's side, using the score from BEFORE this shot
            #(a made shot's row already includes its points, which would leak the answer)
            if row.teamId==home_team_Id:
                score_difference=home_score-away_score
            elif row.teamId==away_team_Id:
                score_difference=away_score-home_score

            # copy the sets, otherwise every row would point to the same set and change with later subs
            home_starters_copy=home_team_starters.copy()
            away_starters_copy=away_team_starters.copy()
            data_dict={"game_id": game_id, "team_id": row.teamId, "shooter_id": row.personId, "quarter": row.period, "clock": row.clock,
                        "score_difference": score_difference, "home_team_lineup": home_starters_copy,
                        "away_team_lineup": away_starters_copy}
            data_list.append(data_dict)

        # save this row's score as the 'before' score for the next row (after the shot check, on purpose)
        home_score=row.scoreHome
        away_score=row.scoreAway
    
    # sanity check: the shooter should be in their own team's five on the floor
    dataset=pd.DataFrame(data_list)
    for row in dataset.itertuples():
        if row.team_id==home_team_Id:
            if row.shooter_id not in row.home_team_lineup :
                print(f"warning, lineup shooter mismatch for {row.team_id}")
        elif row.team_id==away_team_Id:
            if row.shooter_id not in row.away_team_lineup:
                print(f"warning, lineup shooter mismatch for {row.team_id}")   
    return dataset

#checkpoint: if the CSV exists, collect game IDs already saved so they get skipped
#(dtype str keeps the leading zeros in game IDs)
if os.path.isfile(file_path):
    read_csv= pd.read_csv(file_path, dtype={"game_id": str})
    done_game_ids= set(read_csv["game_id"])
else:
    done_game_ids=set()

# go through each game once, unique is used since each game appears twice
for i in games["GAME_ID"].unique():

    # already saved in an earlier run
    if i in done_game_ids:
        continue
    #retry up to 3 times, keeping connection errors and rate limits) in mind
    #game_shots stays None if all fail
    game_shots=None
    for attempts in range(3):
        try:
            game_shots=build_shot_rows(i)
            print(f"Successfully logged game {i}")
            break
        except Exception as e:
            print(f"attempt {attempts + 1} failed: {e}")
            if attempts==2:
                print("All retries exhausted")
            time.sleep(1)
    # for every failed attempt, skip this game, a rerun will pick it up#
    if game_shots is None:
        continue
    # pause between games so the API doesn't rate-limit you
    time.sleep(1)
    #append this game to the CSV, write the header only if the file is new.
    game_shots.to_csv(file_path, header= not os.path.isfile(file_path), mode="a", index=False)