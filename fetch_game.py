from nba_api.stats.endpoints import leaguegamefinder, playbyplayv3,boxscoretraditionalv3
import pandas as pd
import unicodedata
import os
import time
import re
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)
gamefinder= leaguegamefinder.LeagueGameFinder(season_nullable="2025-26", season_type_nullable="Regular Season", 
                                              league_id_nullable="00")
games= gamefinder.get_data_frames()[0]
gameid=games["GAME_ID"]
file_path="shots_2025_26_regular.csv"
def quarter_starters(pbp, boxscore, period, team_id):
    filtered_pbp=pbp[(pbp["period"]== period) & (pbp["teamId"]== team_id)]
    subbed_in_quarterset=set()
    quarter_starterset=set()
    for row in filtered_pbp.itertuples():
        if row.actionType=="Ejection" or row.subType=="Technical":
            continue
        subbed_out_quarter=row.personId
        if row.personId!=0:
            if subbed_out_quarter not in subbed_in_quarterset:
                quarter_starterset.add(subbed_out_quarter)
        if row.actionType=="Substitution":
            desc=row.description
            desc=desc.replace("SUB: ","").split("FOR")
            subbed_in_quarter=remove_accents((desc[0].strip()))
            subbed_in_quarter_match=pbp[((pbp["new_playerNameI"]==subbed_in_quarter) | (pbp["new_playerName"]==subbed_in_quarter)) & (pbp["teamId"]==row.teamId)]
            if subbed_in_quarter_match.empty:
                subbed_in_quarter=subbed_in_quarter.split(". ")
                if len(subbed_in_quarter)==1:
                    familyName_quarter=subbed_in_quarter[0].strip()
                    subbed_in_quarter_match=boxscore[((boxscore["new_familyName"]==familyName_quarter) | 
                                                      (boxscore["new_firstName"]==familyName_quarter)) & (boxscore["teamId"]==row.teamId)]
                else:
                    firstName_quarter=subbed_in_quarter[0].strip()
                    familyName_quarter=subbed_in_quarter[1].strip()
                    subbed_in_quarter_match=boxscore[((boxscore["new_familyName"]==familyName_quarter) & (boxscore["new_firstName"].str.startswith(firstName_quarter)))
                                                      & (boxscore["teamId"]==row.teamId)]

            subbed_in_quarter_id=subbed_in_quarter_match["personId"].iloc[0]
            subbed_in_quarterset.add(subbed_in_quarter_id)
            if subbed_out_quarter not in subbed_in_quarterset:
                quarter_starterset.add(subbed_out_quarter)
        if len(quarter_starterset)==5:
            return quarter_starterset
    print("Warning! set size not 5")
    return quarter_starterset

def remove_accents(text):
    nfd=unicodedata.normalize("NFD",text)
    return "".join(ch for ch in nfd if unicodedata.combining(ch)==0)

def build_shot_rows(game_id):
    pbp=playbyplayv3.PlayByPlayV3(game_id)
    pbp= pbp.get_data_frames()[0]
    boxscore=boxscoretraditionalv3.BoxScoreTraditionalV3(game_id)
    boxscore=boxscore.get_data_frames()[0]   
    pbp["new_playerNameI"]=pbp["playerNameI"].apply(remove_accents)
    pbp["new_playerName"]=pbp["playerName"].apply(remove_accents)
    boxscore["new_familyName"]=boxscore["familyName"].apply(remove_accents)
    boxscore["new_firstName"]=boxscore["firstName"].apply(remove_accents)
    home_team=boxscore[(boxscore["teamId"]==boxscore["homeTeamId"]) & (boxscore["position"]!= "")]
    home_team_starters=set(home_team["personId"])
    away_team=boxscore[(boxscore["teamId"]==boxscore["awayTeamId"]) & (boxscore["position"]!= "")]
    away_team_starters=set(away_team["personId"])
    home_team_Id=boxscore["homeTeamId"][0]
    away_team_Id=boxscore["awayTeamId"][0]
    quarter=1
    home_score=0
    away_score=0
    score_difference=0
    data_list=[]
    pbp["scoreHome"]=pbp["scoreHome"].replace([""," "],pd.NA)
    pbp["scoreHome"]=pbp["scoreHome"].ffill()
    pbp["scoreHome"]=pd.to_numeric(pbp["scoreHome"],errors="coerce")
    pbp["scoreAway"]=pbp["scoreAway"].replace([""," "],pd.NA)
    pbp["scoreAway"]=pbp["scoreAway"].ffill()
    pbp["scoreAway"]=pd.to_numeric(pbp["scoreAway"],errors="coerce")
    for row in pbp.itertuples():
        if row.period!=quarter:
            quarter=row.period
            home_team_starters=quarter_starters(pbp,boxscore,row.period,home_team_Id)
            away_team_starters=quarter_starters(pbp,boxscore,row.period,away_team_Id)
        if row.actionType=="Substitution":
            if row.teamId==home_team_Id:
                lineup=home_team_starters
            else:
                lineup=away_team_starters    
            subbed_out=row.personId
            desc=row.description
            desc=desc.replace("SUB: ","").split("FOR")
            subbed_in=remove_accents((desc[0].strip()))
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
            lineup.remove(subbed_out)
            lineup.add(subbed_in_id)
            if(len(lineup)!=5):
                print("Warning, set size not 5")
        if row.actionType=="Made Shot" or row.actionType=="Missed Shot":
            if row.teamId==home_team_Id:
                score_difference=home_score-away_score
            elif row.teamId==away_team_Id:
                score_difference=away_score-home_score
            home_starters_copy=home_team_starters.copy()
            away_starters_copy=away_team_starters.copy()
            data_dict={"game_id": game_id, "team_id": row.teamId, "shooter_id": row.personId, "quarter": row.period, "clock": row.clock,
                        "score_difference": score_difference, "home_team_lineup": home_starters_copy,
                        "away_team_lineup": away_starters_copy}
            data_list.append(data_dict)  
        home_score=row.scoreHome
        away_score=row.scoreAway
    
    dataset=pd.DataFrame(data_list)
    for row in dataset.itertuples():
        if row.team_id==home_team_Id:
            if row.shooter_id not in row.home_team_lineup :
                print(f"warning, lineup shooter mismatch for {row.team_id}")
        elif row.team_id==away_team_Id:
            if row.shooter_id not in row.away_team_lineup:
                print(f"warning, lineup shooter mismatch for {row.team_id}")   
    return dataset

if os.path.isfile(file_path):
    read_csv= pd.read_csv(file_path, dtype={"game_id": str})
    done_game_ids= set(read_csv["game_id"])
else:
    done_game_ids=set()
for i in games["GAME_ID"].unique():
    if i in done_game_ids:
        continue
    game_shots=None
    for attempts in range(3):
        try:
            game_shots=build_shot_rows(i)
            #print(game_shots)
            print(f"Successfully logged game {i}")
            break
        except Exception as e:
            print(f"attempt {attempts + 1} failed: {e}")
            if attempts==2:
                print("All retries exhausted")
            time.sleep(1)
    if game_shots is None:
        continue
    time.sleep(1)
    game_shots.to_csv(file_path, header= not os.path.isfile(file_path), mode="a", index=False)