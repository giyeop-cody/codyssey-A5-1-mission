"""ML과 같은 6개 입력만 사용하는 if-else 규칙 비교군. credit_score 접근 금지."""
import pandas as pd

def score_row(row):
    s=0
    if row['overdue_count_6m'] >= 2: s+=2
    if row['debt_ratio'] > .6: s+=2
    if row['annual_income'] < 2500: s+=2
    if row['age'] < 25: s+=1
    if row['spending_score'] > 85: s+=1
    if row['credit_card_count'] >= 4: s+=1
    return s

def score(df):
    return df.apply(score_row,axis=1)
