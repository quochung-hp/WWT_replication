"""Inputs typed in the paper, from the public workbooks of data/sources/ (wages_manufacturing_extract.csv,
public_comparators.csv).
"""
from pathlib import Path
import hashlib
import pandas as pd
from openpyxl import load_workbook
root=Path(__file__).resolve().parent
src=root.parent/'data'/'sources'
sheet=load_workbook(src/'wage_table20.xlsx',read_only=True,data_only=True).worksheets[0]
wages=[]
group=''
for number,row in enumerate(sheet.values,1):
    if number<12 or not isinstance(row[1],str): continue
    if '産業計' in row[1]: group=row[1].split('\n')[0]
    if '製造業' in row[1] and isinstance(row[8],(int,float)):
        age,tenure,hours,overtime,cash,scheduled,bonus,workers=row[3:11]
        wages.append(dict(row=number,occupation=group,age=age,tenure=tenure,
            scheduled_hours=hours,overtime_hours=overtime,total_cash_thousand_yen=cash,
            scheduled_cash_thousand_yen=scheduled,bonus_thousand_yen=bonus,
            weighted_workers=10*workers,scheduled_yen_per_hour=1000*scheduled/hours))
pd.DataFrame(wages).to_csv(src/'wages_manufacturing_extract.csv',index=False,encoding='utf-8-sig')
gdp=load_workbook(src/'cao_sna_2024.xlsx',read_only=True,data_only=True)
observations=[
    ('monthly_labour','table 2 p. 8','manufacturing, all regular employees',155.8,'hours per month',155.8*12,'hours per year'),
    ('monthly_labour','table 2 p. 8','manufacturing, general regular employees',162.6,'hours per month',162.6*12,'hours per year'),
    ('cao_sna','IV(3), AF13','2024 manufacturing nominal GDP',gdp.worksheets[0]['AF13'].value,'billion yen',119.3451,'trillion yen'),
    ('cao_sna','IV(3), AF13','2024 manufacturing share of GDP',gdp.worksheets[2]['AF13'].value,'percent',None,None),
    ('jilpt194','figure 3-2-3','elapsed 3 to under 5 years, 5867 respondent firms',47.7,'percent',None,None),
    ('hrd','figure 4 p. 2','FY2024 OFF-JT spend by spending firms',2.0,'ten thousand yen per worker-year',20000,'yen per worker-year'),
    ('hrd','figure 32 p. 22','establishments with planned OJT for regular employees',60.6,'percent',None,None),
    ('hrd','figure 33 p. 22','establishments with planned OJT for other employees',25.1,'percent',None,None),
    ('hrd','figure 36 p. 24','training-problem establishments citing too few instructors',59.5,'percent',None,None),
    ('hrd','figure 36 p. 24','training-problem establishments citing too little time',45.5,'percent',None,None),
]
pd.DataFrame(observations,columns=['source','location','universe','published_value','unit','converted_value',
                                   'converted_unit']).to_csv(src/'public_comparators.csv',index=False)
