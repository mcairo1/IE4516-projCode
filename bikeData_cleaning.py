import pandas as pd

# Define the file path
file_path_10 = "C:/Users/micha/Northeastern/BostonIV/qa/blue_data/2025_10_bluebikes-tripdata.csv"
file_path_11 = "C:/Users/micha/Northeastern/BostonIV/qa/blue_data/202511-bluebikes-tripdata.csv"
file_path_12 = "C:/Users/micha/Northeastern/BostonIV/qa/blue_data/202512-bluebikes-tripdata.csv"
file_path_13 = "C:/Users/micha/Northeastern/BostonIV/qa/blue_data/2026_1-bluebikes-tripdata.csv"


# Read the Excel file into a DataFrame
df_10 = pd.read_csv(file_path_10)
df_11 = pd.read_csv(file_path_11)
df_12 = pd.read_csv(file_path_12)
df_13 = pd.read_csv(file_path_13)

vertical_stack = pd.concat([df_10, df_11,df_12,df_13], axis=0)

df = vertical_stack

df['started_at'] = pd.to_datetime(df['started_at'], errors='coerce')
df['ended_at']   = pd.to_datetime(df['ended_at'],   errors='coerce')

# Drop rows where either timestamp is invalid
df = df.dropna(subset=['started_at', 'ended_at'])

df.to_csv('C:/Users/micha/Northeastern/BostonIV/qa/blue_data/cleaned_combined.csv')

pd.set_option('display.max_columns', None)  # show all columns
print(df.head(20))




