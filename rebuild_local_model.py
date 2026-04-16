import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

print("Starting model regeneration from local CSV...")

# Load the local preprocessed data
csv_path = 'restaurant1.csv'
if not os.path.exists(csv_path):
    print(f"Error: {csv_path} not found!")
    exit(1)

df = pd.read_csv(csv_path)
print(f"Loaded {len(df)} restaurants.")

# Build similarity matrix
print("Building similarity matrix...")
count = CountVectorizer(stop_words='english')
count_matrix = count.fit_transform(df['soup'])
cosine_sim = cosine_similarity(count_matrix, count_matrix)

# Build indices
print("Building indices...")
indices = pd.Series(df.index, index=df['name']).drop_duplicates()

# Export model data
print("Exporting model data to restaurant.pkl...")
model_data = {
    'similarity_matrix': cosine_sim,
    'indices': indices,
    'restaurant_data': df[['name', 'cuisines', 'location', 'rate', 'approx_cost(for two people)']]
}

with open('restaurant.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("Model regenerated successfully! Filename: restaurant.pkl")
