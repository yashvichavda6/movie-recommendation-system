import pandas as pd
import ast
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Movie Recommendation Project Started")

movies = pd.read_csv(
    r"C:\Users\91635\Desktop\Task 9 Movie Recommendation System\data\movies.csv"
)

credits = pd.read_csv(
    r"C:\Users\91635\Desktop\Task 9 Movie Recommendation System\data\credits.csv"
)

print("\nDatasets Loaded Successfully")

movies = movies.merge(credits, on='title')

movies = movies[['movie_id', 'title', 'overview',
                 'genres', 'keywords', 'cast', 'crew', 'popularity']]

movies.dropna(inplace=True)

def convert(text):

    result = []

    for i in ast.literal_eval(text):
        result.append(i['name'])

    return result

movies['genres'] = movies['genres'].apply(convert)

movies['keywords'] = movies['keywords'].apply(convert)

def convert_cast(text):

    result = []
    counter = 0

    for i in ast.literal_eval(text):

        if counter != 3:
            result.append(i['name'])
            counter += 1

        else:
            break

    return result

movies['cast'] = movies['cast'].apply(convert_cast)

def fetch_director(text):

    result = []

    for i in ast.literal_eval(text):

        if i['job'] == 'Director':
            result.append(i['name'])

    return result

movies['crew'] = movies['crew'].apply(fetch_director)

movies['overview'] = movies['overview'].apply(lambda x: x.split())

movies['genres'] = movies['genres'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['keywords'] = movies['keywords'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['cast'] = movies['cast'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['crew'] = movies['crew'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['tags'] = (
    movies['overview'] +
    movies['genres'] +
    movies['keywords'] +
    movies['cast'] +
    movies['crew']
)

new_df = movies[['movie_id', 'title', 'tags']].copy()

new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))

new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())

cv = CountVectorizer(max_features=5000, stop_words='english')

vectors = cv.fit_transform(new_df['tags']).toarray()

similarity = cosine_similarity(vectors)

def recommend(movie):

    movie = movie.strip()

    if movie not in new_df['title'].values:
        print("\nMovie Not Found")
        return

    movie_index = new_df[new_df['title'] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print("\nRecommended Movies:\n")

    for i in movies_list:
        print(new_df.iloc[i[0]].title)

movie_name = input("Enter Movie Name: ")

recommend(movie_name)

print("\nMovie Recommendation System Completed Successfully")

top_movies = movies.sort_values(
    by='popularity',
    ascending=False
).head(10)

plt.figure(figsize=(12,6))

plt.bar(top_movies['title'], top_movies['popularity'])

plt.xticks(rotation=90)

plt.title("Top 10 Popular Movies")
plt.xlabel("Movie Names")
plt.ylabel("Popularity Score")

plt.tight_layout()

plt.savefig("images/top_movies.png")

print("\nVisualization Created Successfully")