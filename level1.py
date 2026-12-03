import pandas as pd

# Load dataset
df = pd.read_csv("zomato.csv", encoding="latin1")

print("===== DATASET OVERVIEW =====")
print("Rows and Columns:", df.shape)

print("\n===== FIRST 5 RECORDS =====")
print(df.head())

print("\n===== DATASET INFORMATION =====")
print(df.info())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Handle missing values
df["Cuisines"] = df["Cuisines"].fillna("Unknown")

# Convert Aggregate rating to numeric
df["Aggregate rating"] = pd.to_numeric(
    df["Aggregate rating"], errors="coerce"
)

# Analyze rating distribution
print("\n===== AGGREGATE RATING ANALYSIS =====")
print(df["Aggregate rating"].describe())

print("\n===== RATING CLASS DISTRIBUTION =====")
print(df["Aggregate rating"].value_counts().sort_index())

# Save cleaned dataset
df.to_csv("cleaned_zomato.csv", index=False)

print("\nCleaned dataset saved successfully!")

print("\n===== DESCRIPTIVE ANALYSIS =====")

# Basic statistics of numerical columns
print("\nBasic Statistics:")
print(df.describe())

# Distribution of Country Code
print("\nCountry Code Distribution:")
print(df["Country Code"].value_counts().head(10))

# Distribution of Cities
print("\nTop 10 Cities:")
print(df["City"].value_counts().head(10))

# Distribution of Cuisines
print("\nTop 10 Cuisines:")
print(df["Cuisines"].value_counts().head(10))

# Cities with most restaurants
print("\nCities with Most Restaurants:")
print(df["City"].value_counts().head(10))

print("\nDescriptive Analysis Completed Successfully!")
import folium

print("\n===== GEOSPATIAL ANALYSIS =====")

# Remove rows with missing location details
geo_df = df.dropna(subset=["Latitude", "Longitude"])

# Create map
restaurant_map = folium.Map(
    location=[
        geo_df["Latitude"].mean(),
        geo_df["Longitude"].mean()
    ],
    zoom_start=5
)

# Add restaurant locations
for _, row in geo_df.head(500).iterrows():
    folium.CircleMarker(
        location=[row["Latitude"], row["Longitude"]],
        radius=3,
        popup=f"Restaurant: {row['Restaurant Name']} | Rating: {row['Aggregate rating']}",
        color="blue",
        fill=True
    ).add_to(restaurant_map)

# Save map
restaurant_map.save("restaurant_map.html")

# City-wise restaurant distribution
print("\nTop 10 Cities by Restaurant Count:")
print(df["City"].value_counts().head(10))

# Country-wise restaurant distribution
print("\nCountry-wise Restaurant Distribution:")
print(df["Country Code"].value_counts())

# Location and rating analysis
print("\nAverage Rating by City:")
print(df.groupby("City")["Aggregate rating"].mean().sort_values(ascending=False).head(10))

print("\nGeospatial Analysis Completed Successfully!")
print("\n===== TABLE BOOKING AND ONLINE DELIVERY =====")

# Percentage of restaurants offering table booking
table_booking = df["Has Table booking"].value_counts(normalize=True) * 100

print("\nTable Booking Percentage:")
print(table_booking)

# Percentage of restaurants offering online delivery
online_delivery = df["Has Online delivery"].value_counts(normalize=True) * 100

print("\nOnline Delivery Percentage:")
print(online_delivery)

# Average rating with and without table booking
print("\nAverage Rating Based on Table Booking:")
print(df.groupby("Has Table booking")["Aggregate rating"].mean())

# Online delivery across price ranges
print("\nOnline Delivery by Price Range:")
print(pd.crosstab(
    df["Price range"],
    df["Has Online delivery"],
    normalize="index"
) * 100)

print("\nTable Booking and Online Delivery Analysis Completed Successfully!")
print("\n===== TABLE BOOKING AND ONLINE DELIVERY =====")

# Percentage of restaurants offering table booking
table_booking = df["Has Table booking"].value_counts(normalize=True) * 100

print("\nTable Booking Percentage:")
print(table_booking)

# Percentage of restaurants offering online delivery
online_delivery = df["Has Online delivery"].value_counts(normalize=True) * 100

print("\nOnline Delivery Percentage:")
print(online_delivery)

# Average rating with and without table booking
print("\nAverage Rating Based on Table Booking:")
print(df.groupby("Has Table booking")["Aggregate rating"].mean())

# Online delivery across price ranges
print("\nOnline Delivery by Price Range:")
print(pd.crosstab(
    df["Price range"],
    df["Has Online delivery"],
    normalize="index"
) * 100)

print("\nTable Booking and Online Delivery Analysis Completed Successfully!")
print("\n===== PRICE RANGE ANALYSIS =====")

# Most common price range
print("\nMost Common Price Range:")
print(df["Price range"].mode()[0])

# Average rating for each price range
avg_rating = df.groupby("Price range")["Aggregate rating"].mean()

print("\nAverage Rating by Price Range:")
print(avg_rating)

# Price range with highest average rating
print("\nPrice Range with Highest Average Rating:")
print(avg_rating.idxmax())

# Rating color for each price range
print("\nRating Color by Price Range:")
print(df.groupby("Price range")["Rating color"].agg(
    lambda x: x.mode()[0]
))

print("\nPrice Range Analysis Completed Successfully!")
print("\n===== FEATURE ENGINEERING =====")

# Restaurant name length
df["Restaurant Name Length"] = df["Restaurant Name"].fillna("").str.len()

# Address length
df["Address Length"] = df["Address"].fillna("").str.len()

# Convert categorical values into numerical values
df["Has Table Booking Encoded"] = (
    df["Has Table booking"].map({"Yes": 1, "No": 0})
)

df["Has Online Delivery Encoded"] = (
    df["Has Online delivery"].map({"Yes": 1, "No": 0})
)

# Display new features
print("\nNew Features:")
print(df[[
    "Restaurant Name Length",
    "Address Length",
    "Has Table Booking Encoded",
    "Has Online Delivery Encoded"
]].head())

# Save final dataset
df.to_csv("feature_engineered_zomato.csv", index=False)

print("\nFeature Engineering Completed Successfully!")
print("\n===== PREDICTIVE MODELING =====")

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Prepare dataset
model_df = df.copy()

features = [
    "Average Cost for two",
    "Price range",
    "Votes",
    "Has Table Booking Encoded",
    "Has Online Delivery Encoded"
]

model_df = model_df.dropna(subset=features + ["Aggregate rating"])

X = model_df[features]
y = model_df["Aggregate rating"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    )
}

# Evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n{name}")
    print("MAE:", mean_absolute_error(y_test, predictions))
    print("MSE:", mean_squared_error(y_test, predictions))
    print("R2 Score:", r2_score(y_test, predictions))

print("\nPredictive Modeling Completed Successfully!")
print("\n===== CUSTOMER PREFERENCE ANALYSIS =====")

# Most popular cuisines based on votes
print("\nTop 10 Popular Cuisines Based on Votes:")

cuisine_votes = df.groupby("Cuisines")["Votes"].sum()
print(cuisine_votes.sort_values(ascending=False).head(10))

# Average rating for each cuisine
print("\nTop 10 Highest Rated Cuisines:")

cuisine_rating = df.groupby("Cuisines").agg(
    Average_Rating=("Aggregate rating", "mean"),
    Total_Votes=("Votes", "sum")
)

# Consider cuisines with at least 10 restaurants
cuisine_count = df["Cuisines"].value_counts()
cuisine_rating = cuisine_rating[
    cuisine_rating.index.isin(cuisine_count[cuisine_count >= 10].index)
]

print(
    cuisine_rating.sort_values(
        by="Average_Rating", ascending=False
    ).head(10)
)

# Save analysis results
cuisine_rating.to_csv("customer_preference_analysis.csv")

print("\nCustomer Preference Analysis Completed Successfully!")
print("\n===== DATA VISUALIZATION =====")

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Aggregate Rating Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Aggregate rating"], bins=10, kde=True)
plt.title("Restaurant Rating Distribution")
plt.xlabel("Aggregate Rating")
plt.ylabel("Number of Restaurants")
plt.savefig("rating_distribution.png")
plt.show()

# 2. Top 10 Cuisines Average Rating
top_cuisines = (
    df.groupby("Cuisines")["Aggregate rating"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 5))
top_cuisines.plot(kind="bar")
plt.title("Top 10 Cuisines by Average Rating")
plt.xlabel("Cuisines")
plt.ylabel("Average Rating")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("cuisine_ratings.png")
plt.show()

# 3. Top 10 Cities Average Rating
top_cities = (
    df.groupby("City")["Aggregate rating"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 5))
top_cities.plot(kind="bar")
plt.title("Top 10 Cities by Average Rating")
plt.xlabel("City")
plt.ylabel("Average Rating")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("city_ratings.png")
plt.show()

# 4. Feature and Rating Relationship
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Votes",
    y="Aggregate rating"
)
plt.title("Votes vs Aggregate Rating")
plt.savefig("votes_vs_rating.png")
plt.show()

print("\nData Visualization Completed Successfully!")