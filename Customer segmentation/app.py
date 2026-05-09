from flask import Flask, render_template, request, redirect, session

import pandas as pd

import pickle

from sklearn.cluster import KMeans

from sklearn.metrics import silhouette_score

app = Flask(__name__)

app.secret_key = "secret123"

# LOAD DATASET

df = pd.read_csv("dataset/Mall_Customers.csv")

# FEATURES

X = df[[
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]

# TRAIN MODEL

kmeans = KMeans(
    n_clusters=5,
    random_state=42
)

kmeans.fit(X)

# METRICS

silhouette = round(
    silhouette_score(X, kmeans.labels_),
    2
)

# DATA ANALYTICS

total_customers = len(df)

avg_income = round(
    df["Annual Income (k$)"].mean(),
    2
)

avg_spending = round(
    df["Spending Score (1-100)"].mean(),
    2
)

highest_income = df[
    "Annual Income (k$)"
].max()

# SAVE MODEL

pickle.dump(
    kmeans,
    open("kmeans_model.pkl", "wb")
)

# LOGIN

@app.route("/", methods=["GET", "POST"])

def login():

    if request.method == "POST":

        username = request.form["username"]

        password = request.form["password"]

        if username == "admin" and password == "1234":

            session["user"] = username

            return redirect("/dashboard")

    return render_template("login.html")

# DASHBOARD

@app.route("/dashboard", methods=["GET", "POST"])

def dashboard():

    if "user" not in session:
        return redirect("/")

    result = None

    customer_level = None

    ai_score = None

    if request.method == "POST":

        income = float(
            request.form["income"]
        )

        score = float(
            request.form["score"]
        )

        cluster = kmeans.predict([
            [income, score]
        ])[0]

        segments = {

            0:{
                "title":"Premium Customer",
                "description":"High income and high spending customer.",
                "recommendation":"Offer premium memberships and exclusive rewards.",
                "color":"#06b6d4"
            },

            1:{
                "title":"Budget Customer",
                "description":"Low income with moderate spending.",
                "recommendation":"Provide discounts and budget offers.",
                "color":"#22c55e"
            },

            2:{
                "title":"Luxury Shopper",
                "description":"Moderate income but high spending behavior.",
                "recommendation":"Target luxury product campaigns.",
                "color":"#a855f7"
            },

            3:{
                "title":"Careful Customer",
                "description":"High income but low spending behavior.",
                "recommendation":"Encourage engagement through loyalty rewards.",
                "color":"#f97316"
            },

            4:{
                "title":"Regular Customer",
                "description":"Balanced spending and income behavior.",
                "recommendation":"Maintain regular promotional engagement.",
                "color":"#ef4444"
            }
        }

        result = segments[cluster]

        # CUSTOMER LEVEL

        if score >= 80:
            customer_level = "High Value"

        elif score >= 50:
            customer_level = "Medium Value"

        else:
            customer_level = "Low Value"

        # AI SCORE

        ai_score = round(
            (income * 0.4 + score * 0.6),
            2
        )

    return render_template(

        "dashboard.html",

        result=result,

        customer_level=customer_level,

        ai_score=ai_score,

        silhouette=silhouette,

        total_customers=total_customers,

        avg_income=avg_income,

        avg_spending=avg_spending,

        highest_income=highest_income
    )

# LOGOUT

@app.route("/logout")

def logout():

    session.clear()

    return redirect("/")

# RUN

if __name__ == "__main__":

    app.run(debug=True)