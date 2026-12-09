import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# --- 1. LOAD MODELS ---
try:
    model = joblib.load('movie_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    sentiment_model = joblib.load('sentiment_model.pkl')
except Exception as e:
    st.error(f"Error loading model files: {e}. Ensure .pkl files are in the same folder.")

# --- 2. UI SETUP ---
st.set_page_config(page_title="Movie Success Predictor", layout="wide")
st.title("🎬 Movie Success Predictor")
st.markdown("Predicting **Revenue** and **Market Success** using NLP and Machine Learning")

# --- 3. USER INPUTS ---
with st.sidebar:
    st.header("Project Parameters")
    budget = st.number_input("Movie Budget ($)", min_value=0, value=10000000, step=500000)
    genre = st.selectbox("Primary Genre", 
                        ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", 
                         "Drama", "Family", "Fantasy", "History", "Horror", "Music", 
                         "Mystery", "Romance", "Science Fiction", "TV Movie", "Thriller", "War", "Western"])
    cast_count = st.number_input("Number of Lead Actors", min_value=1, max_value=10, value=3)

plot_summary = st.text_area("Enter Movie Overview/Plot", 
                           placeholder="Type a detailed story summary here for AI sentiment analysis...",
                           height=150)

# --- 4. PREDICTION LOGIC ---
if st.button("Generate Success Analysis"):
    if plot_summary:
        # STEP A: NLP Sentiment Analysis
        text_vector = vectorizer.transform([plot_summary])
        sentiment_score = sentiment_model.predict_proba(text_vector)[0][1]

        # STEP B: Prepare Features for Regression
        master_features = [
            'budget', 'sentiment_score', 'Action', 'Adventure', 'Animation', 
            'Comedy', 'Crime', 'Documentary', 'Drama', 'Family', 'Fantasy', 
            'History', 'Horror', 'Music', 'Mystery', 'Romance', 'Science Fiction', 
            'TV Movie', 'Thriller', 'War', 'Western'
        ]
        
        input_dict = {feat: [0] for feat in master_features}
        input_dict['budget'] = [budget]
        input_dict['sentiment_score'] = [sentiment_score]
        
        if genre in input_dict:
            input_dict[genre] = [1]
            
        input_df = pd.DataFrame(input_dict)[master_features]

        # STEP C: Perform Inference
        predicted_revenue = model.predict(input_df)[0]

        # --- 5. DYNAMIC VISUALS ---
        col_res1, col_res2 = st.columns(2)

        with col_res1:
            st.subheader("Results Summary")
            st.metric("Projected Revenue", f"${predicted_revenue:,.2f}")
            
            if predicted_revenue > (budget * 2):
                st.success("Verdict: Potential BLOCKBUSTER HIT! 🚀")
            elif predicted_revenue > budget:
                st.info("Verdict: Profitable / Moderate Success 👍")
            else:
                st.error("Verdict: High Financial Risk / Potential Flop ⚠️")

        with col_res2:
            # Sentiment Gauge Chart
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = sentiment_score,
                title = {'text': "AI Sentiment Score"},
                gauge = {
                    'axis': {'range': [0, 1]},
                    'bar': {'color': "#17A589"},
                    'steps': [
                        {'range': [0, 0.4], 'color': "#FADBD8"},
                        {'range': [0.4, 0.7], 'color': "#D5F5E3"},
                        {'range': [0.7, 1], 'color': "#82E0AA"}
                    ]
                }
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)

        # Industry Comparison Bar Chart
        st.write("---")
        st.subheader("📊 Market Benchmark")
        try:
            df_historical = pd.read_csv('Movies_Dataset.csv')
            # Filter for rows where the genre list contains the selected genre
            avg_rev = df_historical[df_historical['genres'].str.contains(genre, na=False)]['revenue'].mean()
            
            chart_data = pd.DataFrame({
                'Category': ['Your Prediction', f'Avg {genre} Industry'],
                'Revenue ($)': [predicted_revenue, avg_rev]
            })
            
            fig_bar = px.bar(chart_data, x='Category', y='Revenue ($)', 
                            color='Category', template="plotly_dark")
            st.plotly_chart(fig_bar, use_container_width=True)
        except:
            st.warning("Ensure 'Movies_Dataset.csv' is in your folder to see the Market Benchmark chart.")

    else:
        st.warning("Please enter a plot summary to begin analysis.")

# --- FOOTER ---
st.write("---")
st.info("This app uses a Random Forest Regressor trained on TMDB data, incorporating NLP-based sentiment analysis of movie overviews.")