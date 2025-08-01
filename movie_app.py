import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time

# Set page config
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #e50914;
    text-align: center;
    margin-bottom: 2rem;
}
.movie-card {
    background-color: #f8f9fa;
    padding: 1rem;
    border-radius: 10px;
    margin: 1rem 0;
    border-left: 4px solid #e50914;
}
.similarity-score {
    background-color: #e50914;
    color: white;
    padding: 0.2rem 0.5rem;
    border-radius: 15px;
    font-size: 0.8rem;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_process_data():
    """Load and process movie data - cached for performance"""
    try:
        # Load movie data
        movies = pd.read_csv("popular_movies.csv")
        
        # Data preprocessing
        movies = movies[['title', 'genres', 'overview', 'spoken_languages', 'popularity']]
        movies = movies.dropna()
        movies['popularity'] = movies['popularity'].astype(str)
        movies['title'] = movies['title'].str.strip()
        movies = movies.drop_duplicates('title').reset_index(drop=True)
        
        # Combine features
        movies['combined_features'] = (
            movies['genres'] + ' ' +
            movies['overview'] + ' ' +
            movies['spoken_languages'] + ' ' +
            movies['popularity']
        )
        
        # TF-IDF vectorization
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(movies['combined_features'])
        
        # Compute cosine similarity
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        # Create indices
        movies = movies.reset_index()
        indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()
        
        return movies, cosine_sim, indices
    
    except FileNotFoundError:
        st.error("❌ Could not find 'popular_movies.csv'. Make sure it's in the same folder as this script.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        st.stop()

def recommend_movies(title, movies, cosine_sim, indices, num_recommendations=5):
    """Get movie recommendations"""
    if title not in indices:
        return None
    
    # Handle potential duplicates by taking the first occurrence
    idx_series = indices[title]
    if isinstance(idx_series, pd.Series):
        idx = idx_series.iloc[0]
    else:
        idx = idx_series
    
    # Get similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:num_recommendations+1]  # Skip the movie itself
    
    movie_indices = [i[0] for i in sim_scores]
    recommendations = []
    
    for i, movie_idx in enumerate(movie_indices):
        movie_info = {
            'title': movies['title'].iloc[movie_idx],
            'genres': movies['genres'].iloc[movie_idx],
            'overview': movies['overview'].iloc[movie_idx],
            'similarity': sim_scores[i][1]
        }
        recommendations.append(movie_info)
    
    return recommendations

def main():
    # Header
    st.markdown('<h1 class="main-header">🎬 Movie Recommender System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load data with progress bar
    with st.spinner("🔄 Loading movie database..."):
        movies, cosine_sim, indices = load_and_process_data()
    
    st.success(f"✅ Loaded {len(movies)} movies successfully!")
    
    # Sidebar for controls
    st.sidebar.header("🎯 Search Settings")
    
    # Movie selection
    st.sidebar.subheader("Select a Movie")
    
    # Search box with autocomplete
    search_query = st.sidebar.text_input("🔍 Search for a movie:", placeholder="Start typing a movie title...")
    
    # Filter movies based on search
    if search_query:
        filtered_movies = movies[movies['title'].str.contains(search_query, case=False, na=False)]['title'].tolist()
        if filtered_movies:
            selected_movie = st.sidebar.selectbox("📋 Choose from matches:", [""] + filtered_movies[:20])
        else:
            st.sidebar.warning("No movies found matching your search.")
            selected_movie = ""
    else:
        # Show popular movies as default
        popular_movies = movies.head(50)['title'].tolist()
        selected_movie = st.sidebar.selectbox("📋 Or choose from popular movies:", [""] + popular_movies)
    
    # Number of recommendations
    num_recommendations = st.sidebar.slider("📊 Number of recommendations:", 1, 10, 5)
    
    # Get recommendations button
    if st.sidebar.button("🚀 Get Recommendations", type="primary"):
        if selected_movie:
            with st.spinner("🎭 Finding similar movies..."):
                time.sleep(0.5)  # Small delay for better UX
                recommendations = recommend_movies(selected_movie, movies, cosine_sim, indices, num_recommendations)
            
            if recommendations:
                st.subheader(f"🎬 Movies similar to '{selected_movie}':")
                st.markdown("---")
                
                # Display recommendations in columns
                for i, rec in enumerate(recommendations):
                    with st.container():
                        col1, col2 = st.columns([1, 4])
                        
                        with col1:
                            st.markdown(f"### #{i+1}")
                            similarity_percent = rec['similarity'] * 100
                            st.markdown(f'<span class="similarity-score">{similarity_percent:.1f}% Match</span>', 
                                      unsafe_allow_html=True)
                        
                        with col2:
                            st.markdown(f"**{rec['title']}**")
                            st.markdown(f"**🎭 Genres:** {rec['genres']}")
                            
                            # Truncate long overviews
                            overview = rec['overview']
                            if len(overview) > 300:
                                overview = overview[:300] + "..."
                            st.markdown(f"**📝 Overview:** {overview}")
                        
                        st.markdown("---")
            else:
                st.error(f"❌ Movie '{selected_movie}' not found in the database.")
        else:
            st.warning("⚠️ Please select a movie first.")
    
    # Information section
    with st.expander("ℹ️ How it works"):
        st.markdown("""
        This movie recommender uses **Content-Based Filtering** to suggest similar movies:
        
        1. **Feature Extraction**: Combines movie genres, overview, languages, and popularity
        2. **TF-IDF Vectorization**: Converts text features into numerical vectors
        3. **Cosine Similarity**: Calculates similarity between movies based on their features
        4. **Ranking**: Returns the most similar movies based on content similarity
        
        The similarity score shows how closely matched the recommended movie is to your selection!
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("💡 **Tip:** Use the search box to quickly find movies, or browse popular titles!")

if __name__ == "__main__":
    main()