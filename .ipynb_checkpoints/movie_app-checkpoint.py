import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import threading

class MovieRecommenderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Movie Recommender System")
        self.root.geometry("800x600")
        self.root.configure(bg='#2c3e50')
        
        # Initialize variables
        self.movies = None
        self.cosine_sim = None
        self.indices = None
        self.is_loaded = False
        
        self.setup_ui()
        self.load_data()
    
    def setup_ui(self):
        # Main title
        title_label = tk.Label(
            self.root, 
            text="🎬 Movie Recommender System", 
            font=("Arial", 24, "bold"),
            fg='#ecf0f1',
            bg='#2c3e50'
        )
        title_label.pack(pady=20)
        
        # Loading frame
        self.loading_frame = tk.Frame(self.root, bg='#2c3e50')
        self.loading_frame.pack(pady=20)
        
        self.loading_label = tk.Label(
            self.loading_frame,
            text="Loading movie data...",
            font=("Arial", 12),
            fg='#e74c3c',
            bg='#2c3e50'
        )
        self.loading_label.pack()
        
        # Progress bar
        self.progress = ttk.Progressbar(
            self.loading_frame,
            mode='indeterminate',
            length=300
        )
        self.progress.pack(pady=10)
        self.progress.start()
        
        # Main content frame (initially hidden)
        self.main_frame = tk.Frame(self.root, bg='#2c3e50')
        
        # Search section
        search_frame = tk.Frame(self.main_frame, bg='#34495e', relief='raised', bd=2)
        search_frame.pack(fill='x', padx=20, pady=10)
        
        tk.Label(
            search_frame,
            text="Enter a movie title:",
            font=("Arial", 14, "bold"),
            fg='#ecf0f1',
            bg='#34495e'
        ).pack(pady=(10, 5))
        
        # Entry with autocomplete-like functionality
        self.movie_entry = tk.Entry(
            search_frame,
            font=("Arial", 12),
            width=50,
            relief='flat',
            bd=10
        )
        self.movie_entry.pack(pady=5)
        self.movie_entry.bind('<KeyRelease>', self.on_key_release)
        
        # Suggestions listbox
        self.suggestions_frame = tk.Frame(search_frame, bg='#34495e')
        self.suggestions_frame.pack(pady=5)
        
        self.suggestions_listbox = tk.Listbox(
            self.suggestions_frame,
            height=5,
            font=("Arial", 10),
            selectmode=tk.SINGLE,
            relief='flat'
        )
        self.suggestions_listbox.bind('<Double-Button-1>', self.select_suggestion)
        
        # Number of recommendations
        rec_frame = tk.Frame(search_frame, bg='#34495e')
        rec_frame.pack(pady=5)
        
        tk.Label(
            rec_frame,
            text="Number of recommendations:",
            font=("Arial", 12),
            fg='#ecf0f1',
            bg='#34495e'
        ).pack(side='left', padx=(0, 10))
        
        self.num_rec_var = tk.StringVar(value="5")
        num_rec_spinbox = tk.Spinbox(
            rec_frame,
            from_=1,
            to=10,
            textvariable=self.num_rec_var,
            width=5,
            font=("Arial", 12)
        )
        num_rec_spinbox.pack(side='left')
        
        # Get recommendations button
        self.recommend_btn = tk.Button(
            search_frame,
            text="🔍 Get Recommendations",
            font=("Arial", 12, "bold"),
            bg='#3498db',
            fg='white',
            relief='flat',
            bd=0,
            padx=20,
            pady=10,
            command=self.get_recommendations,
            cursor='hand2'
        )
        self.recommend_btn.pack(pady=15)
        
        # Results section
        results_frame = tk.Frame(self.main_frame, bg='#34495e', relief='raised', bd=2)
        results_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        tk.Label(
            results_frame,
            text="🎭 Recommended Movies:",
            font=("Arial", 16, "bold"),
            fg='#ecf0f1',
            bg='#34495e'
        ).pack(pady=(10, 5))
        
        # Results text area
        self.results_text = scrolledtext.ScrolledText(
            results_frame,
            height=15,
            font=("Arial", 11),
            bg='#ecf0f1',
            fg='#2c3e50',
            relief='flat',
            bd=10,
            wrap=tk.WORD
        )
        self.results_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Footer
        footer_label = tk.Label(
            self.main_frame,
            text="💡 Tip: Start typing a movie title to see suggestions!",
            font=("Arial", 10, "italic"),
            fg='#95a5a6',
            bg='#2c3e50'
        )
        footer_label.pack(pady=10)
    
    def load_data(self):
        """Load and process movie data in a separate thread"""
        def load_thread():
            try:
                # Load movie data
                self.movies = pd.read_csv("popular_movies.csv")
                
                # Data preprocessing
                self.movies = self.movies[['title', 'genres', 'overview', 'spoken_languages', 'popularity']]
                self.movies = self.movies.dropna()
                self.movies['popularity'] = self.movies['popularity'].astype(str)
                self.movies['title'] = self.movies['title'].str.strip()
                self.movies = self.movies.drop_duplicates('title').reset_index(drop=True)
                
                # Combine features
                self.movies['combined_features'] = (
                    self.movies['genres'] + ' ' +
                    self.movies['overview'] + ' ' +
                    self.movies['spoken_languages'] + ' ' +
                    self.movies['popularity']
                )
                
                # TF-IDF vectorization
                vectorizer = TfidfVectorizer(stop_words='english')
                tfidf_matrix = vectorizer.fit_transform(self.movies['combined_features'])
                
                # Compute cosine similarity
                self.cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
                
                # Create indices
                self.movies = self.movies.reset_index()
                self.indices = pd.Series(self.movies.index, index=self.movies['title']).drop_duplicates()
                
                self.is_loaded = True
                
                # Update UI on main thread
                self.root.after(0, self.on_data_loaded)
                
            except Exception as e:
                self.root.after(0, lambda: self.on_data_error(str(e)))
        
        # Start loading in background thread
        thread = threading.Thread(target=load_thread, daemon=True)
        thread.start()
    
    def on_data_loaded(self):
        """Called when data loading is complete"""
        self.progress.stop()
        self.loading_frame.pack_forget()
        self.main_frame.pack(fill='both', expand=True)
        self.movie_entry.focus()
    
    def on_data_error(self, error_msg):
        """Called when data loading fails"""
        self.progress.stop()
        messagebox.showerror(
            "Error", 
            f"Failed to load movie data: {error_msg}\\n\\nMake sure 'popular_movies.csv' is in the same folder."
        )
    
    def on_key_release(self, event):
        """Handle key release in movie entry to show suggestions"""
        if not self.is_loaded:
            return
            
        query = self.movie_entry.get().lower()
        if len(query) < 2:
            self.suggestions_listbox.pack_forget()
            return
        
        # Find matching movie titles
        matches = []
        for title in self.movies['title']:
            if query in title.lower():
                matches.append(title)
                if len(matches) >= 10:  # Limit suggestions
                    break
        
        if matches:
            self.suggestions_listbox.delete(0, tk.END)
            for match in matches:
                self.suggestions_listbox.insert(tk.END, match)
            self.suggestions_listbox.pack(fill='x', padx=10)
        else:
            self.suggestions_listbox.pack_forget()
    
    def select_suggestion(self, event):
        """Handle selection from suggestions listbox"""
        selection = self.suggestions_listbox.curselection()
        if selection:
            selected_movie = self.suggestions_listbox.get(selection[0])
            self.movie_entry.delete(0, tk.END)
            self.movie_entry.insert(0, selected_movie)
            self.suggestions_listbox.pack_forget()
    
    def recommend_movies(self, title, num_recommendations=5):
        """Get movie recommendations"""
        if title not in self.indices:
            return None
        
        # Handle potential duplicates by taking the first occurrence
        idx_series = self.indices[title]
        if isinstance(idx_series, pd.Series):
            idx = idx_series.iloc[0]
        else:
            idx = idx_series
        
        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:num_recommendations+1]  # Skip the movie itself
        
        movie_indices = [i[0] for i in sim_scores]
        recommendations = []
        
        for i, movie_idx in enumerate(movie_indices):
            movie_info = {
                'title': self.movies['title'].iloc[movie_idx],
                'genres': self.movies['genres'].iloc[movie_idx],
                'overview': self.movies['overview'].iloc[movie_idx],
                'similarity': sim_scores[i][1]
            }
            recommendations.append(movie_info)
        
        return recommendations
    
    def get_recommendations(self):
        """Handle get recommendations button click"""
        if not self.is_loaded:
            messagebox.showwarning("Warning", "Please wait for data to load completely.")
            return
        
        movie_title = self.movie_entry.get().strip()
        if not movie_title:
            messagebox.showwarning("Warning", "Please enter a movie title.")
            return
        
        try:
            num_recs = int(self.num_rec_var.get())
        except ValueError:
            num_recs = 5
        
        # Hide suggestions
        self.suggestions_listbox.pack_forget()
        
        # Get recommendations
        recommendations = self.recommend_movies(movie_title, num_recs)
        
        if recommendations is None:
            messagebox.showerror(
                "Movie Not Found", 
                f"'{movie_title}' was not found in the database.\\n\\nTry using the suggestions that appear as you type."
            )
            return
        
        # Display recommendations
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, f"Movies similar to '{movie_title}':\\n\\n")
        
        for i, rec in enumerate(recommendations, 1):
            similarity_percent = rec['similarity'] * 100
            self.results_text.insert(tk.END, f"{i}. {rec['title']}\\n")
            self.results_text.insert(tk.END, f"   📊 Similarity: {similarity_percent:.1f}%\\n")
            self.results_text.insert(tk.END, f"   🎭 Genres: {rec['genres']}\\n")
            self.results_text.insert(tk.END, f"   📝 Overview: {rec['overview'][:200]}{'...' if len(rec['overview']) > 200 else ''}\\n\\n")
        
        self.results_text.see(1.0)  # Scroll to top

def main():
    root = tk.Tk()
    app = MovieRecommenderApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()