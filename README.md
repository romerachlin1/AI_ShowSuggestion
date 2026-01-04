# TV Show Suggestion AI

A smart Python application that recommends TV shows based on your viewing history using vector similarity search. It goes beyond simple recommendations by using Generative AI (GPT-4 mini & DALL-E 3) to dream up brand-new TV show concepts and posters tailored specifically to your taste.

## Features

- **Intelligent Recommendations:** Uses vector embeddings (via OpenAI) to understand the "vibe" of shows, not just keyword matching.
- **Fuzzy Matching:** Smart input handling that recognizes show titles even if you make typos (e.g., "braking bad" → "Breaking Bad").
- **High-Performance Search:** Utilizes `usearch` for ultra-fast, O(1) vector similarity lookups.
- **Generative AI Concepts:** Creates two unique, fake TV show ideas (plot + title) just for you:
  - **Show #1:** Based directly on the shows you said you liked.
  - **Show #2:** Based on the AI's recommendations for you.
- **Visual Posters:** Automatically generates and opens high-quality posters for these fake shows using DALL-E 3.

## Prerequisites

- Python 3.8+
- OpenAI API Key (with access to `gpt-5-mini`, `dall-e-3`, and `text-embedding-3-small`)

## Setup Instructions

### 1. Install Dependencies

Install all required Python libraries using the provided requirements file:

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

The application requires an OpenAI API key to generate embeddings and images.

1. Create a file named `.env` in the same folder as the script.
2. Add your API key to the file:

```
OPENAI_API_KEY=sk-proj-your-actual-api-key-here...
```

### 3. Data Setup

Ensure you have the source data file in the project directory: `imdb_tvshows.csv`, a CSV file containing at least `Title`, `Description`, and `Years` columns.

Note: The first time you run the program, it will take a few minutes to generate embeddings for all shows. These will be saved to `tv_show_embeddings.pkl` so subsequent runs will be instant.

## How to Use

1. Run the script:

```bash
python show_suggestion_AI.py
```

2. **Enter Your Favorites:** When prompted, type the names of TV shows you really like, separated by commas.
   - Example: `The Office, Parks and Rec, Brooklyn 99`

3. **Confirm Matches:** The AI will ask if it matched your inputs correctly to real shows in its database. Type `y` to confirm.

4. **View Results:**
   - The program will list 5 real TV shows you might like with a similarity percentage.
   - It will then generate two brand new show concepts (Title + Plot) tailored to you.
   - Finally, it will automatically open two generated image posters corresponding to these new concepts on your computer.

5. **Exit:** You can type `q` at the input prompt to close the program.