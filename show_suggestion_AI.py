import os
import pickle
import pandas as pd
from openai import OpenAI, APIConnectionError, RateLimitError, APIError, BadRequestError
import time
from dotenv import load_dotenv
import logging
import numpy as np 
from thefuzz import process
import requests 
import platform 
import subprocess
from usearch.index import Index

class ShowSuggestionAI:
    def __init__(self):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("openai").setLevel(logging.WARNING)
        self.application_logger = logging.getLogger(__name__)

        load_dotenv() 
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        
        if not self.openai_api_key:
            raise ValueError("No API key found. Please check your .env file.")
            
        self.openai_api_client = OpenAI(api_key=self.openai_api_key)
        
        self.csv_source_file_path = "imdb_tvshows.csv"
        self.embeddings_cache_file_path = "tv_show_embeddings.pkl"
        self.tv_show_title_to_embedding_dictionary = {} 
        
        self.vector_index = None
        self.index_id_to_title_map = {}
        self.embedding_dimension = 1536

    def _generate_single_embedding_from_text(self, text_content_for_embedding):
        try:
            cleaned_text_content = text_content_for_embedding.replace("\n", " ")
            api_response = self.openai_api_client.embeddings.create(
                input=[cleaned_text_content],
                model="text-embedding-3-small"
            )
            
            embedding_vector = api_response.data[0].embedding
            return embedding_vector
        
        except RateLimitError:
            self.application_logger.error("OpenAI Rate limit hit. Pausing execution for 2 seconds...")
            time.sleep(2)
            return None
        except APIConnectionError as connection_error:
            self.application_logger.error(f"Network error connecting to OpenAI API: {connection_error}")
            return None
        except APIError as general_api_error:
            self.application_logger.error(f"OpenAI returned a general API error: {general_api_error}")
            return None

    def _build_vector_search_index(self):
        self.application_logger.info("Building optimized vector search index (usearch)...")
        
        self.vector_index = Index(ndim=self.embedding_dimension, metric="cosine")
        self.index_id_to_title_map = {}
        keys = []
        vectors = []
        
        for i, (title, vector) in enumerate(self.tv_show_title_to_embedding_dictionary.items()):
            self.index_id_to_title_map[i] = title
            keys.append(i)
            vectors.append(np.array(vector, dtype=np.float32))
            
        if keys:
            self.vector_index.add(np.array(keys), np.array(vectors))
            
        self.application_logger.info(f"Index built with {len(keys)} shows.")

    def load_and_prepare_data(self):
        if os.path.exists(self.embeddings_cache_file_path):
            self.application_logger.info(f"Found existing cache file: {self.embeddings_cache_file_path}. Loading data...")
            
            try:
                with open(self.embeddings_cache_file_path, 'rb') as file_handle:
                    self.tv_show_title_to_embedding_dictionary = pickle.load(file_handle)
                
                self.application_logger.info(f"Successfully loaded {len(self.tv_show_title_to_embedding_dictionary)} shows from cache memory.")
                
                self._build_vector_search_index()
                return

            except (pickle.UnpicklingError, EOFError) as pickle_error:
                self.application_logger.warning(f"Cache file appears corrupt or empty: {pickle_error}. Proceeding to regenerate data.")
                
        self.application_logger.info(f"Starting embedding generation process from source file: {self.csv_source_file_path}...")
        if not os.path.exists(self.csv_source_file_path):
            self.application_logger.error(f"Source CSV file '{self.csv_source_file_path}' was not found in the directory.")
            return

        try:
            tv_shows_dataframe = pd.read_csv(self.csv_source_file_path)
        except pd.errors.EmptyDataError:
            self.application_logger.error("The source CSV file is empty.")
            return
        except pd.errors.ParserError:
            self.application_logger.error("The source CSV file is malformed and could not be parsed.")
            return
            
        temporary_embedding_storage = {}
        total_rows_count = len(tv_shows_dataframe)
        self.application_logger.info(f"Processing {total_rows_count} shows from the dataframe...")
        
        for index, row in tv_shows_dataframe.iterrows():
            if 'Title' not in row or 'Description' not in row:
                continue

            current_show_title = f"{row['Title']} ({row['Years']})"
            current_show_description = str(row['Description'])
            embedding_vector = self._generate_single_embedding_from_text(current_show_description)
            
            if embedding_vector:
                temporary_embedding_storage[current_show_title] = embedding_vector
                
            if index > 0 and index % 20 == 0:
                self.application_logger.info(f"Processed {index}/{total_rows_count} shows...")
            
            time.sleep(0.1)

        self.tv_show_title_to_embedding_dictionary = temporary_embedding_storage
        self._build_vector_search_index()
        
        try:
            with open(self.embeddings_cache_file_path, 'wb') as file_handle:
                pickle.dump(self.tv_show_title_to_embedding_dictionary, file_handle)
            self.application_logger.info(f"Successfully saved calculated embeddings to {self.embeddings_cache_file_path}")
        except (IOError, PermissionError) as file_io_error:
            self.application_logger.error(f"Failed to save cache file due to I/O error: {file_io_error}")

    def find_best_matching_titles(self, user_inputs):
        matched_titles = []
        all_available_titles = list(self.tv_show_title_to_embedding_dictionary.keys())
        
        for user_show in user_inputs:
            candidates = process.extract(user_show, all_available_titles, limit=5)
            found_new_match = False
            for candidate_title, score in candidates:
                if candidate_title not in matched_titles:
                    matched_titles.append(candidate_title)
                    found_new_match = True
                    break
            
            if not found_new_match:
                pass 
            
        return matched_titles

    def get_recommendations_from_history(self, confirmed_shows, top_n=5):
        self.application_logger.info("Calculating average vector from user history...")
        
        target_vectors = [
            self.tv_show_title_to_embedding_dictionary[title] 
            for title in confirmed_shows 
            if title in self.tv_show_title_to_embedding_dictionary
        ]
        
        if not target_vectors:
            return []

        average_vector = np.mean(target_vectors, axis=0)
        query_vec = np.array(average_vector, dtype=np.float32).reshape(1, -1)
        search_limit = top_n + len(confirmed_shows)
        matches = self.vector_index.search(query_vec, search_limit)
        found_keys = matches.keys
        found_dists = matches.distances

        if hasattr(found_keys, 'ndim') and found_keys.ndim == 2:
            found_keys = found_keys[0]
            found_dists = found_dists[0]
            
        results = []
        for idx, distance in zip(found_keys, found_dists):
            i = int(idx)
            if i not in self.index_id_to_title_map:
                continue

            title = self.index_id_to_title_map[i]
            if title in confirmed_shows:
                continue
            
            results.append((title, distance))
            if len(results) >= top_n:
                break
                
        return results

    def create_and_visualize_fake_show(self, source_shows, filename_suffix):
        self.application_logger.info(f"Starting creative generation (Suffix: {filename_suffix}) based on: {source_shows}")
        
        prompt = (
            f"Create a creative title and a short, intriguing plot summary (1 sentence) for a "
            f"new TV show that combines elements from these shows: {', '.join(source_shows)}. "
            f"Ensure the description is PG-13, avoiding graphic violence or explicit themes, suitable for a public poster. "
            f"Format the output exactly like this: 'Title: [Title] | Description: [Description]'"
        )

        try:
            self.application_logger.info("Requesting text description from GPT-5 mini...")
            
            chat_response = self.openai_api_client.chat.completions.create(
                model="gpt-5-mini", 
                messages=[{"role": "user", "content": prompt}]
            )
            content = chat_response.choices[0].message.content
            
            if "|" in content and "Title:" in content:
                parts = content.split("|")
                title = parts[0].replace("Title:", "").strip(" '\"") 
                description = parts[1].replace("Description:", "").strip(" '\"")
            else:
                title = "Mystery Show"
                description = content.strip(" '\"")

            self.application_logger.info(f"Generated Show Concept: '{title}'")

            image_prompt = f"A high quality movie poster for a TV show titled '{title}'. Plot: {description}"
            
            self.application_logger.info("Requesting image generation from DALL-E 3...")
            
            try:
                image_response = self.openai_api_client.images.generate(
                    model="dall-e-3",
                    prompt=image_prompt,
                    size="1024x1024",
                    quality="standard",
                    n=1,
                )
            except BadRequestError as e:
                if "content_policy_violation" in str(e):
                    self.application_logger.warning("DALL-E safety filter triggered. Retrying with simplified prompt...")
                    fallback_prompt = f"A creative, cinematic TV show poster for a show titled '{title}'."
                    image_response = self.openai_api_client.images.generate(
                        model="dall-e-3",
                        prompt=fallback_prompt,
                        size="1024x1024",
                        quality="standard",
                        n=1,
                    )
                else:
                    raise e
            
            image_url = image_response.data[0].url

            self.application_logger.info("Image generated successfully. Downloading...")
            
            img_data = requests.get(image_url).content
            filename = f"generated_show_{filename_suffix}.png"
            with open(filename, 'wb') as handler:
                handler.write(img_data)
            
            self.application_logger.info(f"Image saved locally as: {filename}")
                
            return title, description, filename

        except (APIConnectionError, RateLimitError, APIError) as openai_error:
            self.application_logger.error(f"OpenAI API Error during generation: {openai_error}")
            return "Error", "Could not generate show", None
        
        except requests.exceptions.RequestException as network_error:
            self.application_logger.error(f"Network error downloading image: {network_error}")
            return "Error", "Could not generate show", None

        except (IOError, OSError) as file_error:
            self.application_logger.error(f"File I/O Error saving image: {file_error}")
            return "Error", "Could not generate show", None
            
        except IndexError as parsing_error:
             self.application_logger.error(f"Error parsing API response: {parsing_error}")
             return "Error", "Could not generate show", None

def _open_image_in_os(filepath):
    if not filepath or not os.path.exists(filepath):
        return
        
    system_name = platform.system()
    try:
        if system_name == 'Darwin':
            subprocess.call(('open', filepath))
        elif system_name == 'Windows':
            os.startfile(filepath)
        else:
            subprocess.call(('xdg-open', filepath))
            
    except (OSError, subprocess.SubprocessError) as os_error:
        print(f"Could not open image automatically: {os_error}")

def main():
    show_suggestion_application = ShowSuggestionAI()
    show_suggestion_application.load_and_prepare_data()
    
    if show_suggestion_application.tv_show_title_to_embedding_dictionary:
        print(f"\n[SYSTEM READY] Total shows loaded into memory: {len(show_suggestion_application.tv_show_title_to_embedding_dictionary)}")
        
        while True:
            user_input = input("\nWhich TV shows did you really like watching? Separate them by a comma. Make sure to enter more than 1 show (or 'q' to quit)\n> ")
            
            if not user_input:
                continue
            
            if user_input.lower().strip() in ['q', 'quit', 'exit']:
                print("Exiting. Goodbye!")
                break
                
            user_shows_list = [s.strip() for s in user_input.split(',') if s.strip()]
            
            if len(user_shows_list) < 2:
                print("Please enter more than 1 show.")
                continue

            matched_titles = show_suggestion_application.find_best_matching_titles(user_shows_list)
            confirmation_string = ", ".join(matched_titles)
            confirm_input = input(f"Making sure, do you mean {confirmation_string}?(y/n): ")
            
            if confirm_input.lower() != 'y':
                print("Sorry about that. Lets try again, please make sure to write the names of the tv shows correctly")
                continue
            
            print("Great! Generating recommendations now…")
            
            recommendations_with_scores = show_suggestion_application.get_recommendations_from_history(matched_titles)
            recommended_titles = [rec[0] for rec in recommendations_with_scores]
            
            print("\nHere are the tv shows that i think you would love:")
            for show, score in recommendations_with_scores:
                similarity = (1 - score) * 100
                print(f"{show}")

            print("\nGenerating creative content (this may take a moment)...")

            s1_name, s1_desc, s1_img = show_suggestion_application.create_and_visualize_fake_show(matched_titles, "1")
            s2_name, s2_desc, s2_img = show_suggestion_application.create_and_visualize_fake_show(recommended_titles[:3], "2")
            
            print(f"\nI have also created just for you two shows which I think you would love.")
            if s1_img:
                print(f"\nShow #1 is based on the fact that you loved the input shows that you gave me. Its name is: \"{s1_name}\" and it is about: {s1_desc}.")
            else:
                print(f"\nShow #1 could not be generated. (Error: {s1_desc})")

            if s2_img:
                print(f"\nShow #2 is based on the shows that I recommended for you. Its name is: \"{s2_name}\" and it is about: {s2_desc}.")
            else:
                print(f"\nShow #2 could not be generated. (Error: {s2_desc})")
            
            print("\nHere are also the 2 tv show ads. Hope you like them!")

            _open_image_in_os(s1_img)
            _open_image_in_os(s2_img)

if __name__ == "__main__":
    main()