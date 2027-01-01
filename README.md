# Movie Recommendation System Using Collaborative Filtering

## Project Overview
This project implements a Movie Recommendation System using Machine Learning techniques called Collaborative Filtering.

It recommends movies to users based on their previous movie ratings and the preferences of similar users.

## Features
- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- Cosine Similarity for calculating similarities
- Movie recommendations based on User ID
- Top 5 movie recommendations
- Interactive command-line interface

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- MovieLens Dataset

## Dataset
This project uses the MovieLens `ml-latest-small` dataset, containing movie information and user ratings.

## Project Methodology
1. Load movie and rating datasets.
2. Perform data preprocessing.
3. Create a User-Movie Rating Matrix.
4. Calculate user similarity.
5. Calculate item similarity.
6. Generate User-Based recommendations.
7. Generate Item-Based recommendations.
8. Display recommended movies.

## How to Run the Project

1. Install Python.
2. Install the required libraries:

```bash
pip install pandas numpy scikit-learn
```

3. Download or clone this repository.
4. Make sure the dataset folder `ml-latest-small` is in the project directory.
5. Run:

```bash
python movie_recommendation.py
```

6. Enter a User ID between 1 and 610.

## Expected Output
The system displays:
- User-Based Movie Recommendations
- Item-Based Movie Recommendations
- Predicted movie rating scores

## Learning Outcomes
- Understanding Collaborative Filtering.
- Working with real-world datasets.
- Applying Cosine Similarity.
- Implementing recommendation algorithms using Python.

## Future Enhancements
- Develop a web-based user interface.
- Add movie search functionality.
- Improve recommendation accuracy.
- Integrate movie posters and descriptions.

## Author
Perla Indraja

## Project Type
Machine Learning / Recommendation System
