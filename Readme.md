# Hindi News Text Classifier

This project provides a complete workflow for training a multi-label text classification model for Hindi news articles and deploying it with a clean, modern web interface using Gradio.

The model is trained to classify news content into one or more of the top 20 most frequent categories from the dataset. The final application provides a simple UI to input any Hindi news text and instantly see the predicted categories with their corresponding confidence scores.

---

## Features

-   **Multi-Label Classification**: Accurately assigns multiple relevant categories to a given news article.
-   **Modern UI**: A responsive and user-friendly web interface built with Gradio, featuring a professional dark theme.
-   **Confidence Scores**: The output clearly displays the model's confidence probability for each potential category, helping users gauge the prediction's certainty.
-   **Loading State**: The UI provides clear visual feedback by disabling the input and showing a "Classifying..." message while the model is processing.
-   **Efficient Model**: Uses a `Logistic Regression` model with `TF-IDF` vectorization, providing a good balance between performance and speed.
-   **Streamlined Training**: The `train.py` script automates the entire process of data loading, preprocessing, model training, and saving the final artifacts.

---

## Dataset

This project uses the "Inshorts Dataset (Hindi)" which contains news articles in Hindi across various categories.

-   **Download Link**: [Inshorts Dataset (Hindi) on Kaggle](https://www.kaggle.com/datasets/shivamtaneja2304/inshorts-dataset-hindi)

---